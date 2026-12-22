"""
Modal cloud transcription engine (ASR_ENGINE=modal).

`RemoteTranscriber` is not a model: it hands the whole file to the function deployed
on Modal, which runs the full pipeline (conversion, vocal separation, VAD, MOSS);
this side only uploads, submits, polls, cancels and rebuilds the result. Every
`modal` SDK call is wrapped in `ModalBackend`, which the tests replace with a fake
backend.
"""

import math
import os
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Optional

from .asr_base import ASRModelBase, ASRResult
from .audio_utils import AUDIO_INPUT_FORMATS, DamagedAudioError
from .config import AppConfig
from .logger import get_logger
from .remote_contract import (
    APP_NAME,
    FUNCTION_NAME,
    PIPELINE_SETTING_KEYS,
    PROGRESS_DICT_NAME,
    UPLOADS_VOLUME_NAME,
    gpu_snapshot_key,
    segments_from_json,
)
from .transcriber import TranscriptionCancelled, TranscriptResult, result_from_segments

_MAX_POLL_FAILURES = 5
_MIN_JOB_TIME_LIMIT_SEC = 20 * 60
# Same as the daily cleanup threshold of the local cleanup_stale_temp_files
_STALE_UPLOAD_HOURS = 24.0


def _format_size(size_bytes: int) -> str:
    """
    The upload stage's file size: KB below 1 MB (rounded up), so a voice message
    never shows 0 MB.

    From 1 MB up: two decimals with trailing zeros kept (1.50 MB). /status's step
    line shows this same string.
    """
    kb = max(1, math.ceil(size_bytes / 1024))
    if kb < 1024:
        return f"{kb} KB"
    return f"{size_bytes / 1024 / 1024:.2f} MB"


def _pipeline_settings(config: AppConfig) -> dict:
    return {key: getattr(config, key) for key in PIPELINE_SETTING_KEYS}


def _probe_duration_sec(path: str) -> Optional[float]:
    """Get the audio length (seconds) with ffprobe; None when it cannot (same logic as the bot's function of the same name)."""
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-format_whitelist", AUDIO_INPUT_FORMATS,
                "-show_entries", "format=duration",
                "-of", "csv=p=0",
                path,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return float(proc.stdout.strip())
    except Exception:
        return None


def _audio_damaged_from_json(value) -> bool | list:
    """
    Restore the remote result's audio_damaged: a bool as is, or the unreadable spans as
    (start, end) tuples; anything else raises ValueError.

    As strict as the segments: a value taken for "not damaged" by mistake would drop the
    notice without any error.
    """
    if isinstance(value, bool):
        return value
    if not isinstance(value, list) or not value:
        raise ValueError(f"audio_damaged must be a bool or a non-empty list: {value!r}")
    gaps = []
    for item in value:
        if not (
            isinstance(item, list)
            and len(item) == 2
            and all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in item)
            and 0 <= item[0] < item[1] < math.inf
        ):
            raise ValueError(f"A damaged span must be [start, end] with 0 <= start < end: {item!r}")
        gaps.append((item[0], item[1]))
    return gaps


class RemoteNotDeployedError(Exception):
    """No deployed function found on Modal."""


class RemoteAuthError(Exception):
    """Modal rejected the credentials."""


class RemoteConnectionError(Exception):
    """Cannot reach Modal (network or service problem)."""


class RemoteJobFailed(RuntimeError):
    """The remote job itself failed (pipeline exception, function timeout exceeded, result expired); do not retry."""


class RemoteCallTimeout(Exception):
    """A Modal SDK call did not answer in time (network or service stuck); counts as one connection failure."""


@dataclass(frozen=True)
class RemoteGpuStatus:
    """
    Remote GPU status (for /status).

    kind: snapshot = transcribing, with a snapshot (csv_row, age_sec); starting = a job
    is in progress but has no snapshot yet (uploading, waiting for the GPU); idle = no
    job (containers = the current number of containers).
    """

    kind: str
    csv_row: Optional[str] = None
    age_sec: Optional[int] = None
    containers: Optional[int] = None
    ram_used_mb: Optional[int] = None  # container's used memory; None for an old snapshot or if unreadable


class _SdkCall:
    """
    Run one Modal SDK call on a background thread so the caller can cap the wait.

    The SDK's network calls have no overall time limit and wait forever when the
    network hangs; the local deadline and /stop would then stop working, and the bot's
    whole queue would get stuck. A thread cannot be killed, so a call that times out
    stays in the background (daemon) and the caller moves on.
    """

    def __init__(self, fn, *, start: bool = True):
        self._fn = fn
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._late_callback = None
        self._value = None
        self._error = None
        if start:
            self.start()

    def start(self) -> None:
        threading.Thread(target=self._run, args=(self._fn,), daemon=True, name="modal-sdk-call").start()

    def _run(self, fn):
        try:
            value, error = fn(), None
        except BaseException as e:  # KeyboardInterrupt and the like too, handed back to the caller
            value, error = None, e
        with self._lock:
            self._value, self._error = value, error
            self._done.set()
            callback = self._late_callback
        if callback is not None and error is None:
            try:
                callback(value)
            except Exception:
                pass

    def on_late_result(self, callback) -> None:
        """
        If the call succeeds after the caller gave up waiting, pass the result to
        callback (on the background thread).

        Used for submission: the cloud may have accepted the job while the handle
        arrives late; otherwise nobody would cancel that job.
        """
        with self._lock:
            if not self._done.is_set():
                self._late_callback = callback
                return
            value, error = self._value, self._error
        if error is None:
            callback(value)

    def result(self, timeout_sec: float):
        if not self._done.wait(timeout_sec):
            raise RemoteCallTimeout(f"Modal call got no answer within {timeout_sec:g} seconds")
        if self._error is not None:
            raise self._error
        return self._value


class _StageReporter:
    """
    Pass stage texts to the caller's callback as on_progress(text, run=run).

    Within one run a text is reported only when it changes. A new run (the
    container restarted the job) is always reported, even when its first stage
    repeats the last text, so the bot can start a new round. The client's own
    stages (upload, waiting for the GPU) have run=None. A failing callback only
    logs a warning.
    """

    def __init__(self, on_progress, logger):
        self._on_progress = on_progress
        self._logger = logger
        self._last = None
        self._run = None

    def __call__(self, text: str, run=None) -> None:
        if self._on_progress is None:
            return
        if run == self._run and text == self._last:
            return
        self._run, self._last = run, text
        try:
            self._on_progress(text, run=run)
        except Exception as e:
            self._logger.warning(f"Progress callback failed (transcription continues): {e}")


class _ModalJobHandle:
    """A submitted remote job (wraps a modal.FunctionCall)."""

    def __init__(self, call, modal_module):
        self._call = call
        self._modal = modal_module

    @property
    def call_id(self) -> str:
        return self._call.object_id

    def poll(self):
        """
        Return (done, result).

        When the result is not ready, `get(timeout=0)` raises Python's built-in
        TimeoutError; that is the only "still running". Failures on the remote side
        (function timeout exceeded, result expired, pipeline exceptions the remote body
        turned into RuntimeError) all become RemoteJobFailed; anything else (connection
        problems) is raised as is, for the caller to retry as a transient error.
        """
        exc = self._modal.exception
        try:
            return True, self._call.get(timeout=0)
        except TimeoutError:
            return False, None
        except exc.FunctionTimeoutError as e:
            raise RemoteJobFailed(f"Remote timeout: {e}") from e
        except exc.OutputExpiredError as e:
            raise RemoteJobFailed(f"Remote result expired: {e}") from e
        except RuntimeError as e:
            raise RemoteJobFailed(str(e)) from e

    def cancel(self) -> None:
        # Whether a plain cancel stops code already running is unverified; terminating
        # the container is the surest
        self._call.cancel(terminate_containers=True)


class ModalBackend:
    """The real backend that wraps the `modal` SDK calls."""

    def __init__(self):
        # Deferred import: modal reads environment variables on import, so load_dotenv()
        # in load_config() must run first
        import modal

        self._modal = modal
        self._function = modal.Function.from_name(APP_NAME, FUNCTION_NAME)
        self._uploads = modal.Volume.from_name(UPLOADS_VOLUME_NAME, create_if_missing=True)
        self._progress = None

    def verify_deployed(self) -> None:
        # from_name is a lazy lookup; only hydrate() asks the server whether the
        # function exists
        exc = self._modal.exception
        try:
            self._function.hydrate()
        except exc.NotFoundError as e:
            raise RemoteNotDeployedError(str(e)) from e
        except exc.AuthError as e:
            raise RemoteAuthError(str(e)) from e
        except Exception as e:
            raise RemoteConnectionError(str(e)) from e

    def upload(self, local_path: str, remote_rel_path: str) -> None:
        # The file is written to the Volume only when the batch context exits; the job
        # can be submitted after that
        with self._uploads.batch_upload(force=True) as batch:
            batch.put_file(local_path, remote_rel_path)

    def spawn(self, **kwargs) -> _ModalJobHandle:
        return _ModalJobHandle(self._function.spawn(**kwargs), self._modal)

    def _progress_dict(self):
        if self._progress is None:
            self._progress = self._modal.Dict.from_name(
                PROGRESS_DICT_NAME, create_if_missing=True
            )
        return self._progress

    def read_progress(self, job_id: str) -> Optional[dict]:
        item = self._progress_dict().get(job_id)
        return item if isinstance(item, dict) else None

    def clear_progress(self, job_id: str) -> None:
        progress = self._progress_dict()
        progress.pop(job_id, None)
        progress.pop(gpu_snapshot_key(job_id), None)

    def read_gpu_snapshot(self, job_id: str) -> Optional[dict]:
        item = self._progress_dict().get(gpu_snapshot_key(job_id))
        return item if isinstance(item, dict) else None

    def container_count(self) -> int:
        return self._function.get_current_stats().num_total_runners

    def remove_upload(self, path: str) -> None:
        self._uploads.remove_file(path, recursive=True)

    def list_uploads(self) -> list[tuple[str, float]]:
        return [(entry.path, entry.mtime) for entry in self._uploads.listdir("/")]


class RemoteTranscriber(ASRModelBase):
    """Engine object that hands whole-file transcription to a Modal cloud GPU."""

    def __init__(
        self,
        config: AppConfig,
        backend=None,
        *,
        clock=time.monotonic,
        wall_clock=time.time,
        sleep=time.sleep,
        probe_duration=_probe_duration_sec,
        poll_interval_sec: float = 2.0,
        sdk_timeout_sec: float = 30.0,
        progress_timeout_sec: float = 10.0,
    ):
        self._config = config
        self._logger = get_logger(__name__, config.log_level)
        self._clock = clock
        self._wall_clock = wall_clock
        self._sleep = sleep
        self._probe_duration = probe_duration
        self._poll_interval_sec = poll_interval_sec
        self._sdk_timeout_sec = sdk_timeout_sec
        self._progress_timeout_sec = progress_timeout_sec
        self._backend = backend if backend is not None else ModalBackend()
        # The job in flight (for /status to look up GPU snapshots); from creating the
        # job id until cleanup ends
        self._active_job_id: Optional[str] = None
        self._check_prerequisites()
        # When the bot is killed mid-job nobody deletes the upload, so sweep once on load
        self.cleanup_stale_uploads(_STALE_UPLOAD_HOURS)

    def _sdk(self, fn, timeout_sec: Optional[float] = None):
        """Run one SDK call with a time limit (not uploads: a large upload can take long anyway)."""
        return _SdkCall(fn).result(self._sdk_timeout_sec if timeout_sec is None else timeout_sec)

    def cleanup_stale_uploads(self, max_age_hours: float, now: Optional[float] = None) -> int:
        """Delete entries older than the threshold from the uploads Volume and return how many; failures only log a warning."""
        now = self._wall_clock() if now is None else now
        try:
            entries = self._sdk(self._backend.list_uploads)
        except Exception as e:
            self._logger.warning(f"Listing the uploads Volume failed; skipping the leftover sweep: {e}")
            return 0
        removed = 0
        for path, mtime in entries:
            if now - mtime < max_age_hours * 3600:
                continue
            try:
                self._sdk(lambda: self._backend.remove_upload(path))
                removed += 1
            except Exception as e:
                self._logger.warning(f"Deleting leftover upload {path} failed: {e}")
        if removed:
            self._logger.info(f"Removed {removed} leftover upload(s) (older than {max_age_hours:g} hours)")
        return removed

    def _check_prerequisites(self) -> None:
        has_env_token = os.getenv("MODAL_TOKEN_ID") or os.getenv("MODAL_TOKEN_SECRET")
        has_toml = os.path.exists(os.path.expanduser("~/.modal.toml"))
        if not has_env_token and not has_toml:
            raise RuntimeError(
                "No Modal credentials found: set MODAL_TOKEN_ID and "
                "MODAL_TOKEN_SECRET in .env, or run modal setup on the host"
            )
        try:
            self._sdk(self._backend.verify_deployed)
        except RemoteNotDeployedError as exc:
            raise RuntimeError(
                f"The transcription function is not on Modal; run modal deploy modal_app.py first ({exc})"
            ) from exc
        except RemoteAuthError as exc:
            raise RuntimeError(
                f"Modal rejected the credentials; check MODAL_TOKEN_ID and "
                f"MODAL_TOKEN_SECRET in .env ({exc})"
            ) from exc
        except (RemoteConnectionError, RemoteCallTimeout) as exc:
            raise RuntimeError(f"Cannot connect to Modal; check the network ({exc})") from exc

    def transcribe(
        self,
        audio: str,
        language: Optional[str] = None,
        return_time_stamps: bool = False,
    ) -> list[ASRResult]:
        raise NotImplementedError("The remote engine only supports whole-file transcription (transcribe_remote)")

    def transcribe_remote(self, file_path, cancel_event=None, on_progress=None):
        """Upload the original file, submit the job and wait; result shaped like the container's."""
        job_id = uuid.uuid4().hex
        self._active_job_id = job_id
        remote_path = f"{job_id}/audio{os.path.splitext(file_path)[1]}"
        report = _StageReporter(on_progress, self._logger)
        handle = None
        try:
            report(f"上傳中（{_format_size(os.path.getsize(file_path))}）")
            self._backend.upload(file_path, remote_path)
            # Probe the length (ffprobe takes up to 30 seconds) before the cancel check,
            # so a /stop sent meanwhile still blocks the submission
            limit_sec = self._job_time_limit_sec(file_path)
            if cancel_event is not None and cancel_event.is_set():
                raise TranscriptionCancelled("Transcription cancelled")
            settings = _pipeline_settings(self._config)
            spawn_call = _SdkCall(
                lambda: self._backend.spawn(
                    job_id=job_id, audio_path=remote_path, settings=settings
                ),
                start=False,
            )
            try:
                # Starting must be inside the guarded block too: Ctrl-C may arrive just
                # as the thread starts
                spawn_call.start()
                handle = spawn_call.result(self._sdk_timeout_sec)
                # A killed process cannot cancel its job; this id lets it be cancelled by hand
                self._logger.info(f"Remote job submitted (call id: {handle.call_id})")
            except KeyboardInterrupt:
                # Ctrl-C during submission: the cloud may have accepted the job, so wait
                # for the handle and cancel it
                self._cancel_late_submission(spawn_call)
                raise
            except RemoteCallTimeout as e:
                # Stop waiting on a stuck submission, but the cloud may have accepted it:
                # cancel the handle as soon as it arrives
                spawn_call.on_late_result(self._cancel_best_effort)
                raise RuntimeError(f"Submitting the remote job timed out; check the connection to Modal: {e}") from e
            deadline = self._clock() + limit_sec
            report("等待 GPU 啟動")
            payload = self._wait_for_result(
                handle, job_id, cancel_event, report, deadline, limit_sec
            )
            return self._result_from_payload(payload)
        except KeyboardInterrupt:
            # Ctrl-C in the CLI: stop the submitted cloud job, or it keeps running and
            # billing
            if handle is not None:
                self._cancel_best_effort(handle)
            raise
        finally:
            # A cancelled remote job's container is terminated before its own finally
            # runs, so the cleanup is done here
            self._cleanup_job(job_id)
            self._active_job_id = None

    @property
    def active_job_id(self) -> Optional[str]:
        """The job in flight, or None; /status reads it together with its state lines."""
        return self._active_job_id

    def remote_gpu_status(self, job_id: Optional[str]) -> RemoteGpuStatus:
        """
        GPU status for the bot's /status; backend failures or timeouts are raised as is.

        A snapshot's at is the container's Unix time, so its age is computed with the
        wall clock (the monotonic clock is only for deadlines).

        job_id is the active_job_id the caller read with the file it shows; the job
        in flight may have changed since, so it is not read again here.
        """
        if job_id is not None:
            snapshot = self._sdk(
                lambda: self._backend.read_gpu_snapshot(job_id), self._progress_timeout_sec
            )
            if not snapshot:
                return RemoteGpuStatus("starting")
            # Clock skew between the two hosts can make a snapshot look like it is from
            # the future; count that as 0 seconds
            age = max(0, int(self._wall_clock() - snapshot["at"]))
            return RemoteGpuStatus(
                "snapshot",
                csv_row=snapshot["csv"],
                age_sec=age,
                ram_used_mb=snapshot.get("ram_used_mb"),
            )
        containers = self._sdk(self._backend.container_count, self._progress_timeout_sec)
        return RemoteGpuStatus("idle", containers=containers)

    def _cleanup_job(self, job_id: str) -> None:
        for action, call in (
            ("deleting the upload", lambda: self._backend.remove_upload(job_id)),
            ("deleting the progress entry", lambda: self._backend.clear_progress(job_id)),
        ):
            try:
                self._sdk(call)
            except Exception as e:
                self._logger.warning(f"Remote job {job_id}: {action} failed (the result is not affected): {e}")

    def _job_time_limit_sec(self, file_path: str) -> float:
        """
        Local overall deadline: max(20 minutes, audio length × 0.5), using the length
        limit when the length is unknown.

        Modal's function timeout excludes queueing and restarts with every retry, and a
        crashing container is retried forever, so it cannot stop a stuck job from
        billing on; this deadline is the real limit.
        """
        duration = self._probe_duration(file_path)
        if duration is None:
            duration = self._config.max_audio_duration_sec
        return max(_MIN_JOB_TIME_LIMIT_SEC, duration * 0.5)

    def _wait_for_result(
        self, handle, job_id, cancel_event, report, deadline, limit_sec
    ) -> dict:
        failures = 0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                self._cancel_best_effort(handle)
                raise TranscriptionCancelled("Transcription cancelled")
            try:
                done, value = self._sdk(handle.poll)
            except RemoteJobFailed as e:
                # The remote body starts its message with the original exception's type name
                error = DamagedAudioError if str(e).startswith("DamagedAudioError:") else RuntimeError
                raise error(f"Remote transcription failed: {e}") from e
            except Exception as e:
                # A local connection glitch: the job keeps running in the cloud (spawn
                # survives disconnects), so retry a few times before giving up
                failures += 1
                self._logger.warning(f"Reading the remote job status failed (attempt {failures}): {e}")
                if failures >= _MAX_POLL_FAILURES:
                    self._cancel_best_effort(handle)
                    raise RuntimeError(
                        f"Could not read the remote job status {failures} times in a row; gave up and cancelled: {e}"
                    ) from e
            else:
                failures = 0
                if done:
                    return value
                self._report_remote_stage(job_id, report)
            if self._clock() >= deadline:
                self._cancel_best_effort(handle)
                raise RuntimeError(f"Remote transcription timed out: over the local deadline of {limit_sec:.0f} seconds; cancelled")
            self._sleep(self._poll_interval_sec)

    def _report_remote_stage(self, job_id, report) -> None:
        try:
            item = self._sdk(
                lambda: self._backend.read_progress(job_id), self._progress_timeout_sec
            )
        except Exception as e:
            self._logger.debug(f"Reading remote progress failed (transcription continues): {e}")
            return
        # An entry that is not a dict comes from an older container; skip it
        if isinstance(item, dict) and item.get("stage"):
            report(item["stage"], run=item.get("run"))

    def _cancel_late_submission(self, spawn_call) -> None:
        try:
            handle = spawn_call.result(self._sdk_timeout_sec)
        except RemoteCallTimeout as e:
            # Still no answer: leave it to the late callback, which cancels the handle as
            # soon as it arrives if the process is still alive
            spawn_call.on_late_result(self._cancel_best_effort)
            self._logger.warning(f"Interrupted during submission; the submission result did not arrive: {e}")
            return
        except BaseException as e:
            # E.g. Ctrl-C pressed again: stop waiting, but still cancel the handle if it
            # arrives late
            spawn_call.on_late_result(self._cancel_best_effort)
            self._logger.warning(f"Interrupted during submission; cannot tell whether the cloud accepted the job: {e!r}")
            return
        self._cancel_best_effort(handle)

    def _cancel_best_effort(self, handle) -> None:
        try:
            self._sdk(handle.cancel)
        except Exception as e:
            self._logger.error(
                f"Cancelling the remote job failed; stop it by hand on the Modal dashboard (call id: {handle.call_id}): {e}"
            )

    def _result_from_payload(self, payload) -> TranscriptResult:
        try:
            segments = segments_from_json(payload["segments"])
            # A GPU side deployed before this key existed sends none: no damage reported
            audio_damaged = _audio_damaged_from_json(payload.get("audio_damaged", False))
        except (KeyError, TypeError, ValueError) as e:
            raise RuntimeError(f"The remote result has the wrong format: {e!r}") from e
        gpu = payload.get("gpu")
        if gpu:
            self._logger.info(f"Remote transcription used GPU: {gpu}")
        return result_from_segments(segments, self._config, audio_damaged)
