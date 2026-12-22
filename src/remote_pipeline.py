"""
The transcription body run inside the Modal container (plain Python, no modal import).

The function in `modal_app.py` only feeds the real Volumes, progress Dict and container
state into `run_job`, so the logic here can be tested locally with fakes.
"""

import os
import threading
import time
import uuid

from .gpu_status import query_nvidia_smi, read_used_ram_mb
from .logger import get_logger
from .remote_contract import (
    GPU_SNAPSHOT_INTERVAL_SEC,
    PIPELINE_SETTING_KEYS,
    UPLOADS_MOUNT,
    gpu_snapshot_key,
    segments_to_json,
)
from .transcriber import transcribe_file

# Wait limit for nvidia-smi in the container: a stuck query costs at most one snapshot
_GPU_QUERY_TIMEOUT_SEC = 10


def _logger():
    return get_logger(__name__)


def _apply_settings(config, settings: dict) -> None:
    """
    Write the job's pipeline settings into the settings object the container shares.

    MossModel reads the settings object it holds (self._config), so it must be changed
    in place, not replaced; keys not on the list are ignored, so other fields of the
    local settings neither leak nor get changed.
    """
    for key, value in settings.items():
        if key not in PIPELINE_SETTING_KEYS:
            _logger().warning(f"Ignoring a setting not on the pipeline settings list: {key}")
            continue
        setattr(config, key, value)


class PipelineState:
    """Settings and model shared across jobs in one container (a warm container reuses them without restarting the sidecar)."""

    def __init__(self, config, load_model):
        self.config = config
        self._load_model = load_model
        self.model = None

    def get_model(self):
        if self.model is None:
            self.model = self._load_model(self.config)
        return self.model


class GpuSnapshotSampler:
    """
    During a job, periodically write nvidia-smi's raw output into the progress Dict for
    the bot's /status.

    stop() only sets the stop flag and does not wait for a query or write in flight:
    stuck monitoring must not hold up the transcription result. A write already in
    flight before the stop may land after the bot's cleanup and leave an orphan key; the
    bot reads only the keys of the job in progress, so it is never shown.
    """

    def __init__(
        self,
        job_id: str,
        sink,
        *,
        query=None,
        wall_clock=time.time,
        interval_sec: float = GPU_SNAPSHOT_INTERVAL_SEC,
        wait=None,
        read_ram=read_used_ram_mb,
    ):
        self._key = gpu_snapshot_key(job_id)
        self._sink = sink
        self._query = query or (lambda: query_nvidia_smi(timeout_sec=_GPU_QUERY_TIMEOUT_SEC))
        self._wall_clock = wall_clock
        self._interval_sec = interval_sec
        self._read_ram = read_ram
        self._stop = threading.Event()
        self._wait = wait or self._stop.wait
        self._thread = None

    def sample_once(self) -> None:
        try:
            csv_text = self._query()
        except Exception as e:
            _logger().warning(f"GPU snapshot query failed (transcription continues): {e}")
            return
        payload = {"csv": csv_text, "at": self._wall_clock()}
        # The /status RAM must come from this container too; if it cannot be read, send
        # only the GPU
        try:
            ram_used_mb = self._read_ram()
            if ram_used_mb is not None:
                payload["ram_used_mb"] = int(ram_used_mb)
        except Exception as e:
            _logger().warning(f"Reading the container's memory failed (transcription continues): {e}")
        # The Dict keeps only the latest sample; the log keeps them all, so peaks per
        # stage can be read off by time afterwards
        _logger().info(
            f"GPU sample: {csv_text.strip()} | ram_used_mb={payload.get('ram_used_mb')}"
        )
        try:
            self._sink(self._key, payload)
        except Exception as e:
            _logger().warning(f"Writing the GPU snapshot failed (transcription continues): {e}")

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._wait(self._interval_sec)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="gpu-snapshot", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


def run_job(
    job_id: str,
    audio_path: str,
    settings: dict,
    *,
    state: PipelineState,
    uploads_volume,
    cache_volume,
    progress_sink,
    gpu_name=None,
    gpu_sampler_factory=None,
) -> dict:
    """
    Transcribe one uploaded audio file and return a result of plain JSON types only.

    Any pipeline exception becomes a built-in RuntimeError (the message keeps the
    original type and text): the client reads the built-in TimeoutError from
    `FunctionCall.get(timeout=0)` as "still running", and a sidecar timeout raises the
    built-in TimeoutError too, so passing it up as is would look unfinished; a built-in
    type also guarantees the client can restore the exception.

    gpu_sampler_factory(job_id): optional, returns a GPU snapshot sampler with start /
    stop that spans the whole pipeline (stopped on success or failure).

    progress_sink(job_id, item) stores the whole progress entry {"run", "stage"}.
    run differs on every run of the job, so the client can tell a rerun (the
    container crashed and Modal ran the call again) even when its first stage
    repeats the last text it saw.
    """
    run = uuid.uuid4().hex
    sampler = gpu_sampler_factory(job_id) if gpu_sampler_factory is not None else None
    try:
        # A running warm container must reload to see the file the bot just uploaded
        uploads_volume.reload()
        _apply_settings(state.config, settings)
        if sampler is not None:
            sampler.start()
        result = transcribe_file(
            state.get_model(),
            os.path.join(UPLOADS_MOUNT, audio_path),
            state.config,
            on_progress=lambda text: progress_sink(job_id, {"run": run, "stage": text}),
        )
        return {
            "language": result.language,
            # time_stamps is None when there is no speech; the contract always gives a list
            "segments": segments_to_json(result.time_stamps or []),
            "gpu": gpu_name,
            # False, True (damaged, where is unknown) or the unreadable spans
            "audio_damaged": (
                [[float(start), float(end)] for start, end in result.audio_damaged]
                if isinstance(result.audio_damaged, list)
                else result.audio_damaged
            ),
        }
    except Exception as exc:
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc
    finally:
        if sampler is not None:
            sampler.stop()
        # Keep the Triton / Inductor compile cache for later containers; it is only a
        # speed-up, so a failure does not affect the result
        try:
            cache_volume.commit()
        except Exception as e:
            _logger().warning(f"Committing the compile cache Volume failed (the result is not affected): {e}")
