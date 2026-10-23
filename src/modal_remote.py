"""
Modal 雲端轉錄引擎（ASR_ENGINE=modal）。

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
# 與本機 cleanup_stale_temp_files 的每日清理門檻一致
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
    """用 ffprobe 取音檔時長（秒）；取不到回 None（與 bot 的同名函式同邏輯）。"""
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error",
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


class RemoteNotDeployedError(Exception):
    """Modal 上查不到已部署的 function。"""


class RemoteAuthError(Exception):
    """Modal 憑證被拒。"""


class RemoteConnectionError(Exception):
    """連不上 Modal（網路或服務問題）。"""


class RemoteJobFailed(RuntimeError):
    """遠端工作本身失敗（管線例外、超過函式 timeout、結果過期）；不該重試。"""


class RemoteCallTimeout(Exception):
    """一次 Modal SDK 呼叫在時限內沒有回應（網路或服務卡住）；當作一次連線失敗。"""


@dataclass(frozen=True)
class RemoteGpuStatus:
    """
    遠端 GPU 狀態（給 /status）。

    kind：snapshot＝轉錄中且有快照（csv_row、age_sec）；starting＝工作進行中但
    還沒有快照（上傳中、等 GPU）；idle＝沒有工作（containers＝目前容器數）。
    """

    kind: str
    csv_row: Optional[str] = None
    age_sec: Optional[int] = None
    containers: Optional[int] = None
    ram_used_mb: Optional[int] = None  # 容器已用記憶體；舊快照或讀不到時為 None


class _SdkCall:
    """
    在背景執行緒跑一次 Modal SDK 呼叫，讓呼叫端可以設等待上限。

    SDK 的網路呼叫本身沒有總時限，網路卡住時會無限等；那樣本機總時限、/stop
    都會失效，bot 的佇列也會整個卡住。執行緒無法強制終止，逾時的呼叫留在背景
    （daemon），呼叫端照常往下走。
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
        except BaseException as e:  # 包含 KeyboardInterrupt 等，交回呼叫端處理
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
        呼叫端放棄等待後，若呼叫之後才成功完成，就把結果交給 callback（在背景執行緒）。

        用在提交：雲端可能已接受工作、handle 卻晚到；不處理的話那件工作沒人取消。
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
            raise RemoteCallTimeout(f"Modal 呼叫超過 {timeout_sec:g} 秒沒有回應")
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
            self._logger.warning(f"進度回呼失敗（不影響轉錄）：{e}")


class _ModalJobHandle:
    """一件已提交的遠端工作（包著 modal.FunctionCall）。"""

    def __init__(self, call, modal_module):
        self._call = call
        self._modal = modal_module

    @property
    def call_id(self) -> str:
        return self._call.object_id

    def poll(self):
        """
        回傳 (是否完成, 結果)。

        `get(timeout=0)` 結果未就緒時丟的是 Python 內建 TimeoutError——這是唯一的
        「還在跑」。遠端端的失敗（超過函式 timeout、結果過期、遠端本體轉成
        RuntimeError 的管線例外）一律轉成 RemoteJobFailed；其餘（連線問題）原樣
        拋出，由呼叫端當暫時性錯誤重試。
        """
        exc = self._modal.exception
        try:
            return True, self._call.get(timeout=0)
        except TimeoutError:
            return False, None
        except exc.FunctionTimeoutError as e:
            raise RemoteJobFailed(f"遠端逾時：{e}") from e
        except exc.OutputExpiredError as e:
            raise RemoteJobFailed(f"遠端結果已過期：{e}") from e
        except RuntimeError as e:
            raise RemoteJobFailed(str(e)) from e

    def cancel(self) -> None:
        # 一般 cancel 對已在執行的程式是否有效未經驗證；直接終止容器最確實
        self._call.cancel(terminate_containers=True)


class ModalBackend:
    """封裝 `modal` SDK 呼叫的真實後端。"""

    def __init__(self):
        # 延後匯入：modal 在匯入時讀環境變數，load_config() 的 load_dotenv() 要先跑
        import modal

        self._modal = modal
        self._function = modal.Function.from_name(APP_NAME, FUNCTION_NAME)
        self._uploads = modal.Volume.from_name(UPLOADS_VOLUME_NAME, create_if_missing=True)
        self._progress = None

    def verify_deployed(self) -> None:
        # from_name 是延遲查找，hydrate() 才真的向伺服器確認 function 存在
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
        # batch 的 context 離開時檔案才真的寫進 Volume，之後才能提交工作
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
    """把整檔轉錄交給 Modal 雲端 GPU 的引擎物件。"""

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
        # 進行中的工作（給 /status 查 GPU 快照）；從產生 job id 到清理完成
        self._active_job_id: Optional[str] = None
        self._check_prerequisites()
        # bot 在工作中途被殺時，上傳檔沒人刪：載入時先掃一次
        self.cleanup_stale_uploads(_STALE_UPLOAD_HOURS)

    def _sdk(self, fn, timeout_sec: Optional[float] = None):
        """以時限執行一次 SDK 呼叫（上傳除外：大檔上傳本來就可能很久）。"""
        return _SdkCall(fn).result(self._sdk_timeout_sec if timeout_sec is None else timeout_sec)

    def cleanup_stale_uploads(self, max_age_hours: float, now: Optional[float] = None) -> int:
        """刪除上傳 Volume 內超過門檻的項目，回傳刪除數；失敗只記警告。"""
        now = self._wall_clock() if now is None else now
        try:
            entries = self._sdk(self._backend.list_uploads)
        except Exception as e:
            self._logger.warning(f"列出上傳 Volume 失敗，略過殘留掃除：{e}")
            return 0
        removed = 0
        for path, mtime in entries:
            if now - mtime < max_age_hours * 3600:
                continue
            try:
                self._sdk(lambda: self._backend.remove_upload(path))
                removed += 1
            except Exception as e:
                self._logger.warning(f"刪除殘留上傳檔 {path} 失敗：{e}")
        if removed:
            self._logger.info(f"已清除 {removed} 個殘留上傳檔（超過 {max_age_hours:g} 小時）")
        return removed

    def _check_prerequisites(self) -> None:
        has_env_token = os.getenv("MODAL_TOKEN_ID") or os.getenv("MODAL_TOKEN_SECRET")
        has_toml = os.path.exists(os.path.expanduser("~/.modal.toml"))
        if not has_env_token and not has_toml:
            raise RuntimeError(
                "找不到 Modal 憑證：請在 .env 設定 MODAL_TOKEN_ID 與 "
                "MODAL_TOKEN_SECRET，或在主機執行 modal setup"
            )
        try:
            self._sdk(self._backend.verify_deployed)
        except RemoteNotDeployedError as exc:
            raise RuntimeError(
                f"Modal 上找不到轉錄 function，請先執行 modal deploy modal_app.py（{exc}）"
            ) from exc
        except RemoteAuthError as exc:
            raise RuntimeError(
                f"Modal 拒絕憑證，請確認 .env 的 MODAL_TOKEN_ID 與 "
                f"MODAL_TOKEN_SECRET（{exc}）"
            ) from exc
        except (RemoteConnectionError, RemoteCallTimeout) as exc:
            raise RuntimeError(f"無法連線到 Modal，請檢查網路（{exc}）") from exc

    def transcribe(
        self,
        audio: str,
        language: Optional[str] = None,
        return_time_stamps: bool = False,
    ) -> list[ASRResult]:
        raise NotImplementedError("遠端引擎只支援整檔轉錄（transcribe_remote）")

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
            # 查長度（ffprobe 最多 30 秒）要在取消檢查之前，期間按的 /stop 才擋得住提交
            limit_sec = self._job_time_limit_sec(file_path)
            if cancel_event is not None and cancel_event.is_set():
                raise TranscriptionCancelled("轉錄已取消")
            settings = _pipeline_settings(self._config)
            spawn_call = _SdkCall(
                lambda: self._backend.spawn(
                    job_id=job_id, audio_path=remote_path, settings=settings
                ),
                start=False,
            )
            try:
                # 啟動也要在保護區內：Ctrl-C 可能在執行緒剛啟動時就到
                spawn_call.start()
                handle = spawn_call.result(self._sdk_timeout_sec)
            except KeyboardInterrupt:
                # 提交途中按 Ctrl-C：雲端可能已接受工作，等提交回來拿到 handle 再取消
                self._cancel_late_submission(spawn_call)
                raise
            except RemoteCallTimeout as e:
                # 提交卡住不等了，但雲端可能已接受：handle 晚到時一到就取消
                spawn_call.on_late_result(self._cancel_best_effort)
                raise RuntimeError(f"提交遠端工作逾時，請檢查與 Modal 的連線：{e}") from e
            deadline = self._clock() + limit_sec
            report("等待 GPU 啟動")
            payload = self._wait_for_result(
                handle, job_id, cancel_event, report, deadline, limit_sec
            )
            return self._result_from_payload(payload)
        except KeyboardInterrupt:
            # CLI 的 Ctrl-C：已提交的雲端工作要停掉，否則會繼續跑、繼續計費
            if handle is not None:
                self._cancel_best_effort(handle)
            raise
        finally:
            # 遠端被取消時容器會被終止、自己的 finally 跑不到，所以清理責任在這裡
            self._cleanup_job(job_id)
            self._active_job_id = None

    @property
    def active_job_id(self) -> Optional[str]:
        """The job in flight, or None; /status reads it together with its state lines."""
        return self._active_job_id

    def remote_gpu_status(self, job_id: Optional[str]) -> RemoteGpuStatus:
        """
        給 bot /status 的 GPU 狀態；後端失敗或逾時原樣拋出。

        快照的 at 是容器的 Unix 時間，距今秒數要用 wall clock 算（單調時鐘只給時限用）。

        job_id is the active_job_id the caller read with the file it shows; the job
        in flight may have changed since, so it is not read again here.
        """
        if job_id is not None:
            snapshot = self._sdk(
                lambda: self._backend.read_gpu_snapshot(job_id), self._progress_timeout_sec
            )
            if not snapshot:
                return RemoteGpuStatus("starting")
            # 兩台主機的時差可能讓快照看起來來自未來，當 0 秒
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
            ("刪除上傳檔", lambda: self._backend.remove_upload(job_id)),
            ("刪除進度項", lambda: self._backend.clear_progress(job_id)),
        ):
            try:
                self._sdk(call)
            except Exception as e:
                self._logger.warning(f"遠端工作 {job_id} {action}失敗（不影響結果）：{e}")

    def _job_time_limit_sec(self, file_path: str) -> float:
        """
        本機總時限：max(20 分鐘, 音檔長度 × 0.5)，長度取不到時以時長上限代替。

        Modal 的函式 timeout 不含排隊、每次重試重新計時，容器崩潰還會無限重試，
        擋不住一件卡住的工作持續計費；這個時限才是真正的上限。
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
                raise TranscriptionCancelled("轉錄已取消")
            try:
                done, value = self._sdk(handle.poll)
            except RemoteJobFailed as e:
                raise RuntimeError(f"遠端轉錄失敗：{e}") from e
            except Exception as e:
                # 本機連線抖動：工作在雲端照跑（spawn 不怕斷線），重試幾次再放棄
                failures += 1
                self._logger.warning(f"讀取遠端工作狀態失敗（第 {failures} 次）：{e}")
                if failures >= _MAX_POLL_FAILURES:
                    self._cancel_best_effort(handle)
                    raise RuntimeError(
                        f"連續 {failures} 次讀不到遠端工作狀態，已放棄並取消：{e}"
                    ) from e
            else:
                failures = 0
                if done:
                    return value
                self._report_remote_stage(job_id, report)
            if self._clock() >= deadline:
                self._cancel_best_effort(handle)
                raise RuntimeError(f"遠端轉錄逾時：超過本機總時限 {limit_sec:.0f} 秒，已取消")
            self._sleep(self._poll_interval_sec)

    def _report_remote_stage(self, job_id, report) -> None:
        try:
            item = self._sdk(
                lambda: self._backend.read_progress(job_id), self._progress_timeout_sec
            )
        except Exception as e:
            self._logger.debug(f"讀取遠端進度失敗（不影響轉錄）：{e}")
            return
        # An entry that is not a dict comes from an older container; skip it
        if isinstance(item, dict) and item.get("stage"):
            report(item["stage"], run=item.get("run"))

    def _cancel_late_submission(self, spawn_call) -> None:
        try:
            handle = spawn_call.result(self._sdk_timeout_sec)
        except RemoteCallTimeout as e:
            # 還是沒回來：交給晚到回呼，行程若還活著，handle 一到就取消
            spawn_call.on_late_result(self._cancel_best_effort)
            self._logger.warning(f"提交途中中斷，等不到提交結果：{e}")
            return
        except BaseException as e:
            # 例如又按了一次 Ctrl-C：不再等，但 handle 晚到時仍要取消
            spawn_call.on_late_result(self._cancel_best_effort)
            self._logger.warning(f"提交途中中斷，無法確認雲端是否已接受工作：{e!r}")
            return
        self._cancel_best_effort(handle)

    def _cancel_best_effort(self, handle) -> None:
        try:
            self._sdk(handle.cancel)
        except Exception as e:
            self._logger.error(
                f"取消遠端工作失敗，請到 Modal 儀表板手動停止（call id：{handle.call_id}）：{e}"
            )

    def _result_from_payload(self, payload) -> TranscriptResult:
        try:
            segments = segments_from_json(payload["segments"])
        except (KeyError, TypeError, ValueError) as e:
            raise RuntimeError(f"遠端回傳格式不符：{e!r}") from e
        gpu = payload.get("gpu")
        if gpu:
            self._logger.info(f"遠端轉錄使用 GPU：{gpu}")
        return result_from_segments(segments, self._config)
