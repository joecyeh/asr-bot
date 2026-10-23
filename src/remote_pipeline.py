"""
Modal 容器內執行的轉錄本體（純 Python，不 import modal）。

`modal_app.py` 的 function 只負責把真的 Volume、進度 Dict 與容器狀態餵進
`run_job`；這裡的邏輯因此能在本機用假物件測試。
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

# 容器內 nvidia-smi 的等待上限：查詢卡住時頂多少一次快照
_GPU_QUERY_TIMEOUT_SEC = 10


def _logger():
    return get_logger(__name__)


def _apply_settings(config, settings: dict) -> None:
    """
    把工作帶來的管線參數寫進容器共用的設定物件。

    MossModel 讀的是自己持有的那份設定（self._config），所以必須就地改，
    不能換一個新物件；清單外的鍵一律忽略，避免本機設定的其他欄位外流或被改。
    """
    for key, value in settings.items():
        if key not in PIPELINE_SETTING_KEYS:
            _logger().warning(f"忽略不在管線參數清單內的設定：{key}")
            continue
        setattr(config, key, value)


class PipelineState:
    """一個容器裡跨工作共用的設定與模型（溫容器重用，不重啟 sidecar）。"""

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
    工作期間定期把 nvidia-smi 的原始輸出寫進進度 Dict，給 bot 的 /status 顯示。

    stop() 只設停止旗標、不等在途的查詢或寫入：監測卡住不能拖住轉錄結果。
    停止前已在途的一次寫入可能在 bot 清理之後才落地、留下孤兒鍵；bot 只讀
    進行中工作的鍵，不會顯示出來。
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
            _logger().warning(f"GPU 快照查詢失敗（不影響轉錄）：{e}")
            return
        payload = {"csv": csv_text, "at": self._wall_clock()}
        # /status 的 RAM 也要是這台容器的；讀不到就只送 GPU
        try:
            ram_used_mb = self._read_ram()
            if ram_used_mb is not None:
                payload["ram_used_mb"] = int(ram_used_mb)
        except Exception as e:
            _logger().warning(f"讀取容器記憶體失敗（不影響轉錄）：{e}")
        # The Dict keeps only the latest sample; the log keeps them all, so peaks per
        # stage can be read off by time afterwards
        _logger().info(
            f"GPU sample: {csv_text.strip()} | ram_used_mb={payload.get('ram_used_mb')}"
        )
        try:
            self._sink(self._key, payload)
        except Exception as e:
            _logger().warning(f"GPU 快照寫入失敗（不影響轉錄）：{e}")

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
    轉錄一件上傳的音檔，回傳只含 JSON 基本型別的結果。

    管線的任何例外都轉成內建 RuntimeError（訊息含原型別與文字）：客戶端以
    `FunctionCall.get(timeout=0)` 的內建 TimeoutError 判斷「還在跑」，sidecar
    逾時丟的也是內建 TimeoutError，原樣上拋會被誤認成未完成；內建型別也
    保證客戶端一定能還原例外。

    gpu_sampler_factory(job_id)：選配，回傳有 start／stop 的 GPU 快照取樣器，
    跨越管線全程（成功或失敗都會停止）。

    progress_sink(job_id, item) stores the whole progress entry {"run", "stage"}.
    run differs on every run of the job, so the client can tell a rerun (the
    container crashed and Modal ran the call again) even when its first stage
    repeats the last text it saw.
    """
    run = uuid.uuid4().hex
    sampler = gpu_sampler_factory(job_id) if gpu_sampler_factory is not None else None
    try:
        # 執行中的溫容器要 reload 才看得到 bot 剛上傳的檔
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
            # 無語音時 time_stamps 是 None，契約一律給列表
            "segments": segments_to_json(result.time_stamps or []),
            "gpu": gpu_name,
        }
    except Exception as exc:
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc
    finally:
        if sampler is not None:
            sampler.stop()
        # Triton／Inductor 編譯快取留給之後的容器；只是效能最佳化，失敗不影響結果
        try:
            cache_volume.commit()
        except Exception as e:
            _logger().warning(f"編譯快取 Volume commit 失敗（不影響結果）：{e}")
