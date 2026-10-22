"""
Modal 容器內執行的轉錄本體（純 Python，不 import modal）。

`modal_app.py` 的 function 只負責把真的 Volume、進度 Dict 與容器狀態餵進
`run_job`；這裡的邏輯因此能在本機用假物件測試。
"""

import os

from .logger import get_logger
from .remote_contract import PIPELINE_SETTING_KEYS, UPLOADS_MOUNT, segments_to_json
from .transcriber import transcribe_file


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
) -> dict:
    """
    轉錄一件上傳的音檔，回傳只含 JSON 基本型別的結果。

    管線的任何例外都轉成內建 RuntimeError（訊息含原型別與文字）：客戶端以
    `FunctionCall.get(timeout=0)` 的內建 TimeoutError 判斷「還在跑」，sidecar
    逾時丟的也是內建 TimeoutError，原樣上拋會被誤認成未完成；內建型別也
    保證客戶端一定能還原例外。
    """
    try:
        # 執行中的溫容器要 reload 才看得到 bot 剛上傳的檔
        uploads_volume.reload()
        _apply_settings(state.config, settings)
        result = transcribe_file(
            state.get_model(),
            os.path.join(UPLOADS_MOUNT, audio_path),
            state.config,
            on_progress=lambda text: progress_sink(job_id, text),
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
        # Triton／Inductor 編譯快取留給之後的容器；只是效能最佳化，失敗不影響結果
        try:
            cache_volume.commit()
        except Exception as e:
            _logger().warning(f"編譯快取 Volume commit 失敗（不影響結果）：{e}")
