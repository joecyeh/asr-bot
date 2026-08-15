"""
Breeze-ASR-26 模型模組（faster-whisper / CTranslate2）。

使用 paulpengtw/faster-whisper-Breeze-ASR-26（MediaTek Breeze-ASR-26 的
CT2 轉換版，Whisper-large-v2 微調），針對台灣國語／台語／中英夾雜最佳化，
原生輸出繁體中文，無需 OpenCC 轉換。

2026-08 於 RTX 4060 實測：CT2 float16 比 HF transformers 路徑快 2.7-3.3 倍，
VRAM 峰值約 5GB（HF 詞級時間戳路徑需 10GB 級）。

生命週期：close() 釋放模型（配合 bot 的閒置釋放機制），下一次
transcribe() 自動重新載入（與 FireRed sidecar 的自動重啟行為一致）。
"""

import ctypes
import glob
import os

from .asr_base import ASRModelBase, ASRResult, ASRSegment
from .config import AppConfig
from .logger import get_logger
from .transcriber import _join_texts

_nvidia_libs_loaded = False


def _preload_nvidia_libs(logger) -> None:
    """
    預載 pip 版 torch 附帶的 cuBLAS / cuDNN 動態庫。

    CTranslate2 需要 libcublas.so.12 與 libcudnn 系列，但不會自動搜尋
    site-packages/nvidia/ 下的 wheel 版函式庫；以 RTLD_GLOBAL 先載入，
    讓後續 dlopen 直接命中。找不到或載入失敗一律靜默跳過
    （系統層已裝好 CUDA 函式庫時本來就不需要）。
    """
    global _nvidia_libs_loaded
    if _nvidia_libs_loaded:
        return
    _nvidia_libs_loaded = True
    try:
        import nvidia
    except ImportError:
        return
    # 用 __path__ 而非 __file__：部分 torch 版本的 nvidia wheels 是
    # namespace package，__file__ 為 None（__path__ 兩種形態都有）
    for base in list(getattr(nvidia, "__path__", [])):
        for pkg in ("cublas", "cudnn"):
            for so in sorted(glob.glob(os.path.join(base, pkg, "lib", "*.so*"))):
                try:
                    ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    # wheel 內個別函式庫可能彼此依賴而暫時載不起來，不影響主流程
                    logger.debug(f"預載 {so} 失敗，略過")


class BreezeCT2Model(ASRModelBase):
    """Breeze-ASR-26 CT2（faster-whisper）封裝。"""

    def __init__(self, config: AppConfig):
        self._config = config
        self._logger = get_logger(__name__, config.log_level)
        self._model = None
        self._load()

    # ---- 生命週期 ----

    def _load(self) -> None:
        from faster_whisper import WhisperModel

        cfg = self._config
        _preload_nvidia_libs(self._logger)

        # config.device 形如 "cuda:0" / "cpu"；CT2 以 device + device_index 表示
        if cfg.device.startswith("cuda"):
            device = "cuda"
            device_index = int(cfg.device.split(":")[1]) if ":" in cfg.device else 0
            compute_type = cfg.breeze_compute_type
        else:
            device = "cpu"
            device_index = 0
            # CPU 不支援 float16，退到 int8（明確覆寫仍以設定為準）
            compute_type = (
                "int8"
                if cfg.breeze_compute_type == "float16"
                else cfg.breeze_compute_type
            )

        self._logger.info(
            f"正在載入 Breeze-ASR-26（CT2）：{cfg.breeze_model}"
            f"（device={device}, compute_type={compute_type}）..."
        )
        self._model = WhisperModel(
            cfg.breeze_model,
            device=device,
            device_index=device_index,
            compute_type=compute_type,
        )
        self._logger.info("Breeze-ASR-26（CT2）載入完成 ✓")

    def _ensure_loaded(self):
        """close() 釋放後（閒置釋放機制）自動重新載入。"""
        if self._model is None:
            self._logger.info("Breeze 模型已釋放，重新載入...")
            self._load()
        return self._model

    def close(self) -> None:
        """釋放模型（CT2 記憶體隨 GC 回收）。"""
        if self._model is None:
            return
        self._model = None
        import gc

        gc.collect()

    # ---- ASRModelBase ----

    def transcribe(
        self,
        audio: str,
        language=None,
        return_time_stamps: bool = False,
    ) -> list[ASRResult]:
        """
        轉錄音訊檔案。

        vad_filter 固定關閉（bot 管線已有自己的 VAD 前處理）；
        Breeze 輸出即為繁體，無需簡繁轉換。
        """
        model = self._ensure_loaded()
        segments, _info = model.transcribe(
            audio,
            language=language or "zh",
            task="transcribe",
            beam_size=5,
            condition_on_previous_text=False,
            vad_filter=False,
        )

        parts = []
        time_stamps = [] if return_time_stamps else None
        # segments 是 generator，迭代時才實際執行推論
        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue
            parts.append(text)
            if time_stamps is not None:
                time_stamps.append(
                    ASRSegment(
                        text=text,
                        start_time=float(seg.start),
                        end_time=float(seg.end),
                    )
                )

        return [
            ASRResult(
                # 英數字交界補空格（中英夾雜時 " Hello"+" world" 不可黏成
                # "Helloworld"），與 transcriber 段落層級的串接規則一致
                text=_join_texts(parts),
                language="zh",
                time_stamps=time_stamps or None,
            )
        ]


def load_breeze_model(config: AppConfig) -> BreezeCT2Model:
    """載入 Breeze-ASR-26 CT2 模型。"""
    return BreezeCT2Model(config)
