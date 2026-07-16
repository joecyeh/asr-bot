"""
ASR 模型載入模組。

2026-07 實驗定案僅保留 FireRedASR2-AED（sidecar 架構）。
多引擎版本保留於 git tag multi-engine-final。
"""

from .asr_base import ASRModelBase
from .config import AppConfig, SUPPORTED_ENGINES


def load_model(config: AppConfig) -> ASRModelBase:
    """
    根據設定載入 ASR 模型。

    Args:
        config: 應用程式設定。

    Returns:
        ASRModelBase: 已初始化的 ASR 模型。
    """
    engine = config.asr_engine.lower()

    if engine == "firered":
        from .firered_model import load_firered_model
        return load_firered_model(config)

    raise ValueError(
        f"不支援的 ASR 引擎：{engine}，"
        f"請選擇 {' / '.join(repr(e) for e in SUPPORTED_ENGINES)}"
    )
