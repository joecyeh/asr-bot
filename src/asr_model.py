"""
ASR 模型載入模組（引擎分派器）。

根據設定中的 asr_engine 選擇載入對應的 ASR 模型。
"""

from .asr_base import ASRModelBase
from .config import AppConfig


def load_model(config: AppConfig) -> ASRModelBase:
    """
    根據設定載入 ASR 模型。

    Args:
        config: 應用程式設定。

    Returns:
        ASRModelBase: 已初始化的 ASR 模型（Qwen 或 Breeze）。
    """
    engine = config.asr_engine.lower()

    if engine == "breeze":
        from .breeze_model import load_breeze_model
        return load_breeze_model(config)
    elif engine == "qwen":
        from .qwen_model import load_qwen_model
        return load_qwen_model(config)
    else:
        raise ValueError(
            f"不支援的 ASR 引擎：{engine}，請選擇 'qwen' 或 'breeze'"
        )
