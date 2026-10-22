"""
ASR 模型載入模組。

firered = FireRedASR2-AED（sidecar 架構）；breeze = Breeze-ASR-26 CT2
（faster-whisper）；moss = MOSS-Transcribe-Diarize（sidecar，自帶語者分離）；
modal = 同一條 MOSS 管線整檔交給 Modal 雲端 GPU（src/modal_remote.py）。
更多舊引擎保留於 git tag multi-engine-final。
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

    if engine == "breeze":
        from .breeze_model import load_breeze_model
        return load_breeze_model(config)

    if engine == "moss":
        from .moss_model import load_moss_model
        return load_moss_model(config)

    if engine == "modal":
        from .modal_remote import RemoteTranscriber
        return RemoteTranscriber(config)

    raise ValueError(
        f"不支援的 ASR 引擎：{engine}，"
        f"請選擇 {' / '.join(repr(e) for e in SUPPORTED_ENGINES)}"
    )
