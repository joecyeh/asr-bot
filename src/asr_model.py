"""
ASR model loading.

firered+moss (CONTAINER_ENGINE) = FireRed text and MOSS speakers in parallel, used
inside the GPU container (src/parallel_engine.py); modal = the bot/CLI side, which
sends the whole file to that container (src/modal_remote.py). Older engines live in
git tag multi-engine-final.
"""

from .asr_base import ASRModelBase
from .config import AppConfig, CONTAINER_ENGINE, SUPPORTED_ENGINES


def load_model(config: AppConfig) -> ASRModelBase:
    """
    根據設定載入 ASR 模型。

    Does not validate .env values: the container builds its config with
    CONTAINER_ENGINE, which .env never accepts.

    Args:
        config: 應用程式設定。

    Returns:
        ASRModelBase: 已初始化的 ASR 模型。
    """
    engine = config.asr_engine.lower()

    if engine == CONTAINER_ENGINE:
        from .parallel_engine import ParallelEngine
        return ParallelEngine(config)

    if engine == "modal":
        from .modal_remote import RemoteTranscriber
        return RemoteTranscriber(config)

    raise ValueError(
        f"不支援的 ASR 引擎：{engine}，"
        f"請選擇 {' / '.join(repr(e) for e in (CONTAINER_ENGINE, *SUPPORTED_ENGINES))}"
    )
