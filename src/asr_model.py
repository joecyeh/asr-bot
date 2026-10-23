"""
ASR model loading.

moss (CONTAINER_ENGINE) = MOSS-Transcribe-Diarize, text and speakers in one pass, used
inside the GPU container (src/moss_model.py); modal = the bot/CLI side, which sends
the whole file to that container (src/modal_remote.py). Older engines live in git tag
multi-engine-final.
"""

from .asr_base import ASRModelBase
from .config import AppConfig, CONTAINER_ENGINE, SUPPORTED_ENGINES


def load_model(config: AppConfig) -> ASRModelBase:
    """
    Load the ASR model the settings name.

    Does not validate .env values: the container builds its config with
    CONTAINER_ENGINE, which .env never accepts.

    Args:
        config: Application settings.

    Returns:
        ASRModelBase: The initialized ASR model.
    """
    engine = config.asr_engine.lower()

    if engine == CONTAINER_ENGINE:
        from .moss_model import load_moss_model
        return load_moss_model(config)

    if engine == "modal":
        from .modal_remote import RemoteTranscriber
        return RemoteTranscriber(config)

    raise ValueError(
        f"Unsupported ASR engine: {engine}; "
        f"choose {' / '.join(repr(e) for e in (CONTAINER_ENGINE, *SUPPORTED_ENGINES))}"
    )
