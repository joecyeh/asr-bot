"""
ASR model loading.

MOSS-Transcribe-Diarize gives text and speakers in one pass (src/moss_model.py). It
runs in this process tree for moss (CONTAINER_ENGINE, inside the GPU container) and
for local (the bot/CLI on a machine with its own NVIDIA GPU); modal = the bot/CLI
side, which sends the whole file to the GPU container (src/modal_remote.py). The
engine is built once from the settings and a failure is raised as it is: local never
falls back to Modal, and modal never starts a local model. Older engines live in git
tag multi-engine-final.
"""

import os

from .asr_base import ASRModelBase
from .config import AppConfig, CONTAINER_ENGINE, SUPPORTED_ENGINES, local_cache_env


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

    if engine in (CONTAINER_ENGINE, "local"):
        if engine == "local":
            # The MOSS and Demucs subprocesses inherit these; the GPU image sets its own
            os.environ.update(local_cache_env())
        from .moss_model import load_moss_model
        return load_moss_model(config)

    if engine == "modal":
        from .modal_remote import RemoteTranscriber
        return RemoteTranscriber(config)

    raise ValueError(
        f"Unsupported ASR engine: {engine}; "
        f"choose {' / '.join(repr(e) for e in (CONTAINER_ENGINE, *SUPPORTED_ENGINES))}"
    )
