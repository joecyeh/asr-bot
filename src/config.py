"""
Application settings module.

Reads environment variables from the .env file and provides one interface to the
settings.
"""

import math
import os
from dataclasses import dataclass

from dotenv import load_dotenv

from .model_envs import DEMUCS_MODEL


# The ASR_ENGINE values .env accepts. Both run the same MOSS pipeline; the value says
# where: modal sends every file to the GPU container on Modal (src/modal_remote.py),
# local runs it on this machine's NVIDIA GPU. Neither ever stands in for the other.
# The older engines (firered / breeze / moss, and qwen / sensevoice before them) live
# in git tag multi-engine-final.
SUPPORTED_ENGINES = ("modal", "local")
# Engine value used inside the GPU container: MOSS produces both the text and the
# speaker labels (src/moss_model.py)
CONTAINER_ENGINE = "moss"

# Attention implementations for the MOSS sidecar (auto = FA2 when flash-attn is
# installed, otherwise sdpa)
MOSS_ATTN_CHOICES = ("sdpa", "flash_attention_2", "auto")
MOSS_DECODE_CHOICES = ("hf", "fast")

# Base directory of the separate environments (MOSS and Demucs venvs and weights)
# under envs/, gitignored. Derived from this file's location, so the same defaults
# hold inside the GPU container (/root/asr_bot/envs)
_ENVS_BASE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "envs"
)


def local_cache_env() -> dict[str, str]:
    """
    Cache locations of the model subprocesses under ASR_ENGINE=local: the Demucs
    model (TORCH_HOME), the Transformers cache with MOSS's remote code (HF_HOME) and
    the compile caches of fast decoding.

    They default to folders under envs/, next to the environments and weights, so the
    setup script and every later run look in the same place, and a container that
    mounts only the project can write there. A variable already set keeps its value.
    """
    defaults = {
        "TORCH_HOME": f"{_ENVS_BASE}/torch",
        "HF_HOME": f"{_ENVS_BASE}/huggingface",
        "TRITON_CACHE_DIR": f"{_ENVS_BASE}/triton",
        "TORCHINDUCTOR_CACHE_DIR": f"{_ENVS_BASE}/inductor",
    }
    return {name: os.environ.get(name, default) for name, default in defaults.items()}


@dataclass
class AppConfig:
    """Application settings."""

    # Telegram
    telegram_bot_token: str = ""
    # Whitelist of Telegram user ids allowed to use the bot (empty = no restriction)
    telegram_allowed_user_ids: frozenset = frozenset()
    # Self-hosted Bot API server address (e.g. http://localhost:8081; empty = the
    # official cloud API). Self-hosting lifts the cloud API's 20MB download limit; this
    # project sets its own 2000MB input safety cap, see docker-compose.yml
    telegram_api_base_url: str = ""
    # Shared file directory of the self-hosted server (the host path, mapped to
    # /var/lib/telegram-bot-api in the container)
    telegram_local_dir: str = ""

    # ASR engine: "modal" or "local" for the bot and CLI (lower case; load_config
    # normalizes it); the container sets CONTAINER_ENGINE
    asr_engine: str = "modal"
    enable_timestamps: bool = True

    # Maximum audio length (seconds). The whole file is decoded into memory and a very
    # long file could run out of it, so the bot rejects it before the transcription
    # queue; CLI mode has no such limit (a deliberate run)
    max_audio_duration_sec: float = 14400.0

    # MOSS-Transcribe-Diarize sidecar (its own environment: torch 2.8 +
    # transformers 5); it labels speakers and times by itself
    moss_python: str = f"{_ENVS_BASE}/venv_moss/bin/python"
    moss_model_dir: str = f"{_ENVS_BASE}/pretrained_models/MOSS-Transcribe-Diarize"
    moss_port: int = 8083
    # Longest audio sent to the model at once (seconds). Each second of audio is about
    # 12.5 tokens, so the KV cache grows linearly and decoding slows as the context grows
    # (measured on an RTX 4060: 50 token/s for a 5-minute window, 27 token/s for 20
    # minutes); smaller windows are faster overall, and 10 minutes balances speed against
    # stable speaker matching across windows. Long files are windowed at VAD silences,
    # with adjacent windows overlapping by 30 seconds to align speakers
    moss_window_sec: float = 600.0
    # Attention implementation: sdpa / flash_attention_2 / auto (FA2 when flash-attn is
    # installed). On an RTX 4060, FA2 decoded 20-30% slower than sdpa (36 vs 50 token/s
    # for 5-minute windows, 22 vs 27 for 20 minutes) with the same peak VRAM, hence the
    # sdpa default. Those numbers are for the hf decode path; with moss_decode=fast the
    # language model uses our own flash kvcache and this setting only affects the
    # Whisper encoder
    moss_attn: str = "sdpa"
    # MOSS decode path (environment variable MOSS_DECODE), one of:
    #   fast (default): the sidecar's own decode loop (flash-attn kvcache kernel + CUDA
    #       graph). Generation on 600-second windows is about 2x faster; a 10-minute file
    #       went from 264 to 128 seconds end to end locally. Needs CUDA and flash-attn;
    #       without either the sidecar falls back to hf. The text is about 99% similar
    #       to hf's, the differences being near-tie word choices (和／跟, a particle or
    #       not), and the same input may differ very slightly across processes.
    #   hf: transformers generate(). Bit-exact, fully reproducible output, about half as
    #       fast. Switch back to hf to compare results, when fast output looks wrong, or
    #       to save VRAM.
    moss_decode: str = "fast"
    # At startup the sidecar caps the torch allocator at the card's free VRAM minus this
    # margin (MiB). Under WSL2 running out of VRAM raises no OOM but spills into system
    # memory and stalls; only with a cap does it go OOM → retry at half the window.
    # 0 = no cap
    moss_vram_margin_mib: int = 512

    # Vocal enhancement pre-processing (Demucs, run as a subprocess in venv_diar):
    # extract the vocal stem from a noisy background before VAD/ASR, which helps quiet
    # voices with noise
    enable_vocal_separation: bool = False
    # Demucs model (default: the vocals specialist of htdemucs_ft, the one the weight
    # downloads fetch)
    demucs_model: str = DEMUCS_MODEL
    # Mix ratio of the ASR input: ratio*vocals + (1-ratio)*original (observation adding)
    vocal_mix_ratio: float = 0.8

    # VAD (voice activity detection)
    # Speech threshold (0~1): for quiet voices lower it (e.g. 0.3) so soft passages are
    # not taken as silence
    vad_threshold: float = 0.5
    # Short replies in conversation ("嗯", "對啊") are often under 500ms, hence the 250
    # default
    vad_min_speech_duration_ms: int = 250
    vad_min_silence_duration_ms: int = 250
    vad_merge_gap_sec: float = 0.35
    vad_max_segment_duration_sec: float = 20.0

    # Demucs environment (vocal separation runs there as a subprocess)
    diar_python: str = f"{_ENVS_BASE}/venv_diar/bin/python"

    # Logging
    log_level: str = "INFO"


def _env_float(name: str, default: str) -> float:
    raw = os.getenv(name, default)
    try:
        return float(raw)
    except ValueError as e:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from e


def _env_int(name: str, default: str) -> int:
    raw = os.getenv(name, default)
    try:
        return int(raw)
    except ValueError as e:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from e


def _parse_allowed_user_ids(raw: str) -> frozenset:
    ids = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            ids.add(int(part))
        except ValueError as e:
            raise ValueError(
                f"TELEGRAM_ALLOWED_USER_IDS must be comma-separated numeric user ids, got {raw!r}"
            ) from e
    return frozenset(ids)


def _validate_config(config: "AppConfig") -> None:
    """Validate the settings at startup, so a wrong setting fails at once instead of silently giving odd results."""
    if config.asr_engine.lower() not in SUPPORTED_ENGINES:
        raise ValueError(
            "ASR_ENGINE must be modal (transcribe in the GPU container on Modal) or local "
            "(transcribe on this machine's NVIDIA GPU); the older engines are in git tag "
            f"multi-engine-final. Got {config.asr_engine!r}"
        )
    if not 0.0 <= config.vocal_mix_ratio <= 1.0:
        raise ValueError(
            f"VOCAL_MIX_RATIO must be between 0 and 1, got {config.vocal_mix_ratio}"
        )
    if not 0.0 <= config.vad_threshold <= 1.0:
        raise ValueError(
            f"VAD_THRESHOLD must be between 0 and 1, got {config.vad_threshold}"
            " (out of range it detects no speech at all, or takes noise for speech)"
        )
    for name, value in [
        ("VAD_MIN_SPEECH_DURATION_MS", config.vad_min_speech_duration_ms),
        ("VAD_MIN_SILENCE_DURATION_MS", config.vad_min_silence_duration_ms),
        ("VAD_MERGE_GAP_SEC", config.vad_merge_gap_sec),
        ("VAD_MAX_SEGMENT_DURATION_SEC", config.vad_max_segment_duration_sec),
    ]:
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Environment variable {name} must be a finite non-negative number, got {value}")
    if (
        not math.isfinite(config.max_audio_duration_sec)
        or config.max_audio_duration_sec <= 0
    ):
        raise ValueError(
            f"Environment variable MAX_AUDIO_DURATION_SEC must be positive, "
            f"got {config.max_audio_duration_sec}"
        )
    # Windows are at least 60 seconds: in shorter ones the overlap used to align speakers
    # would take up most of the content
    if not math.isfinite(config.moss_window_sec) or config.moss_window_sec < 60:
        raise ValueError(
            f"Environment variable MOSS_WINDOW_SEC must be a finite number ≥60, "
            f"got {config.moss_window_sec}"
        )
    if config.moss_attn not in MOSS_ATTN_CHOICES:
        raise ValueError(
            f"MOSS_ATTN must be one of {' / '.join(MOSS_ATTN_CHOICES)}, "
            f"got {config.moss_attn!r}"
        )
    if config.moss_vram_margin_mib < 0:
        raise ValueError(f"MOSS_VRAM_MARGIN_MIB must not be negative, got {config.moss_vram_margin_mib}")
    if config.moss_decode not in MOSS_DECODE_CHOICES:
        raise ValueError(
            f"MOSS_DECODE must be one of {' / '.join(MOSS_DECODE_CHOICES)}, "
            f"got {config.moss_decode!r}"
        )


def load_config() -> AppConfig:
    """
    Load the settings from the .env file.

    Returns:
        AppConfig: The application settings.
    """
    load_dotenv()

    config = AppConfig(
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
        telegram_allowed_user_ids=_parse_allowed_user_ids(
            os.getenv("TELEGRAM_ALLOWED_USER_IDS", "")
        ),
        telegram_api_base_url=os.getenv("TELEGRAM_API_BASE_URL", "").strip().rstrip("/"),
        telegram_local_dir=os.getenv("TELEGRAM_LOCAL_DIR", "").strip().rstrip("/"),
        asr_engine=os.getenv("ASR_ENGINE", "modal").lower(),
        enable_timestamps=os.getenv("ENABLE_TIMESTAMPS", "true").lower() == "true",
        max_audio_duration_sec=_env_float("MAX_AUDIO_DURATION_SEC", "14400"),
        moss_python=os.getenv("MOSS_PYTHON", f"{_ENVS_BASE}/venv_moss/bin/python"),
        moss_model_dir=os.getenv(
            "MOSS_MODEL_DIR",
            f"{_ENVS_BASE}/pretrained_models/MOSS-Transcribe-Diarize",
        ),
        moss_port=_env_int("MOSS_PORT", "8083"),
        moss_window_sec=_env_float("MOSS_WINDOW_SEC", "600"),
        moss_attn=os.getenv("MOSS_ATTN", "sdpa").strip().lower(),
        moss_decode=os.getenv("MOSS_DECODE", "fast").strip().lower(),
        moss_vram_margin_mib=int(os.getenv("MOSS_VRAM_MARGIN_MIB", "512")),
        enable_vocal_separation=os.getenv("ENABLE_VOCAL_SEPARATION", "false").lower() == "true",
        demucs_model=os.getenv("DEMUCS_MODEL", DEMUCS_MODEL),
        vocal_mix_ratio=_env_float("VOCAL_MIX_RATIO", "0.8"),
        vad_threshold=_env_float("VAD_THRESHOLD", "0.5"),
        vad_min_speech_duration_ms=_env_int("VAD_MIN_SPEECH_DURATION_MS", "250"),
        vad_min_silence_duration_ms=_env_int("VAD_MIN_SILENCE_DURATION_MS", "250"),
        vad_merge_gap_sec=_env_float("VAD_MERGE_GAP_SEC", "0.35"),
        vad_max_segment_duration_sec=_env_float("VAD_MAX_SEGMENT_DURATION_SEC", "20.0"),
        diar_python=os.getenv(
            "DIAR_PYTHON", f"{_ENVS_BASE}/venv_diar/bin/python"
        ),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )

    _validate_config(config)
    return config
