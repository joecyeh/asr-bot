"""
Modal app: asr_bot's MOSS pipeline on cloud GPUs (the remote side of ASR_ENGINE=modal).

    modal deploy modal_app.py      # build the image and deploy (tens of minutes the first time)
    modal run modal_weights.py     # one-off: download weights to the models Volume (a separate app, not deployed)

The environments are built under /root/asr_bot/envs/ so the envs/ default paths that
src/config.py derives from its own location hold as they are; the code is added at
run time, so code changes need no image rebuild.
"""

import modal

from src.remote_contract import (
    APP_NAME,
    CACHE_MOUNT,
    CACHE_VOLUME_NAME,
    CONTAINER_MEMORY_MB,
    FUNCTION_NAME,
    MODELS_MOUNT,
    MODELS_VOLUME_NAME,
    PROGRESS_DICT_NAME,
    SCALEDOWN_WINDOW_SEC,
    UPLOADS_MOUNT,
    UPLOADS_VOLUME_NAME,
)

REPO = "/root/asr_bot"
MOSS_PY = f"{REPO}/envs/venv_moss/bin/python"
DIAR_PY = f"{REPO}/envs/venv_diar/bin/python"
MOSS_WEIGHTS = f"{MODELS_MOUNT}/MOSS-Transcribe-Diarize"
# The Demucs environment takes the current torch build. The main one stays on 2.15.0:
# torch 2.16.0 removed torch.jit.load, which silero-vad 6.3 loads its model with. The
# MOSS one stays on 2.8.0, the newest release that has a prebuilt flash-attn wheel
TORCH_CU132 = "https://download.pytorch.org/whl/cu132"
TORCH_CU126 = "https://download.pytorch.org/whl/cu126"
# One Python version for the image's three environments, written out in full so a
# rebuild does not pick up a newer patch release
PYTHON_VERSION = "3.13.18"
# The main environment's packages. Those that requirements.txt also lists carry the
# same versions there (tests/test_dependency_pins.py compares the two)
MAIN_ENV_TORCH = ["torch==2.15.0", "torchaudio==2.11.1"]
MAIN_ENV_PACKAGES = [
    "silero-vad==6.3",
    "numpy==2.5.5",
    "soundfile==0.14.0",
    "opencc-python-reimplemented==0.1.7",
    "python-dotenv==1.2.4",
    "huggingface_hub==2.8.0",
    "certifi>=2026.10.19",
]
# The kvcache kernel of fast decoding needs flash-attn; without it the sidecar silently
# falls back to hf (twice as slow). uv checks the downloaded wheel against the
# #sha256= fragment and fails the build when they differ
FLASH_ATTN_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/"
    "flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
    "#sha256=4e98777b43758707554bae4b29c611545a0456b64fe8b9dfe5ccc619e687a203"
)
# Conversions run this static FFmpeg build, checked against the SHA-256 below. The
# image has no apt ffmpeg: nothing in the container calls ffprobe, and WAV files are
# read and written with soundfile, which needs no FFmpeg libraries. FFmpeg-Builds
# keeps month-end builds for two years
FFMPEG_URL = (
    "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/"
    "ffmpeg-n9.1-7-gb19b76de55-linux64-lgpl-9.1.tar.xz"
)
FFMPEG_SHA256 = "bf268ec74d429d326b1aabcce78012d463f383ada0a2d1c438f9343a753cb1d6"
FFMPEG_DIR = "ffmpeg-n9.1-7-gb19b76de55-linux64-lgpl-9.1"

image = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    # gcc / libc6-dev: Triton needs a C compiler to build the kernel launchers for
    # torch.compile
    .apt_install("gcc", "libc6-dev", "libgomp1")
    # Main environment: VAD, windowing and post-processing
    # Pin the uv that Modal copies into the image to run these installs (/.uv/uv,
    # latest when unset); the uv installed below is a separate binary
    .uv_pip_install(
        *MAIN_ENV_TORCH,
        index_url=TORCH_CU132,
        uv_version="0.14.0",
    )
    .uv_pip_install(*MAIN_ENV_PACKAGES, uv_version="0.14.0")
    # pip_install runs pip, so its version is pinned as well; pip and uv are both
    # newer than the versions picked for the 2026-10-20 eMudhra/emSign CA advisory
    .run_commands("pip install 'pip==26.3.1'")
    .pip_install("uv==0.14.0")
    .run_commands(
        # MOSS sidecar environment, with a prebuilt flash-attn
        f"uv venv --python {PYTHON_VERSION} {REPO}/envs/venv_moss",
        f"uv pip install --python {MOSS_PY} torch==2.8.0 torchaudio==2.8.0 --index-url {TORCH_CU126}",
        # A set of versions known to run together (transformers 5.16.1 needs
        # safetensors>=0.8)
        f"uv pip install --python {MOSS_PY} transformers==5.16.1 safetensors==0.8.0 "
        "tokenizers==0.23.1 huggingface-hub==1.29.0 numpy==2.5.2 soundfile==0.14.0 "
        "'certifi>=2026.10.19'",
        # Quoted: the URL carries a #sha256= fragment
        f"uv pip install --python {MOSS_PY} '{FLASH_ATTN_WHEEL}'",
        # Demucs environment: only what vocal separation needs
        f"uv venv --python {PYTHON_VERSION} {REPO}/envs/venv_diar",
        f"uv pip install --python {DIAR_PY} torch==2.16.0 torchaudio==2.11.1 --index-url {TORCH_CU132}",
        # demucs 4.1.0 imports numpy on Linux without declaring it as a dependency;
        # soundfile reads and writes the WAV files of sidecar/vocal_separate.py
        f"uv pip install --python {DIAR_PY} demucs==4.1.0 numpy==2.5.5 soundfile==0.14.0 "
        "'certifi>=2026.10.19'",
    )
    # Last in the chain so a new ffmpeg version rebuilds only these two layers
    .apt_install("curl", "xz-utils")
    .run_commands(
        f"curl -fsSL -o /tmp/ffmpeg.tar.xz {FFMPEG_URL}"
        f" && echo '{FFMPEG_SHA256}  /tmp/ffmpeg.tar.xz' | sha256sum -c -"
        " && tar -xJf /tmp/ffmpeg.tar.xz -C /tmp"
        f" && install -m 755 /tmp/{FFMPEG_DIR}/bin/ffmpeg /usr/local/bin/"
        f" && rm -rf /tmp/ffmpeg.tar.xz /tmp/{FFMPEG_DIR}"
    )
    .env({
        "PYTHONPATH": REPO,
        "TORCH_HOME": f"{MODELS_MOUNT}/torch",
        "TRITON_CACHE_DIR": f"{CACHE_MOUNT}/triton",
        "TORCHINDUCTOR_CACHE_DIR": f"{CACHE_MOUNT}/inductor",
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
    })
    .add_local_dir("src", f"{REPO}/src")
    .add_local_dir("sidecar", f"{REPO}/sidecar")
)

uploads_volume = modal.Volume.from_name(UPLOADS_VOLUME_NAME, create_if_missing=True)
models_volume = modal.Volume.from_name(MODELS_VOLUME_NAME, create_if_missing=True)
cache_volume = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)
progress_dict = modal.Dict.from_name(PROGRESS_DICT_NAME, create_if_missing=True)

app = modal.App(APP_NAME, image=image)

# Settings and models shared across jobs in a container (a warm container reuses the
# sidecar instead of restarting it for each job)
_state = None


def _container_state():
    global _state
    if _state is None:
        from src.asr_model import load_model
        from src.config import CONTAINER_ENGINE, AppConfig
        from src.remote_pipeline import PipelineState

        # Sidecar-level settings are fixed here (sdpa / fast / 600-second windows);
        # the bot sends the pre-processing and VAD settings with each job to override
        config = AppConfig(asr_engine=CONTAINER_ENGINE, moss_model_dir=MOSS_WEIGHTS)
        _state = PipelineState(config, load_model)
    return _state


def store_progress(key: str, value: dict) -> None:
    """Sink for progress entries and GPU snapshots; run_job and the sampler build them, this only stores."""
    progress_dict[key] = value


@app.function(
    name=FUNCTION_NAME,
    # Fallbacks in order: A100-40GB when no L40S is available, then A10 (all ≥24 GB,
    # Ampere or newer, flash-attn works). "A100-40GB", not "A100", so it is not
    # upgraded to the 80 GB card
    gpu=["L40S", "A100-40GB", "A10"],
    memory=CONTAINER_MEMORY_MB,
    cpu=4,
    # Limit for one run; the real overall deadline (queueing and crash retries
    # included) is on the bot side
    timeout=7200,
    # Idle time is billed as GPU time too: 2 minutes lets files sent one after another
    # catch the warm container, at 60% less idle cost than 5 minutes
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    # The bot sends one job at a time; the cap of 5 only keeps old containers that are
    # stopping or retrying after a crash from blocking a new job
    max_containers=5,
    volumes={
        UPLOADS_MOUNT: uploads_volume,
        MODELS_MOUNT: models_volume,
        CACHE_MOUNT: cache_volume,
    },
)
def transcribe_job(job_id: str, audio_path: str, settings: dict) -> dict:
    try:
        import torch

        from src.remote_pipeline import GpuSnapshotSampler, run_job

        gpu_name = torch.cuda.get_device_name() if torch.cuda.is_available() else None
        print(f"[asr-bot] job {job_id} uses GPU: {gpu_name}", flush=True)

        return run_job(
            job_id,
            audio_path,
            settings,
            state=_container_state(),
            uploads_volume=uploads_volume,
            cache_volume=cache_volume,
            progress_sink=store_progress,
            gpu_name=gpu_name,
            gpu_sampler_factory=lambda jid: GpuSnapshotSampler(jid, store_progress),
        )
    except RuntimeError:
        raise
    except Exception as exc:
        # Failures outside run_job (imports, reading the GPU name) become a built-in
        # RuntimeError too, so the client treats them as a remote failure instead of
        # retrying them as a connection glitch
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc
