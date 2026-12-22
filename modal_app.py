"""
Modal app: asr_bot's MOSS pipeline on cloud GPUs (the remote side of ASR_ENGINE=modal).

    modal deploy modal_app.py      # build the image and deploy (tens of minutes the first time)
    modal run modal_weights.py     # one-off: download weights to the models Volume (a separate app, not deployed)

The environments are built under /root/asr_bot/envs/ so the envs/ default paths that
src/config.py derives from its own location hold as they are; the code is added at
run time, so code changes need no image rebuild.
"""

import shlex

import modal

from src.model_envs import DEMUCS_ENV_INSTALLS, MOSS_ENV_INSTALLS, PYTHON_VERSION, TORCH_CU132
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
# The main environment's packages. Those that requirements.txt also lists carry the
# same versions there (tests/test_dependency_pins.py compares the two)
# torch stays on 2.15.0: 2.16.0 removed torch.jit.load, which silero-vad 6.3 loads its
# model with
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
# Conversions run this static FFmpeg build, checked against the SHA-256 below. The
# image has no apt ffmpeg: nothing in the container calls ffprobe, and WAV files are
# read and written with soundfile, which needs no FFmpeg libraries. FFmpeg-Builds
# keeps month-end builds for two years. The local-gpu stage of the Dockerfile installs
# the same build: change the URL and the SHA-256 there too
# (tests/test_dependency_pins.py compares them)
FFMPEG_URL = (
    "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/"
    "ffmpeg-n9.1-7-gb19b76de55-linux64-lgpl-9.1.tar.xz"
)
FFMPEG_SHA256 = "bf268ec74d429d326b1aabcce78012d463f383ada0a2d1c438f9343a753cb1d6"
FFMPEG_DIR = "ffmpeg-n9.1-7-gb19b76de55-linux64-lgpl-9.1"


def _env_commands(env_dir: str, python: str, installs) -> list[str]:
    """Shell commands that create one environment and run its installs."""
    return [
        f"uv venv --python {PYTHON_VERSION} {env_dir}",
        # shlex.join quotes what the shell would otherwise read (the >= of a minimum
        # version, the #sha256= fragment of a wheel URL)
        *(f"uv pip install --python {python} {shlex.join(step.args())}" for step in installs),
    ]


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
    # The MOSS and Demucs environments, from the definition the local setup script
    # shares (src/model_envs.py)
    .run_commands(
        *_env_commands(f"{REPO}/envs/venv_moss", MOSS_PY, MOSS_ENV_INSTALLS),
        *_env_commands(f"{REPO}/envs/venv_diar", DIAR_PY, DEMUCS_ENV_INSTALLS),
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
