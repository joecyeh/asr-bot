"""Build the MOSS and Demucs environments and download their weights for ASR_ENGINE=local.

Run it from the main environment, after `uv` is installed and .venv is built:

  .venv/bin/python scripts/setup_local_gpu.py

The environments go where MOSS_PYTHON and DIAR_PYTHON point (envs/venv_moss and
envs/venv_diar by default), the MOSS weights to MOSS_MODEL_DIR. What gets installed
and downloaded comes from src/model_envs.py, the definition the Modal image shares.
Safe to run again, for example after a download broke off: an environment that
exists is kept and only installed into.
"""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import AppConfig, load_config, local_cache_env  # noqa: E402
from src.model_envs import (  # noqa: E402
    DEMUCS_ENV_INSTALLS,
    MOSS_ENV_INSTALLS,
    MOSS_REPO,
    MOSS_REVISION,
    PYTHON_VERSION,
)

# Values go in as arguments, never into the code string
_DOWNLOAD_MOSS = (
    "import sys; from huggingface_hub import snapshot_download; "
    "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])"
)
_DOWNLOAD_DEMUCS = "import sys; from demucs.pretrained import get_model; get_model(sys.argv[1])"
_CHECK_CUDA = "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print("+ " + " ".join(cmd), flush=True)
    # The cache locations the local engine uses, so what is downloaded here is found
    # at run time (a new terminal does not keep variables set by this script)
    return subprocess.run(cmd, check=check, env={**os.environ, **local_cache_env()})


def _env_dir(python: str) -> str:
    """The environment an interpreter path belongs to (<env>/bin/python)."""
    return os.path.dirname(os.path.dirname(python))


def install_environments(config: AppConfig) -> None:
    for python, installs in (
        (config.moss_python, MOSS_ENV_INSTALLS),
        (config.diar_python, DEMUCS_ENV_INSTALLS),
    ):
        if not os.path.exists(python):
            # --managed-python: docker-compose mounts only uv's own Python directory,
            # so an environment linked to a system Python would not start in the container
            _run(["uv", "venv", "--managed-python", "--python", PYTHON_VERSION, _env_dir(python)])
        for step in installs:
            _run(["uv", "pip", "install", "--python", python, *step.args()])


def download_weights(config: AppConfig) -> None:
    # Both run in the model environments, which already hold huggingface_hub and demucs
    _run([config.moss_python, "-c", _DOWNLOAD_MOSS, MOSS_REPO, MOSS_REVISION, config.moss_model_dir])
    _run([config.diar_python, "-c", _DOWNLOAD_DEMUCS, config.demucs_model])


def environments_without_cuda(config: AppConfig) -> list[str]:
    """Environments whose torch cannot use CUDA (a CPU build, or no usable GPU driver)."""
    return [
        _env_dir(python)
        for python in (config.moss_python, config.diar_python)
        if _run([python, "-c", _CHECK_CUDA], check=False).returncode != 0
    ]


def setup(config: AppConfig) -> int:
    install_environments(config)
    download_weights(config)
    failed = environments_without_cuda(config)
    for env_dir in failed:
        print(
            f"torch in {env_dir} cannot use CUDA (torch.cuda.is_available() is False). "
            "ASR_ENGINE=local needs an NVIDIA GPU with a working driver; check nvidia-smi.",
            file=sys.stderr,
        )
    if failed:
        return 1
    print("Local GPU environments and weights are ready.")
    return 0


def main() -> int:
    try:
        return setup(load_config())
    except FileNotFoundError as e:
        print(f"Command not found: {e.filename}. Install uv first (https://docs.astral.sh/uv/).", file=sys.stderr)
    except subprocess.CalledProcessError as e:
        print(f"Step failed with exit code {e.returncode}; fix the error above and run this script again.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
