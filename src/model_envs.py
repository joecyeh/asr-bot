"""
What the MOSS and Demucs environments install and which weights they load.

The one definition behind both ways to build them: the GPU image (modal_app.py,
modal_weights.py) and the local setup script (scripts/setup_local_gpu.py). It
imports nothing outside the standard library, so a machine without the modal
package can use it.
"""

from dataclasses import dataclass

# One Python version for the main, MOSS and Demucs environments, written out in full
# so a rebuild does not pick up a newer patch release
PYTHON_VERSION = "3.13.18"

# The Demucs environment takes the current torch build; the MOSS environment stays on
# torch 2.8.0, the newest release that has a prebuilt flash-attn wheel
TORCH_CU132 = "https://download.pytorch.org/whl/cu132"
TORCH_CU126 = "https://download.pytorch.org/whl/cu126"

# The kvcache kernel of fast decoding needs flash-attn; without it the sidecar silently
# falls back to hf (twice as slow). uv checks the downloaded wheel against the
# #sha256= fragment and fails the install when they differ
FLASH_ATTN_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/"
    "flash_attn-2.8.3.post2%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
    "#sha256=9d5bcc61b3251b0a9a9ccea6dc75fd002e0fcaaf2edc48df7d981bb114f5b4c7"
)


@dataclass(frozen=True)
class PipInstall:
    """One `uv pip install` into an environment."""

    packages: tuple[str, ...]
    index_url: str | None = None

    def args(self) -> list[str]:
        """The arguments after `uv pip install --python <interpreter>`."""
        if self.index_url is None:
            return list(self.packages)
        return [*self.packages, "--index-url", self.index_url]


# MOSS sidecar environment, with a prebuilt flash-attn
MOSS_ENV_INSTALLS = (
    PipInstall(("torch==2.8.0", "torchaudio==2.8.0"), index_url=TORCH_CU126),
    # transformers 5.27.1 needs safetensors>=0.8, tokenizers<0.24 and
    # huggingface-hub>=2.4
    PipInstall((
        "transformers==5.27.1", "safetensors==0.8.0", "tokenizers==0.23.3",
        "huggingface-hub==2.8.0", "numpy==2.5.5", "soundfile==0.14.0",
        "certifi>=2026.10.19",
    )),
    PipInstall((FLASH_ATTN_WHEEL,)),
)

# Demucs environment: only what vocal separation needs
DEMUCS_ENV_INSTALLS = (
    PipInstall(("torch==2.16.0", "torchaudio==2.11.1"), index_url=TORCH_CU132),
    # demucs 4.1.0 imports numpy on Linux without declaring it as a dependency;
    # soundfile reads and writes the WAV files of sidecar/vocal_separate.py
    PipInstall(("demucs==4.1.0", "numpy==2.5.5", "soundfile==0.14.0", "certifi>=2026.10.19")),
)

MOSS_REPO = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
# The sidecar loads this repository with trust_remote_code, so it runs the Python
# files downloaded from it. A full commit names fixed content; a branch or tag name can
# be moved to something else upstream.
MOSS_REVISION = "10304d926740cf5a5cee05a268086e3265197910"

# Demucs model: the vocals specialist of htdemucs_ft (one model, avoiding 4x the cost
# of the full bag). Also the default of DEMUCS_MODEL, so the model downloaded is the
# one that runs
DEMUCS_MODEL = "04573f0d"
