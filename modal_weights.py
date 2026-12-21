"""
One-off: download the MOSS and Demucs weights to Modal's models Volume.

    modal run modal_weights.py

It shares the transcription image (modal_app.image) so the Demucs environment and
TORCH_HOME match; it is its own app, run only with modal run, so deploying
modal_app.py does not add another deployed function.
"""

import modal

from modal_app import DIAR_PY, MOSS_WEIGHTS, image, models_volume
from src.remote_contract import MODELS_MOUNT

# The sidecar loads this repository with trust_remote_code, so it runs the Python
# files downloaded here. A full commit names fixed content; a branch or tag name can
# be moved to something else upstream.
MOSS_REVISION = "10304d926740cf5a5cee05a268086e3265197910"

# Modal brings only the file being run into the container; the imported modal_app
# must be added explicitly to be importable there
app = modal.App("asr-bot-weights", image=image.add_local_python_source("modal_app"))


@app.function(volumes={MODELS_MOUNT: models_volume}, timeout=3600)
def download_weights_remote() -> None:
    """Download the MOSS and Demucs (htdemucs_ft vocals specialist) weights to the models Volume."""
    import subprocess

    from huggingface_hub import snapshot_download

    snapshot_download(
        "OpenMOSS-Team/MOSS-Transcribe-Diarize", revision=MOSS_REVISION, local_dir=MOSS_WEIGHTS
    )
    # Demucs stores its checkpoint under TORCH_HOME (an image environment variable that
    # points at the models Volume)
    subprocess.run(
        [DIAR_PY, "-c", "from demucs.pretrained import get_model; get_model('04573f0d')"],
        check=True,
    )
    models_volume.commit()


@app.local_entrypoint()
def main() -> None:
    # The local machine has neither the image's venv_diar nor the Volume, so the
    # download must run remotely
    download_weights_remote.remote()
