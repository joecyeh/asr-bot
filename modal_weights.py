"""
一次性：下載 MOSS 與 Demucs 權重到 Modal 的 models Volume。

    modal run modal_weights.py

跟轉錄共用同一個映像（modal_app.image），Demucs 環境與 TORCH_HOME 才會一致；
獨立成自己的 app、只用 modal run 執行，部署 modal_app.py 時就不會多一個常駐函式。
"""

import modal

from modal_app import DIAR_PY, MOSS_WEIGHTS, image, models_volume
from src.remote_contract import MODELS_MOUNT

# Modal 只把執行的這個檔案帶進容器；匯入的 modal_app 要明講帶上，容器裡才匯入得到
app = modal.App("asr-bot-weights", image=image.add_local_python_source("modal_app"))


@app.function(volumes={MODELS_MOUNT: models_volume}, timeout=3600)
def download_weights_remote() -> None:
    """下載 MOSS 與 Demucs（htdemucs_ft vocals specialist）權重到 models Volume。"""
    import subprocess

    from huggingface_hub import snapshot_download

    snapshot_download("OpenMOSS-Team/MOSS-Transcribe-Diarize", local_dir=MOSS_WEIGHTS)
    # Demucs 依 TORCH_HOME（映像環境變數，指向 models Volume）存放 checkpoint
    subprocess.run(
        [DIAR_PY, "-c", "from demucs.pretrained import get_model; get_model('04573f0d')"],
        check=True,
    )
    models_volume.commit()


@app.local_entrypoint()
def main() -> None:
    # 本機拿不到映像內的 venv_diar，也碰不到 Volume，下載一定要在遠端做
    download_weights_remote.remote()
