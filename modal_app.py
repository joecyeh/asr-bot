"""
Modal App：在雲端 GPU 跑 asr_bot 的 MOSS 轉錄管線（ASR_ENGINE=modal 的遠端）。

    modal deploy modal_app.py                    # 建映像並部署（首次約數十分鐘）
    modal run modal_app.py::download_weights     # 一次性：下載權重到 models Volume

環境照 README 的 uv 指令建在 /root/asr_bot/envs/ 下，讓 src/config.py 由檔案位置
推導的 envs/ 預設路徑原樣成立；程式碼以執行期掛載帶入，改程式不必重建映像。
"""

import time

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
TORCH_CU126 = "https://download.pytorch.org/whl/cu126"
# fast 解碼的 kvcache 核心需要 flash-attn；沒裝 sidecar 會靜默退回 hf（慢一倍）
FLASH_ATTN_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/"
    "flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
)

image = (
    modal.Image.debian_slim(python_version="3.10")
    # gcc／libc6-dev：Triton 編譯 torch.compile 的核心啟動程式要 C 編譯器
    .apt_install("ffmpeg", "gcc", "libc6-dev", "libgomp1")
    # 主環境：bot 端同版本的 VAD、切窗與後處理
    .uv_pip_install(
        "torch==2.6.0", "torchaudio==2.6.0",
        index_url="https://download.pytorch.org/whl/cu124",
    )
    .uv_pip_install(
        "silero-vad==6.2.1",
        "numpy==2.2.6",
        "soundfile==0.13.1",
        "opencc-python-reimplemented==0.1.7",
        "python-dotenv==1.2.2",
        "huggingface_hub==0.36.2",
    )
    .pip_install("uv==0.11.3")
    .run_commands(
        # MOSS sidecar 環境（README「MOSS sidecar 環境」，加上預編譯 flash-attn）
        f"uv venv --python 3.12 {REPO}/envs/venv_moss",
        f"uv pip install --python {MOSS_PY} torch==2.8.0 torchaudio==2.8.0 --index-url {TORCH_CU126}",
        # 版本以本機實際能跑的 venv_moss 為準（transformers 5.16.1 需要 safetensors>=0.8）
        f"uv pip install --python {MOSS_PY} transformers==5.16.1 safetensors==0.8.0 "
        "tokenizers==0.23.1 huggingface-hub==1.29.0 numpy==2.5.2 soundfile==0.14.0",
        f"uv pip install --python {MOSS_PY} {FLASH_ATTN_WHEEL}",
        # Demucs 環境：遠端不跑 pyannote，只裝人聲分離需要的部分
        f"uv venv --python 3.11 {REPO}/envs/venv_diar",
        f"uv pip install --python {DIAR_PY} torch==2.8.0 torchaudio==2.8.0 --index-url {TORCH_CU126}",
        # demucs 4.1.0 在 Linux 上會 import numpy 卻沒宣告依賴（本機是 pyannote 順帶裝進來的）
        f"uv pip install --python {DIAR_PY} demucs==4.1.0 numpy==2.4.6",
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

# 容器內跨工作共用的設定與模型（溫容器重用 sidecar，不每件重啟）
_state = None


def _container_state():
    global _state
    if _state is None:
        from src.asr_model import load_model
        from src.config import AppConfig
        from src.remote_pipeline import PipelineState

        # sidecar 層設定固定在這裡（sdpa／fast／600 秒視窗）；
        # 前處理與 VAD 參數每件工作由 bot 送來覆寫
        config = AppConfig(asr_engine="moss", moss_model_dir=MOSS_WEIGHTS)
        _state = PipelineState(config, load_model)
    return _state


@app.function(
    name=FUNCTION_NAME,
    # 依序備援：L40S 排不到就用 A100-40GB、再不行 A10（皆 ≥24 GB、Ampere 以上、
    # flash-attn 可用）。寫 "A100-40GB" 而非 "A100"，避免被升級成 80 GB
    gpu=["L40S", "A100-40GB", "A10"],
    memory=CONTAINER_MEMORY_MB,
    cpu=4,
    # 單次執行上限；真正的總時限（含排隊、崩潰重試）在 bot 端
    timeout=7200,
    # 閒置等待也按 GPU 計費：2 分鐘讓連續傳的檔接得上溫容器，閒置費比 5 分鐘少六成
    scaledown_window=SCALEDOWN_WINDOW_SEC,
    # bot 一次一件；上限 5 只讓終止中或崩潰重試中的舊容器不擋新工作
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
        print(f"[asr-bot] 工作 {job_id} 使用 GPU：{gpu_name}", flush=True)

        def progress_sink(jid: str, text: str) -> None:
            progress_dict[jid] = {"stage": text, "at": time.time()}

        def gpu_snapshot_sink(key: str, payload: dict) -> None:
            # 鍵與內容由取樣器產生，這裡只負責寫入
            progress_dict[key] = payload

        return run_job(
            job_id,
            audio_path,
            settings,
            state=_container_state(),
            uploads_volume=uploads_volume,
            cache_volume=cache_volume,
            progress_sink=progress_sink,
            gpu_name=gpu_name,
            gpu_sampler_factory=lambda jid: GpuSnapshotSampler(jid, gpu_snapshot_sink),
        )
    except RuntimeError:
        raise
    except Exception as exc:
        # run_job 之外的失敗（匯入、取 GPU 名稱）也轉成內建 RuntimeError，
        # 客戶端才會當成遠端失敗，而不是連線抖動一直重試
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc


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
def download_weights() -> None:
    # 本機入口拿不到映像內的 venv_diar，也碰不到 Volume，下載一定要在遠端做
    download_weights_remote.remote()
