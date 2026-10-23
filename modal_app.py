"""
Modal app: asr_bot's MOSS pipeline on cloud GPUs (the remote side of ASR_ENGINE=modal).

    modal deploy modal_app.py      # 建映像並部署（首次約數十分鐘）
    modal run modal_weights.py     # 一次性：下載權重到 models Volume（另一個 app，不部署）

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
    # Pin the uv that Modal copies into the image to run these installs (/.uv/uv,
    # latest when unset); the uv installed below is a separate binary
    .uv_pip_install(
        "torch==2.6.0", "torchaudio==2.6.0",
        index_url="https://download.pytorch.org/whl/cu124",
        uv_version="0.13.5",
    )
    .uv_pip_install(
        "silero-vad==6.2.1",
        "numpy==2.2.6",
        "soundfile==0.13.1",
        "opencc-python-reimplemented==0.1.7",
        "python-dotenv==1.2.2",
        "huggingface_hub==0.36.2",
        "certifi>=2026.10.19",
        uv_version="0.13.5",
    )
    # pip_install runs pip; the pip and uv versions follow the 2026-10-20
    # eMudhra/emSign CA advisory
    .run_commands("pip install --upgrade 'pip>=26.2.2'")
    .pip_install("uv==0.13.5")
    .run_commands(
        # MOSS sidecar environment, with a prebuilt flash-attn
        f"uv venv --python 3.12 {REPO}/envs/venv_moss",
        f"uv pip install --python {MOSS_PY} torch==2.8.0 torchaudio==2.8.0 --index-url {TORCH_CU126}",
        # 版本以本機實際能跑的 venv_moss 為準（transformers 5.16.1 需要 safetensors>=0.8）
        f"uv pip install --python {MOSS_PY} transformers==5.16.1 safetensors==0.8.0 "
        "tokenizers==0.23.1 huggingface-hub==1.29.0 numpy==2.5.2 soundfile==0.14.0 "
        "'certifi>=2026.10.19'",
        f"uv pip install --python {MOSS_PY} {FLASH_ATTN_WHEEL}",
        # Demucs environment: only what vocal separation needs
        f"uv venv --python 3.11 {REPO}/envs/venv_diar",
        f"uv pip install --python {DIAR_PY} torch==2.8.0 torchaudio==2.8.0 --index-url {TORCH_CU126}",
        # demucs 4.1.0 imports numpy on Linux without declaring it as a dependency
        f"uv pip install --python {DIAR_PY} demucs==4.1.0 numpy==2.4.6 'certifi>=2026.10.19'",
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
        from src.config import CONTAINER_ENGINE, AppConfig
        from src.remote_pipeline import PipelineState

        # sidecar 層設定固定在這裡（sdpa／fast／600 秒視窗）；
        # 前處理與 VAD 參數每件工作由 bot 送來覆寫
        config = AppConfig(asr_engine=CONTAINER_ENGINE, moss_model_dir=MOSS_WEIGHTS)
        _state = PipelineState(config, load_model)
    return _state


def store_progress(key: str, value: dict) -> None:
    """Sink for progress entries and GPU snapshots; run_job and the sampler build them, this only stores."""
    progress_dict[key] = value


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
        # run_job 之外的失敗（匯入、取 GPU 名稱）也轉成內建 RuntimeError，
        # 客戶端才會當成遠端失敗，而不是連線抖動一直重試
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc
