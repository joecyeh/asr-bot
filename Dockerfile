# syntax=docker/dockerfile:1
# 【修正】使用 NVIDIA 官方確實存在的 22.04 版本
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

# 1. 設定環境變數
# 加入 UV_SYSTEM_PYTHON=1：命令 uv 拒絕囉嗦，直接全域安裝
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/data/hf \
    TRANSFORMERS_CACHE=/data/hf/transformers \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /workspace

# 2. 安裝 OS 依賴與編譯工具 (Ubuntu 22.04 內建 Python 3.10，跑 PyTorch 剛剛好)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-dev \
    git curl wget ca-certificates \
    ffmpeg libsndfile1 \
    build-essential ninja-build pkg-config \
    && rm -rf /var/lib/apt/lists/*

# 3. 安裝 uv（釘版本 + SHA-256 驗證，避免執行遭竄改的遠端腳本）
ADD https://astral.sh/uv/0.5.11/install.sh /uv-installer.sh
RUN echo "505407eb4b5bec00e0b231c8c86e968ee3f5aa0136d49dd8a541179e7f76ce7d  /uv-installer.sh" | sha256sum -c - \
    && sh /uv-installer.sh && rm /uv-installer.sh
ENV PATH="/root/.local/bin:$PATH"

# 4. 安裝 PyTorch 2.6.0 (配合 CUDA 12.4)
RUN uv pip install --no-cache-dir \
    torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124

# 5. 補上讓 HF_HUB_ENABLE_HF_TRANSFER 真正生效的套件
RUN uv pip install --no-cache-dir hf-transfer

# 6. 處理 requirements.txt
COPY requirements.txt /workspace/requirements.txt
RUN uv pip install --no-cache-dir -r /workspace/requirements.txt

# 7. 安裝 Qwen3-ASR (官方套件) 與 vLLM 選項
ARG INSTALL_VLLM=0
RUN if [ "${INSTALL_VLLM}" = "1" ]; then \
      uv pip install --no-cache-dir -U "qwen-asr[vllm]" ; \
    else \
      uv pip install --no-cache-dir -U qwen-asr ; \
    fi

# 8. 安裝 Flash-Attention
# ARG FLASH_ATTN_VERSION=2.7.4.post1
# ENV MAX_JOBS=1
# RUN uv pip install --no-cache-dir setuptools packaging ninja wheel && \
#     uv pip install --no-build-isolation --no-cache-dir "flash-attn==${FLASH_ATTN_VERSION}"

EXPOSE 8000
CMD ["bash"]