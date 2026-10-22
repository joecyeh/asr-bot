# asr-bot 薄運行時映像
#
# 策略:映像只裝系統依賴(ffmpeg 等,約數百 MB)。
# Python venv(.venv / envs/venv_firered / envs/venv_diar)與模型權重
# 共約 20GB,不打包進映像,由 docker-compose.yml 以「與主機相同的
# 絕對路徑」掛載進容器——venv 的 symlink 與 config.py 的絕對路徑
# 因此原樣可用,程式碼或環境更新都不需重建映像。
#
# GPU:由 compose 的 device reservation 帶入(NVIDIA container runtime
# 會把驅動連同 nvidia-smi 注入容器,/status 指令直接可用)。
FROM ubuntu:24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgomp1 \
        # MOSS fast 路徑的 torch.compile 需要 Triton 用 gcc 編譯核心啟動程式
        gcc \
        libc6-dev \
        ca-certificates \
        tzdata \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1

# 工作目錄由 docker-compose.yml 的 working_dir 覆蓋為專案的絕對路徑
# (與主機相同),CMD 的相對路徑因此解析到掛載進來的 .venv
WORKDIR /app
CMD ["./.venv/bin/python", "main.py", "--bot"]
