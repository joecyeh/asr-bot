# asr-bot 薄運行時映像
#
# 策略:映像只裝系統依賴(ffmpeg 等,約數百 MB)。
# The Python venv (.venv) is not baked in: docker-compose.yml mounts it at the same
# absolute path as on the host, so its symlinks work as they are and code or
# dependency updates need no rebuild.
#
# The bot host runs no model (MOSS runs on Modal GPUs, see modal_app.py),
# so the image needs no GPU support; ffmpeg stays for ffprobe, which reads the length
# of uploaded audio.
FROM ubuntu:24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        ca-certificates \
        tzdata \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1

# 工作目錄由 docker-compose.yml 的 working_dir 覆蓋為專案的絕對路徑
# (與主機相同),CMD 的相對路徑因此解析到掛載進來的 .venv
WORKDIR /app
CMD ["./.venv/bin/python", "main.py", "--bot"]
