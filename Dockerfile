# Thin runtime image for asr-bot
#
# Approach: the image installs only system dependencies (ffmpeg etc., a few hundred MB).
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

# working_dir in docker-compose.yml overrides this with the project's absolute path
# (the same as on the host), so the relative path in CMD resolves to the mounted .venv
WORKDIR /app
CMD ["./.venv/bin/python", "main.py", "--bot"]
