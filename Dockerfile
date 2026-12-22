# Thin runtime image for asr-bot
#
# Approach: the image installs only system dependencies (ffmpeg etc., a few hundred MB).
# The Python venv (.venv) is not baked in: docker-compose.yml mounts it at the same
# absolute path as on the host, so its symlinks work as they are and code or
# dependency updates need no rebuild.
#
# Two build targets:
# - the default (last stage): for ASR_ENGINE=modal. The bot runs no model (MOSS runs
#   on Modal GPUs, see modal_app.py), so the image needs no GPU support; ffmpeg stays
#   for ffprobe, which reads the length of uploaded audio, and for extracting a
#   video's audio track.
# - local-gpu: for ASR_ENGINE=local, selected by docker-compose.local-gpu.yml. MOSS
#   and Demucs run inside the container from the mounted envs/, the GPU comes from
#   the NVIDIA container runtime, and this ffmpeg also converts the audio. The stage
#   only adds the C compiler that fast decoding needs.
FROM ubuntu:26.04 AS base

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


FROM base AS local-gpu

# gcc / libc6-dev: Triton needs a C compiler to build the kernel launchers for
# torch.compile (the same packages as in the Modal image, modal_app.py)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        gcc \
        libc6-dev \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*


# Last, so that a build without a target still gives the thin image, unchanged
FROM base
