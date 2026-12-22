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
#   and Demucs run inside the container from the mounted envs/, and the GPU comes
#   from the NVIDIA container runtime. The stage adds the C compiler that fast
#   decoding needs and the static FFmpeg 9.1 build of the Modal image, which converts
#   the audio here; ffprobe is still the package's.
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

# The same static FFmpeg build as the Modal image, so both GPU modes decode damaged
# audio alike: after damage in stereo AAC the package's 8.0.1 writes noise where 9.1
# writes zeros, and only zeros are found and reported. Keep the URL and the SHA-256
# equal to FFMPEG_URL and FFMPEG_SHA256 in modal_app.py (tests/test_dependency_pins.py
# compares them). /usr/local/bin comes before the package's ffmpeg in PATH
ARG FFMPEG_URL=https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/ffmpeg-n9.1-7-gb19b76de55-linux64-lgpl-9.1.tar.xz
ARG FFMPEG_SHA256=bf268ec74d429d326b1aabcce78012d463f383ada0a2d1c438f9343a753cb1d6
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        xz-utils \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL -o /tmp/ffmpeg.tar.xz "$FFMPEG_URL" \
    && echo "$FFMPEG_SHA256  /tmp/ffmpeg.tar.xz" | sha256sum -c - \
    && tar -xJf /tmp/ffmpeg.tar.xz -C /usr/local/bin --strip-components=2 --no-same-owner --wildcards '*/bin/ffmpeg' \
    && rm /tmp/ffmpeg.tar.xz


# Last, so that a build without a target still gives the thin image, unchanged
FROM base
