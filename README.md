# ASR Bot — Speech-to-Text Tool

[![lang-en](https://img.shields.io/badge/lang-en-red.svg)](README.md) [![lang-zh--TW](https://img.shields.io/badge/lang-zh--TW-lightgrey.svg)](README.zh-TW.md)

A self-hosted speech-to-text tool tuned for everyday Taiwan Mandarin, including
quiet voices, noisy backgrounds, and long recordings. Every file is transcribed
by **MOSS-Transcribe-Diarize**, which writes the text and labels the speakers
in a single pass, after optional **Demucs-based vocal enhancement** and
**Silero VAD**. The models run on a GPU of your choice: a
[Modal](https://modal.com) cloud GPU, or the NVIDIA card in your own computer.
Either way the Telegram Bot or the command line runs on your computer: it takes
audio or video files (extracting a video's audio track locally), follows the
progress and formats the transcript.

I also use this project to try out new ideas for
[how I work with AI coding agents](#development-process).

## Cloud GPU and local GPU

The models need a GPU, and there are two ways to provide one. You choose with
`ASR_ENGINE` in `.env`:

- **Cloud GPU** (`ASR_ENGINE=modal`, the default): you rent one from
  [Modal](https://modal.com) and pay for the time you use, so your computer
  needs no graphics card. You deploy the GPU side to your own Modal account and
  Modal bills you directly; each recording is uploaded there to be transcribed.
- **Local GPU** (`ASR_ENGINE=local`): the models run on the NVIDIA card in your
  computer. There is no cloud bill and nothing is uploaded for transcription,
  but the card needs enough memory (8 GB is the smallest it has been run on),
  and that memory stays in use for as long as the bot runs.

Both run the same pipeline and give the same kind of transcript. Neither ever
stands in for the other: if the one you chose cannot start, the program stops
with an error instead of quietly using the other, so it never starts billing
GPU time behind your back. To install, follow the [Quick Start](#quick-start);
only step 2 differs between the two.

> **Upgrading from the older version** (git tag
> [`multi-engine-final`](https://github.com/joecyeh/asr-bot/tree/multi-engine-final),
> kept for reference only and no longer updated): set `ASR_ENGINE` to `modal` or
> `local`. The old engine names (`firered`, `breeze`, `moss`) now stop the bot at
> startup. If you still have `envs/` from that version, delete `envs/venv_moss`
> and `envs/venv_diar` before running the setup script, which keeps
> environments that already exist.

---

## Features

- **MOSS-Transcribe-Diarize**: [OpenMOSS's 0.9B model](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) produces the transcript, speaker labels and timestamps in a single pass; long recordings are windowed at silences with overlapping windows so speaker numbers stay consistent across the file, and the output is converted to Taiwan Traditional Chinese with OpenCC `s2twp`
- **Cloud GPU or your own**: on Modal the container tries L40S first and falls back to A100-40GB and then A10, and jobs have a deadline, cancellation and upload cleanup, see [Running on Modal](#running-on-modal); on a local NVIDIA card the same pipeline runs next to the bot, see [Running on a local GPU](#running-on-a-local-gpu)
- **Vocal enhancement (optional)**: Demucs estimates the vocal stem, then mixes it with the original signal (80% vocals + 20% original by default) to reduce separation artifacts
- **VAD pre-processing**: Silero VAD finds speech once, and MOSS windows the file at its silences
- **Robustness**: repetitive-hallucination filtering, falling back to the original audio when vocal enhancement removes most of the speech, retrying a window that runs out of GPU memory at half the size, and lifecycle-based temporary-file cleanup
- **Telegram Bot**: audio and video input (including iPhone .mov), optional self-hosted Bot API, user whitelist, an interface in Traditional Chinese or English that each user picks for themselves, FIFO processing queue, a progress list of the steps, `/status` with the current step and the GPU doing the work, and transcript delivery as `.txt` files with duration and processing-time statistics

---

## Engine comparison (history)

Measured in September 2026 with the engines the repository shipped at the time
(now tag `multi-engine-final`), on 3 hours 21 minutes of private Taiwan Mandarin
recordings (three files, two speakers). FireRed and Breeze received the same
2,041 Silero VAD segments through the bot's own engine classes; MOSS
transcribed each whole file through its own 600 s windowing. RTX 4060 8 GB on
WSL2, vocal enhancement off, model load and a one-segment warm-up excluded.

| Engine | ASR time | RTF ↓ | Output | Peak GPU memory |
|--------|---------:|----:|-------:|----------------:|
| **FireRedASR2-AED** (sidecar, one segment per request) | **9:43** | **0.048** | **90.5% of segments non-empty** | **2.69 GB** |
| Breeze-ASR-26 (CTranslate2 fp16, beam 5) | 47:28 | 0.236 | 100% of segments non-empty | 4.36 GB |
| MOSS-Transcribe-Diarize (600 s windows, `fast` decode) | 29:17 † | 0.146 † | 4,855 speaker-labelled segments | 6.02 GB |

† Excludes a 30-minute stall in one window, where WSL2 spilled GPU memory to
system memory instead of raising CUDA OOM; measured wall time was 59:23. The
sidecar now caps its allocator so this becomes a clean OOM and window-halving
retry.

In the July 2026 side-by-side review FireRed gave the most plausible Chinese
text and the fewest obvious hallucinations on quiet or ambiguous segments, and
it is by far the cheapest, but it has no speakers; MOSS labels speakers well,
yet it sometimes leaves stretches out of the text. pyannote speaker labels on
top of FireRed did not work well, and Breeze-ASR-26 was slow and has no
published Mandarin results. This is a private-data evaluation without a
reference transcript, so CER/WER was not calculated and the result is not
independently reproducible; non-empty output rate is not an accuracy metric.
The measuring tool, `scripts/benchmark_engines.py`, is in the same tag.

---

## Processing Pipeline

The steps are the same in both modes. With `modal` they run in the GPU
container, and the bot only uploads the file and polls for progress; with
`local` they run on the bot's own machine. A video first has one audio track
extracted locally (stream copy, no re-encoding); with `modal`, only that track
is uploaded.

```mermaid
flowchart TD
    Audio(["Audio or video file (m4a/mp3/ogg/mov/mp4/...)"]) --> Wav["Convert to WAV"]
    Wav --> CheckSep{"Vocal enhancement enabled?"}
    CheckSep -- "yes" --> Demucs["Demucs: 80% vocals + 20% original (default)"]
    CheckSep -- "no" --> Vad
    Demucs --> Vad["Silero VAD once"]
    Vad --> Moss["MOSS: windows at silences (≤MOSS_WINDOW_SEC, 30s overlap)"]
    Moss --> Out(["[Speaker N] [MM:SS - MM:SS] text"])
```

If vocal enhancement leaves far less speech than the original audio has, the
original is used instead.

MOSS windows the file into chunks of at most `MOSS_WINDOW_SEC` (default 600 s).
Adjacent windows overlap by 30 s and the per-window `[S01]`/`[S02]` labels are
mapped back to global `Speaker N` by time overlap, so a speaker who is silent
for the entire 30 s overlap gets a new number in the next window. A window that
hits CUDA OOM is retried at half the size, and segments that repeat themselves
in a loop are dropped. MOSS uses the `fast` decode path (flash-attn KV-cache
kernel and CUDA graphs) and stays resident between files; before Demucs it
drops its caches but keeps its weights on the GPU.

---

## Requirements

Both modes:

- A Linux or WSL2 host with `uv`, Git, and FFmpeg (the bot uses `ffprobe` to
  read audio length, and the bot and the CLI use `ffmpeg` to extract a video's
  audio track)
- **Main environment**: Python 3.13 with the CPU build of torch (with `local`
  it runs VAD; with `modal` only the unit tests of the container-side modules
  use it)

Cloud GPU (`modal`):

- A [Modal](https://modal.com) account with a payment method on file; the host
  needs no GPU

Local GPU (`local`):

- An NVIDIA GPU that `nvidia-smi` can see, with driver 580 or later: the
  Demucs environment installs torch for CUDA 13. On WSL2 this is the Windows
  driver; do not install one inside WSL. The only card this has been run on is
  an RTX 4060 8 GB under WSL2
- `gcc` and `libc6-dev`: the fast decode path needs a C compiler (Triton
  builds its kernel launchers with it)
- Without Docker, the host's FFmpeg also converts the audio in this mode.
  FFmpeg 9.1 or later is recommended: the Modal image and the local-GPU Docker
  image both pin 9.1, and FFmpeg versions differ in how they decode damaged
  audio. It has been run with FFmpeg 6.1.1

On WSL2, keep the repository and the Telegram API data on the ext4 filesystem
rather than under `/mnt/*`.

---

## Quick Start

Run all commands from the repository root.

### 0. System tools

```bash
sudo apt update
sudo apt install -y ca-certificates curl ffmpeg git
curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh
```

Restart the shell if `uv` is not immediately available. The steps below need
uv 0.14.0 or later, the first release that offers Python 3.13.18.

### 1. Main environment

```bash
uv venv --managed-python --python 3.13.18 .venv
uv pip install --python .venv/bin/python \
    torch==2.15.0 torchaudio==2.11.1 \
    --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt
```

torch comes from the CPU index because this environment never runs MOSS or
Demucs: on a local GPU they get environments of their own in step 2B.
`requirements.txt` pins every other package to an exact version, except
certifi, which has a minimum version.

`--managed-python` makes uv use a Python it keeps under `~/.local/share/uv`
instead of one it finds elsewhere on the host. The Docker deployment in step 5
relies on this: the container mounts that folder and sees no other Python of
the host.

### 2. The GPU side

Do 2A for a cloud GPU or 2B for a local one.

#### 2A. Cloud GPU: deploy on Modal

```bash
# Log in (opens a browser)
.venv/bin/modal setup

# Build the image and deploy (the first build takes tens of minutes),
# then download the MOSS and Demucs weights into a Volume (one-off)
.venv/bin/modal deploy modal_app.py
.venv/bin/modal run modal_weights.py
```

Modal 1.7 no longer builds images with Image Builder version 2024.10 or older;
this project is built with 2026.10 (Debian 13). Before deploying, check the
`image_builder_version` of the target environment in the output of
`.venv/bin/modal environment list --json`. If it is `null`, the environment
falls back to the workspace default, listed by
`.venv/bin/modal workspace settings list`.

The image runs Python 3.13.18 in all three of its environments: the main one
(torch 2.15.0, Silero VAD 6.3), the MOSS one (torch 2.8.0, transformers
5.27.1, prebuilt flash-attn 2.8.3.post2) and the Demucs one (torch 2.16.0,
Demucs 4.1.0). A static FFmpeg 9.1 build (FFmpeg-Builds) converts the audio;
the image has no apt FFmpeg package, and WAV files are read and written with
soundfile.

#### 2B. Local GPU: build the model environments

```bash
sudo apt install -y gcc libc6-dev
nvidia-smi                                   # must list your card
.venv/bin/python scripts/setup_local_gpu.py
```

The script builds two more environments with Python 3.13.18, `envs/venv_moss`
(torch 2.8.0 for CUDA 12.6, transformers 5.27.1, prebuilt flash-attn
2.8.3.post2) and `envs/venv_diar` (torch 2.16.0 for CUDA 13.2, Demucs 4.1.0),
downloads the MOSS weights at a pinned commit and the Demucs model into
`envs/`, and ends by checking that both environments can use CUDA. What it
installs comes from the same definition as the Modal image
(`src/model_envs.py`), so the two cannot drift apart. It is safe to run again,
for example after a download broke off. No Modal account is needed.

### 3. Configuration

```bash
cp .env.example .env
```

Edit `.env` as needed:

- Set `TELEGRAM_BOT_TOKEN` for Bot mode.
- Set `TELEGRAM_ALLOWED_USER_IDS` before a public deployment. Leaving it empty allows anyone who finds the bot to use it.
- Set `ENABLE_VOCAL_SEPARATION=true` to enable Demucs-based vocal enhancement.
- Set `ASR_ENGINE` to `modal` (the default) or `local`.
- With `modal`: pre-processing and VAD settings (`ENABLE_VOCAL_SEPARATION`, `VAD_*`, ...) and `MOSS_WINDOW_SEC` are sent with every job; the other MOSS settings are fixed in `modal_app.py`. For the Docker bot, set `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` (copy `token_id` / `token_secret` from the host's `~/.modal.toml`): the container does not mount that file.
- With `local`: every setting is read from `.env`, the MOSS ones included, and the defaults match what the setup script installs. No Modal credentials are needed.

### 4. Usage

```bash
# CLI: transcribe an audio file (on the GPU that ASR_ENGINE selects)
.venv/bin/python main.py -i meeting.m4a -o transcript.txt

# CLI: transcribe a video (its audio track is extracted first)
.venv/bin/python main.py -i recording.mov

# Telegram Bot on the host
.venv/bin/python main.py --bot
```

### 5. WSL2/Linux Docker deployment

This Compose configuration bind-mounts the host's `.venv`; it is not a
self-contained, portable image. Complete steps 1–3 first, then set
`TELEGRAM_API_ID`, `TELEGRAM_API_HASH`, and `TELEGRAM_LOCAL_DIR` in `.env`.
Create `TELEGRAM_LOCAL_DIR` on the WSL ext4 filesystem before starting.

Both containers run as uid/gid 1000 by default; set `HOST_UID` and `HOST_GID`
if yours differ. The bot container also mounts `~/.local/share/uv` read-only,
because the Python in `.venv` is a link to an interpreter that uv keeps there.

```bash
docker compose up -d --build
docker compose logs -f asr-bot
```

To run the Docker bot on a local GPU, do step 2B on the host and add the
overlay file to every `docker compose` command:

```bash
docker compose -f docker-compose.yml -f docker-compose.local-gpu.yml up -d --build
```

The overlay gives the container the GPU, builds an image that has the C
compiler and the same FFmpeg 9.1 build as the Modal image, and sets
`ASR_ENGINE=local` itself: using it means local mode, whatever `.env` says.
Docker must be able to hand the GPU to containers (the NVIDIA Container
Toolkit, or Docker Desktop's GPU support on WSL2). MOSS and Demucs run inside
the container from the `envs/` folder of the mounted project, which is why all
three environments have to be built with uv-managed Pythons: step 1 passes
`--managed-python`, and the setup script does the same for its two.

Do not run the Docker bot and a host-run bot with the same token at the same
time: their polling loops will compete for updates.

**CLI options:**

| Option | Short | Description |
|--------|-------|-------------|
| `--input` | `-i` | Input audio or video file path |
| `--output` | `-o` | Output transcript path; omit to print to the terminal |
| `--bot` | `-b` | Start Telegram Bot mode |

**Bot commands:**

| Command | Description |
|---------|-------------|
| `/start` | Welcome message and feature overview |
| `/help` | Usage instructions |
| `/status` | Current file and step, queue, model, and the GPU and RAM of the machine doing the transcription |
| `/stop` | Stop a transcription (buttons, or `/stop all`) |
| `/language` | Switch the interface between Traditional Chinese and English, for yourself only |

### Self-hosted Telegram Bot API

The cloud Bot API limits `getFile` downloads to 20MB. Telegram's local Bot API
server removes the download limit; this project applies its own 2000MB incoming
file safety limit. See the
[official local Bot API documentation](https://core.telegram.org/bots/api#using-a-local-bot-api-server).

Obtain an `api_id` and `api_hash` from
[my.telegram.org](https://my.telegram.org), put them in `.env`, and start
Compose. For the API server alone:

```bash
docker compose up -d telegram-bot-api
```

Before switching from the cloud API to a local server, call `logOut` as
described in the official documentation. After switching back, the cloud API
has a 10-minute login wait.

Videos (sent as a video or as a file) have their audio track extracted on the
bot host first, so with `modal` only a few MB go up (a 58-second, 30 MB iPhone
video uploads 1.29 MB). In self-hosted mode the track is read straight from the
original in the shared directory, without copying the whole video first; the
original is deleted when the job ends.

### Running on Modal

With `ASR_ENGINE=modal` the bot receives files as usual, uploads the original audio (for a video, the
extracted audio track) to the GPU container and polls for the result; the steps
above run there.

- **GPU**: falls back in order L40S → A100-40GB → A10 when the preferred type
  is unavailable; at most 5 containers at once. The GPU actually used is logged.
- **Time limit and cost**: each job has a local deadline of
  max(20 minutes, 0.5 × audio length), covering queueing and crash retries;
  when it expires the cloud job is cancelled. Containers scale to zero after
  2 idle minutes; that idle wait is billed as GPU time too. /stop, bot shutdown,
  and Ctrl-C or `kill` (SIGTERM) in the CLI all terminate the cloud job.
- **Progress**: the processing message is a step list (upload, GPU start-up,
  conversion, vocal separation, speech recognition); finished steps are ticked
  with their duration and recognition shows a part progress bar. If the
  container crashes and reruns the job, the list times the rerun's steps
  afresh. On completion it becomes a summary (audio length, processing time,
  characters, speakers). User-facing messages never mention
  Modal or the cloud; the model is shown as MOSS.
- **/status**: shows only the machine running the transcription — the Modal
  container, never the bot host's hardware. While transcribing, the line under
  the file name is the current step: `準備中` until the first stage arrives,
  the upload with its size, then each step, with recognition's part count:

  ```text
  轉錄中：voice.ogg
  步驟：語音辨識 3／8
  ```

  The GPU block below shows the GPU model, VRAM, utilisation and temperature
  plus the container's RAM (used vs. the 16 GB it is allocated; refreshed every
  15 seconds, with an "updated N seconds ago" note); right after submission it
  shows "starting"; when idle it shows "idle (shuts down after 2 minutes)" or
  "off (not billed)" depending on whether a container is still
  up; none of these states shows a RAM line.
- **Cleanup**: uploads are deleted when a job ends; leftovers from a killed bot
  are swept at startup and by the daily cleanup once older than 24 hours. In
  self-hosted mode the bot also sweeps the media subfolders (`voice`, `music`,
  `documents`, `videos`) of its own folder in the shared directory: everything
  at startup, and files older than 24 hours in the daily cleanup. Other bots'
  folders, the server's in-progress `temp/` and the binlogs are left alone.

### Running on a local GPU

With `ASR_ENGINE=local` the bot or the CLI runs the pipeline itself: FFmpeg and
VAD directly, Demucs as a child process, and MOSS as a child process that
stays loaded between files. Nothing is sent to Modal.

- **Startup checks**: before it takes any file, the program checks that
  `nvidia-smi` sees a GPU, that the MOSS environment and weights are there,
  and, with vocal enhancement on, that the Demucs environment is there. The
  error names what is missing and the command that installs it. A MOSS process
  that comes up on the CPU counts as a failed start. With vocal enhancement on,
  MOSS starts with the first file, so that Demucs gets an empty card first;
  that last check then fails the first file instead of the startup.
- **Progress**: the step list has no upload and no GPU start-up: conversion,
  vocal separation (when on), speech recognition.
- **/status**: shows this machine. Every NVIDIA card is listed with its model,
  VRAM, utilisation and temperature as they are at that moment, followed by the
  machine's RAM. There is no "starting", "idle" or "off" state.
- **Stopping**: /stop ends the conversion or vocal separation that is running
  and stops recognition in the middle of a window. Only VAD, which runs inside
  the bot process, finishes first. The MOSS process ends with the bot or the
  CLI: on a normal exit, on Ctrl-C, on `kill` (SIGTERM), and when the terminal
  is closed. Only a forced kill (`kill -9`) leaves it running; the next start
  then stops with an error that names its PID, so you can end it by hand.
- **GPU memory**: MOSS keeps its weights on the card for as long as the bot
  runs; there is no idle unload, so stop the bot to use the card for something
  else. Before Demucs runs, MOSS drops its caches, and a window that runs out
  of memory is retried at half the size. On the RTX 4060 8 GB under WSL2, a
  76-minute recording with vocal enhancement on took 11 minutes and the card
  peaked at 5.4 GB (December 2026); with vocal enhancement off, a 30-minute
  one reached the same peak.
- **FFmpeg**: the Docker deployment converts with the same pinned FFmpeg 9.1
  build as the Modal image. Without Docker, conversion uses the host's FFmpeg
  (9.1 or later recommended, see [Requirements](#requirements)).
- **Files**: the environments, the weights and the caches of the model
  processes (the Demucs model, the Transformers cache, compiled kernels) all
  live under `envs/`, unless `TORCH_HOME`, `HF_HOME`, `TRITON_CACHE_DIR` or
  `TORCHINDUCTOR_CACHE_DIR` is already set. Temporary files are deleted when a
  job ends; leftovers are swept at startup and by the daily cleanup.

Known limits of local mode:

- **One transcriber at a time.** Stop the bot before you use the CLI. On the
  same host a second MOSS is refused because its port is taken, and a bot that
  starts clears the temporary files a running CLI is using. With the bot in
  Docker and the CLI on the host, neither sees the other's port, so two copies
  of MOSS load and compete for the card's memory.
- **A single-user, trusted machine only.** The MOSS process listens on
  `127.0.0.1` (port 8083 by default) without authentication: it takes a file
  path and returns the transcript, with none of the bot's whitelist in front
  of it, so other users of the same machine can reach it. Never expose that
  port.
- **No overall time limit** per job: there is no bill to cap.
- **Several GPUs**: MOSS uses the first card; `/status` lists all of them.
- **A file that waits in the queue for more than a day** may be deleted by
  the daily cleanup, which goes by file age (24 hours).
- **If CUDA stops working after installation** (a broken driver, say), vocal
  separation first runs to its end on the CPU, and only then does MOSS report
  the error.

---

## Development

```bash
uv pip install --python .venv/bin/python pytest==9.2.0
.venv/bin/python -m pytest -q      # unit tests; CPU only, no GPU or weights required
```

The tests stub the sidecars and the Telegram API, so they run in a few seconds
and the same suite runs in GitHub Actions on every push to `main` and on every
pull request. GPU
behaviour (decode speed, VRAM, multi-file residency) is covered by the tools in
[`scripts/`](scripts/README.md).

The Telegram interface comes in Traditional Chinese and English, with both
wordings of each message side by side in `src/telegram_text.py`; code comments,
docstrings and logs are in English.

### Development process

I developed my AI coding workflow while building this bot. AI coding agents
write the code. I set the requirements, decide what to merge, and choose whether
and when to deploy. The diagram shows a typical change.

```mermaid
flowchart TD
    S["Claude drafts the spec"] --> A{{"I review the spec summary<br/>and decide whether to proceed"}}
    A --> T["Claude writes a failing test,<br/>then makes it pass"]
    T --> C["Claude reviews the change<br/>in a fresh session"]
    T --> G["GPT reviews the change<br/>in a fresh session"]
    C --> F["A bug reported in review must be<br/>reproduced before it can be fixed"]
    G --> F
    F --> M{{"I decide whether to merge"}}
    M --> D{{"I decide whether and when to deploy"}}
```

For each scenario in the spec that can be tested automatically, Claude confirms
that the test fails before implementing the behaviour. Each reviewer
independently looks for bugs and gaps in test coverage without seeing the coding
conversation.

The highest risk level that applies to a change determines the process. For
example, a one-line permissions fix is high risk even when the expected
behaviour is clear.

| Change | Spec | Independent code review (default) |
|---|---|---|
| Low risk (e.g. docs or a one- or two-line fix with clear expected behaviour) | None | None (Claude self-checks) |
| Typical (see diagram above) | Written | One round |
| High risk (e.g. billing, deployment settings, file deletion or potential data loss) | Written and independently reviewed | Two rounds |

---

## Project Layout

```text
.
├── main.py                     # CLI / Bot entry point
├── modal_app.py                # Modal cloud transcription: image, Volumes, GPU function
├── modal_weights.py            # One-off: download weights into the Modal Volume (modal run)
├── sidecar/
│   ├── moss_server.py          # MOSS-Transcribe-Diarize persistent HTTP server
│   └── vocal_separate.py       # Demucs-based vocal enhancement
├── src/
│   ├── asr_base.py             # ASR model interface
│   ├── asr_model.py            # Engine loading
│   ├── sidecar_client.py       # Shared sidecar lifecycle (start / health / restart)
│   ├── moss_model.py           # MOSS sidecar client: windowing + speaker reconciliation
│   ├── model_envs.py           # What the MOSS and Demucs environments install (Modal image and local setup)
│   ├── modal_remote.py         # Bot side: upload, submit, poll, cancel, cleanup
│   ├── remote_pipeline.py      # Transcription body run inside the Modal container
│   ├── remote_contract.py      # Names and data format shared by bot and cloud
│   ├── vad.py                  # Silero VAD
│   ├── audio_utils.py          # Conversion, video audio extraction, enhancement, and cleanup
│   ├── transcriber.py          # Unified transcription flow
│   ├── config.py               # Configuration loading and validation
│   ├── gpu_status.py           # nvidia-smi query and formatting for /status
│   ├── logger.py               # Logging
│   ├── telegram_text.py        # Text the bot sends to Telegram users
│   └── telegram_bot.py         # Telegram Bot
├── tests/                      # pytest unit tests (CPU only, no model weights needed)
├── scripts/                    # Local GPU setup script and benchmark tools (see scripts/README.md)
├── .github/workflows/ci.yml    # Unit tests on push / pull request
├── Dockerfile                  # Thin WSL2/Linux runtime image
├── docker-compose.yml          # Local Telegram API + ASR bot
├── docker-compose.local-gpu.yml  # Overlay: the Docker bot on a local NVIDIA GPU
└── requirements.txt            # Main-environment dependencies
```

Not in the repository: `envs/` (the model environments, weights and caches of
local GPU mode, also used by the benchmark tools), `data/` (your recordings, transcripts and benchmark
output), `user_languages.json` (the interface language each user chose) and `.env`.
`.gitignore` also excludes every audio and video format and `transcript*.txt`
so a private recording or video cannot be committed by accident.

---

## License

- **This project's code**: MIT (see [LICENSE](LICENSE))
- **MOSS-Transcribe-Diarize**: Apache 2.0 ([model card](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize))
- **Demucs**: MIT ([repository](https://github.com/facebookresearch/demucs))

This is a personal project, shared as-is with no support commitment.
