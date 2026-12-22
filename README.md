# ASR Bot — Speech-to-Text Tool

[![lang-en](https://img.shields.io/badge/lang-en-red.svg)](README.md) [![lang-zh--TW](https://img.shields.io/badge/lang-zh--TW-lightgrey.svg)](README.zh-TW.md)

A self-hosted speech-to-text tool tuned for everyday Taiwan Mandarin, including
quiet voices, noisy backgrounds, and long recordings. Every file is transcribed
on a [Modal](https://modal.com) cloud GPU by **MOSS-Transcribe-Diarize**,
which writes the text and labels the speakers in a single pass. Optional
**Demucs-based vocal enhancement** and **Silero VAD** run in the same GPU
container. The host only runs the Telegram Bot or the command line: it takes
audio or video files (extracting a video's audio track locally), uploads the
audio, follows the progress and formats the transcript, so it needs no GPU.

I also use this project to try out new ideas for
[how I work with AI coding agents](#development-process).

## Cloud GPU and local GPU

The models need a GPU, and there are two ways to provide one:

- **Cloud GPU**: you rent one from [Modal](https://modal.com) and pay for the
  time you use, so your computer needs no graphics card. This version works
  this way: you deploy it to your own Modal account and Modal bills you
  directly.
- **Local GPU**: the models run on the NVIDIA card in your computer, with no
  cloud bill. This version does not support it. Only the older version at git
  tag [`multi-engine-final`](https://github.com/joecyeh/asr-bot/tree/multi-engine-final)
  does, and it no longer gets updates, not even security fixes.

Please use this version; the older one is kept for reference only. Either way,
the Telegram Bot and the command line run on your own computer. To install,
follow the [Quick Start](#quick-start).

> **Upgrading from the older version:** set `ASR_ENGINE=modal` in `.env` (or remove the line).
> Any other value now stops the bot at startup, so it never silently starts
> billing GPU time.

---

## Features

- **MOSS-Transcribe-Diarize**: [OpenMOSS's 0.9B model](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) produces the transcript, speaker labels and timestamps in a single pass; long recordings are windowed at silences with overlapping windows so speaker numbers stay consistent across the file, and the output is converted to Taiwan Traditional Chinese with OpenCC `s2twp`
- **Cloud GPU, no local GPU**: the container tries L40S first and falls back to A100-40GB and then A10; jobs have a deadline, cancellation and upload cleanup, see [Running on Modal](#running-on-modal)
- **Vocal enhancement (optional)**: Demucs estimates the vocal stem, then mixes it with the original signal (80% vocals + 20% original by default) to reduce separation artifacts
- **VAD pre-processing**: Silero VAD finds speech once, and MOSS windows the file at its silences
- **Robustness**: repetitive-hallucination filtering, falling back to the original audio when vocal enhancement removes most of the speech, retrying a window that runs out of GPU memory at half the size, and lifecycle-based temporary-file cleanup
- **Telegram Bot**: audio and video input (including iPhone .mov), optional self-hosted Bot API, user whitelist, FIFO processing queue, a progress list of the steps, `/status` with the current step and the GPU container, and transcript delivery as `.txt` files with duration and processing-time statistics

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

Everything below runs in the GPU container; the bot only uploads the file and
polls for progress. A video first has one audio track extracted locally (stream
copy, no re-encoding), and only that track is uploaded.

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

- A Linux or WSL2 host with `uv`, Git, and FFmpeg (the bot uses `ffprobe` to
  read audio length, and the bot and the CLI use `ffmpeg` to extract a video's
  audio track); no GPU is needed
- **Main environment**: Python 3.13 (torch is installed for the unit tests of
  the container-side modules)
- A [Modal](https://modal.com) account with a payment method on file, for GPUs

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
uv venv --python 3.13.18 .venv
uv pip install --python .venv/bin/python \
    torch==2.15.0 torchaudio==2.11.1 \
    --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt
```

torch comes from the CPU index because this host runs no model. `requirements.txt`
pins every other package to an exact version, except certifi, which has a
minimum version.

### 2. Deploy the GPU side on Modal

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

### 3. Configuration

```bash
cp .env.example .env
```

Edit `.env` as needed:

- Set `TELEGRAM_BOT_TOKEN` for Bot mode.
- Set `TELEGRAM_ALLOWED_USER_IDS` before a public deployment. Leaving it empty allows anyone who finds the bot to use it.
- Set `ENABLE_VOCAL_SEPARATION=true` to enable Demucs-based vocal enhancement.
- For the Docker bot, set `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` (copy `token_id` / `token_secret` from the host's `~/.modal.toml`): the container does not mount that file.
- `ASR_ENGINE` is always `modal`. Pre-processing and VAD settings (`ENABLE_VOCAL_SEPARATION`, `VAD_*`, ...) and `MOSS_WINDOW_SEC` are sent with every job; the other MOSS settings are fixed in `modal_app.py`.

### 4. Usage

```bash
# CLI: transcribe an audio file (on the Modal GPU)
.venv/bin/python main.py -i meeting.m4a -o transcript.txt

# CLI: transcribe a video (its audio track is extracted locally and uploaded)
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
| `/status` | Current file and step, queue, model, and the GPU and RAM of the container doing the transcription |
| `/stop` | Stop a transcription (buttons, or `/stop all`) |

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
bot host before upload, so only a few MB go up (a 58-second, 30 MB iPhone video
uploads 1.29 MB). In self-hosted mode the track is read straight from the
original in the shared directory, without copying the whole video first; the
original is deleted when the job ends.

### Running on Modal

The bot receives files as usual, uploads the original audio (for a video, the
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
  🔴 轉錄中：voice.ogg
  ⏳ 步驟：語音辨識 3／8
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

The Telegram interface is in Traditional Chinese on purpose; code comments,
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
├── scripts/                    # Benchmark tools (see scripts/README.md)
├── .github/workflows/ci.yml    # Unit tests on push / pull request
├── Dockerfile                  # Thin WSL2/Linux runtime image
├── docker-compose.yml          # Local Telegram API + ASR bot
└── requirements.txt            # Main-environment dependencies
```

Not in the repository: `envs/` (local environments and weights, used only by
the MOSS benchmark tools), `data/` (your recordings, transcripts and benchmark
output) and `.env`. `.gitignore` also excludes every audio and video format and `transcript*.txt`
so a private recording or video cannot be committed by accident.

---

## License

- **This project's code**: MIT (see [LICENSE](LICENSE))
- **MOSS-Transcribe-Diarize**: Apache 2.0 ([model card](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize))
- **Demucs**: MIT ([repository](https://github.com/facebookresearch/demucs))

This is a personal project, shared as-is with no support commitment.
