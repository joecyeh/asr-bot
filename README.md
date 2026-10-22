# 🎙️ ASR Bot — Speech-to-Text Tool

[![lang-en](https://img.shields.io/badge/lang-en-red.svg)](README.md) [![lang-zh--TW](https://img.shields.io/badge/lang-zh--TW-lightgrey.svg)](README.zh-TW.md)

A self-hosted speech-to-text tool tuned for everyday Taiwan Mandarin, including
quiet voices, noisy backgrounds, and long recordings. It combines
**FireRedASR2-AED**, optional **Demucs-based vocal enhancement**,
**Silero VAD**, and optional **pyannote community-1** speaker labels. It can be
used from the command line or as a Telegram Bot.

> The earlier multi-engine implementation is available at git tag
> **`multi-engine-final`**.

---

## ✨ Features

- **FireRedASR2-AED transcription**: the [upstream project](https://github.com/FireRedTeam/FireRedASR2S) reports state-of-the-art results on public Mandarin and Chinese dialect/accent benchmarks; output is converted to Taiwan Traditional Chinese with OpenCC `s2twp`
- **Isolated sidecar**: the tested FireRed environment uses Python 3.11 and torch 2.7.1, while the main application uses Python 3.10 and torch 2.6.0; the bot calls the model over localhost HTTP
- **Vocal enhancement (optional)**: Demucs estimates the vocal stem, then mixes it with the original signal (80% vocals + 20% original by default) to reduce separation artifacts
- **Speaker labels (optional)**: pyannote community-1 exclusive diarization is used to reconcile speaker segments with transcript chunks; adjacent same-speaker micro-segments are merged automatically
- **MOSS-Transcribe-Diarize engine (optional)**: [OpenMOSS's 0.9B model](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) produces transcript, speaker labels, and timestamps in a single pass; long recordings are windowed at silence with overlapping windows so speaker numbers stay consistent across the file, and `/stop` interrupts a running window at the next cancel checkpoint (every token on the `hf` path, every 16 tokens on `fast`) instead of waiting for the window to finish
- **Modal cloud transcription (optional)**: with `ASR_ENGINE=modal` the same MOSS pipeline runs on a Modal cloud GPU (L40S first, falling back to A100 and A10), so the local machine needs no GPU; jobs have a deadline, cancellation and upload cleanup, see [below](#modal-cloud-transcription-optional)
- **VAD pre-processing**: Silero VAD performs silence-based segmentation with a tunable threshold and splits overlong speech near silence
- **Robustness**: repetitive-hallucination filtering, retry with the original or normalized audio, explicit markers for unrecognized segments, and lifecycle-based temporary-file cleanup
- **Telegram Bot**: optional self-hosted Bot API, user whitelist, FIFO processing queue, `/status` for GPU/RAM, and transcript delivery as `.txt` files with duration and processing-time statistics

---

## 📊 Engine Snapshot

Re-measured in September 2026 with the engines this repository ships today, on
3 hours 21 minutes of private Taiwan Mandarin recordings (three files, two
speakers). FireRed and Breeze receive the same 2,041 Silero VAD segments through
the bot's own engine classes; MOSS transcribes each whole file through its own
600 s windowing. RTX 4060 8 GB on WSL2, vocal enhancement off, model load and a
one-segment warm-up excluded.

| Engine | ASR time | RTF ↓ | Output | Peak GPU memory |
|--------|---------:|----:|-------:|----------------:|
| **FireRedASR2-AED** (sidecar, one segment per request) | **9:43** | **0.048** | **90.5% of segments non-empty** | **2.69 GB** |
| Breeze-ASR-26 (CTranslate2 fp16, beam 5) | 47:28 | 0.236 | 100% of segments non-empty | 4.36 GB |
| MOSS-Transcribe-Diarize (600 s windows, `fast` decode) | 29:17 † | 0.146 † | 4,855 speaker-labelled segments | 6.02 GB |

† Excludes a 30-minute stall in one window: total GPU usage reached the card's
limit and WSL2 spilled to system memory instead of raising CUDA OOM; the
request timed out and the retry took 115 s. Measured wall time was 59:23.
The sidecar now caps its allocator (`MOSS_VRAM_MARGIN_MIB`) so this becomes a
clean OOM and window-halving retry; see
[docs/performance-notes.md](docs/performance-notes.md).

FireRed stays the default engine: the July 2026 side-by-side review found the
most plausible Chinese output and the fewest obvious hallucinations on quiet or
ambiguous segments, and it is by far the cheapest. MOSS is the engine to pick
when speaker labels and timestamps in one pass matter more than speed and VRAM.
This is a private-data evaluation without a reference transcript, so CER/WER
was not calculated and the result is not independently reproducible; non-empty
output rate is not an accuracy metric. The tool is
[`scripts/benchmark_engines.py`](scripts/README.md).

---

## 🔄 Processing Pipeline

```mermaid
flowchart TD
    Audio(["Audio file (m4a/mp3/ogg/...)"]) --> Wav["Convert to WAV"]
    Wav --> CheckSep{"Vocal enhancement enabled?"}
    CheckSep -- "yes" --> Demucs["Demucs: 80% vocals + 20% original (default)"]
    CheckSep -- "no" --> CheckSelf
    Demucs --> CheckSelf{"Engine diarizes on its own? (MOSS)"}

    CheckSelf -- "yes" --> Moss["Window at VAD silences (≤MOSS_WINDOW_SEC, 30s overlap)"]
    Moss --> OutDia

    CheckSelf -- "no" --> CheckDia{"Speaker labels enabled?"}
    CheckDia -- "yes" --> Dia["pyannote community-1 exclusive diarization"]
    Dia --> Merge["Merge adjacent same-speaker segments (≤0.35s gap, ≤20s)"]
    Merge --> DiaASR["Transcribe each speaker segment"]
    DiaASR --> OutDia(["[Speaker N] [MM:SS - MM:SS] text"])

    CheckDia -- "no" --> CheckVAD{"VAD enabled?"}
    CheckVAD -- "yes" --> Vad["Silero VAD segmentation"]
    Vad --> VadASR["Transcribe each speech segment"]
    VadASR --> OutNormal(["[MM:SS - MM:SS] text"])
    CheckVAD -- "no" --> Direct["Transcribe the whole WAV"]
    Direct --> OutDirect(["text or timestamped text"])

    DiaASR -.-> Retry["Blank or repetitive result: retry; otherwise mark [低音量，無法辨識]"]
    VadASR -.-> Retry
```

---

## 📋 Requirements

The currently tested deployment is **WSL2 with Ubuntu 24.04 and an NVIDIA GPU**.
The host-mounted Docker setup below is designed for that environment.

- `uv`, Git, and FFmpeg
- **Main environment**: Python 3.10, torch 2.6.0 + CUDA 12.4
- **FireRed sidecar**: Python 3.11, torch 2.7.1 + CUDA 12.6
- **Diarization / vocal enhancement**: Python 3.11, torch 2.8.0 + CUDA 12.6, pyannote.audio 4.0.7, and Demucs 4.1.0
- **MOSS sidecar (optional)**: Python 3.12, torch 2.8.0 + CUDA 12.6, transformers 5.16.1; optional prebuilt flash-attn 2.8.3
- NVIDIA GPU with 8GB+ VRAM recommended; CPU fallback exists but is much slower
- About 25GB of free disk space when the three core environments and model weights are installed (plus ~5GB for the optional MOSS environment and weights)

Keep the repository, virtual environments, model weights, and Telegram API data
on the WSL ext4 filesystem rather than under `/mnt/*`.

---

## 🚀 Quick Start

Run all commands from the repository root.

### 0. System tools

```bash
sudo apt update
sudo apt install -y ca-certificates curl ffmpeg git
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart the shell if `uv` is not immediately available.

### 1. Main environment

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python \
    torch==2.6.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/bin/python -r requirements.txt
```

### 2. FireRed sidecar environment

The commit below is the version tested by this project. Pinning it avoids
unexpected breakage from changes to upstream internal APIs or dependency files.

```bash
git clone https://github.com/FireRedTeam/FireRedASR2S envs/FireRedASR2S
git -C envs/FireRedASR2S checkout 4e7d9aaf4482a47cec1724807026b9b151926eb5

uv venv --python 3.11 envs/venv_firered
uv pip install --python envs/venv_firered/bin/python \
    torch==2.7.1 torchaudio==2.7.1 \
    --index-url https://download.pytorch.org/whl/cu126
uv pip install --python envs/venv_firered/bin/python \
    transformers==4.57.6 numpy==1.26.4 kaldiio==2.18.1 \
    kaldi-native-fbank==1.22.3 sentencepiece==0.2.2

uvx --from "huggingface-hub==0.36.2" hf download \
    FireRedTeam/FireRedASR2-AED \
    --local-dir envs/pretrained_models/FireRedASR2-AED
```

### 3. Diarization / vocal-enhancement environment (optional)

Before first use, accept the conditions for
[`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1)
and create a Hugging Face access token.

```bash
uv venv --python 3.11 envs/venv_diar
uv pip install --python envs/venv_diar/bin/python \
    torch==2.8.0 torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu126
uv pip install --python envs/venv_diar/bin/python \
    torchcodec==0.7.0 \
    --index-url https://download.pytorch.org/whl/cpu
uv pip install --python envs/venv_diar/bin/python \
    pyannote.audio==4.0.7 demucs==4.1.0 python-dotenv==1.2.2
```

TorchCodec is a pyannote dependency, but this project passes an already decoded
waveform to pyannote and does not use TorchCodec at runtime. The CPU wheel
avoids unnecessary CUDA video-decoding libraries.

### 4. MOSS sidecar environment (optional)

[MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)
needs Python 3.12 and transformers 5.x, so it runs in its own environment. The
sidecar loads the model from the weight directory with `trust_remote_code`; the
upstream Python package is not required.

```bash
uv venv --python 3.12 envs/venv_moss
uv pip install --python envs/venv_moss/bin/python \
    torch==2.8.0 torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu126
uv pip install --python envs/venv_moss/bin/python \
    transformers==5.16.1 safetensors==0.8.0 "numpy>=1.26,<3" soundfile

uvx --from "huggingface-hub==0.36.2" hf download \
    OpenMOSS-Team/MOSS-Transcribe-Diarize \
    --local-dir envs/pretrained_models/MOSS-Transcribe-Diarize
```

flash-attn is optional. It usually cannot be compiled on WSL2 (no `nvcc`), but
the [official release page](https://github.com/Dao-AILab/flash-attention/releases)
ships prebuilt Linux wheels; pick the one matching torch 2.8 / CUDA 12 /
Python 3.12 / `cxx11abiTRUE`:

```bash
uv pip install --python envs/venv_moss/bin/python \
    https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
```

On an RTX 4060 the FA2 path decoded 20–30% slower than `sdpa` at the same peak
VRAM (5-minute window: 36 vs 50 tokens/s; 20-minute window: 22 vs 27), so
`MOSS_ATTN` defaults to `sdpa` and FA2 is opt-in.

flash-attn is, however, what the default decode path uses. `MOSS_DECODE`
selects how the sidecar generates tokens:

| Value | What it does | When to use |
|---|---|---|
| `fast` (default) | Custom decode loop: flash-attn KV-cache kernel + CUDA graphs. About 2× faster generation on a 600s window (10-minute file end-to-end 264s → 128s on an RTX 4060). Needs CUDA and flash-attn; falls back to `hf` automatically if either is missing. Output is ~99% identical to `hf`; the differences are near-tie word choices, and the same input can differ slightly across processes. | Everyday use |
| `hf` | Plain `transformers` `generate()`. Bit-for-bit reproducible, about half the speed. | Comparing outputs, debugging odd `fast` results, or saving VRAM |

The MOSS sidecar stays resident between files. When Demucs vocal enhancement is
enabled it drops its preallocated cache and compiled graphs instead of exiting
(the weights stay on the GPU), so the second file onward skips the process
restart and the model reload.

How MOSS is used here: the whole file is windowed at Silero VAD silences into
chunks of at most `MOSS_WINDOW_SEC` (default 600s; peak VRAM ≈ 3GB, ≈ 4.6GB
at 1200s). Adjacent windows overlap by 30s and the per-window `[S01]`/`[S02]`
labels are mapped back to global `Speaker N` by time overlap, so a speaker who
is silent for the entire 30s overlap gets a new number in the next window. A
window that hits CUDA OOM is retried at half the size. Speaker labels are
always emitted with this engine regardless of `ENABLE_SPEAKER_LABELS`, and
output is converted with OpenCC `s2twp` like FireRed.

### 5. Configuration

```bash
cp .env.example .env
```

The default paths already match the directory layout created above. Edit `.env`
as needed:

- Set `TELEGRAM_BOT_TOKEN` for Bot mode.
- Set `TELEGRAM_ALLOWED_USER_IDS` before a public deployment. Leaving it empty allows anyone who finds the bot to use it.
- Set `HF_TOKEN` and `ENABLE_SPEAKER_LABELS=true` to enable speaker labels in Bot mode. CLI users can instead pass `--speaker-labels`.
- Set `ENABLE_VOCAL_SEPARATION=true` to enable Demucs-based vocal enhancement.
- Set `ASR_ENGINE=moss` to run MOSS locally; it needs no `HF_TOKEN`. In Telegram, `/model moss` runs on Modal instead (see below).
- `MOSS_DECODE=fast|hf` picks the MOSS decode path (see section 4); `MOSS_WINDOW_SEC`, `MOSS_ATTN` and `MOSS_VRAM_MARGIN_MIB` (allocator cap so that running out of VRAM on WSL2 raises a clean OOM and halves the window instead of stalling) are documented in `.env.example`.

### 6. Usage

```bash
# CLI: transcribe an audio file
.venv/bin/python main.py -i meeting.m4a -o transcript.txt

# CLI: enable speaker labels
.venv/bin/python main.py -i meeting.m4a -s

# Telegram Bot on the host
.venv/bin/python main.py --bot
```

### 7. WSL2/Linux Docker deployment

This Compose configuration bind-mounts the host environments and model weights;
it is not a self-contained, portable image. Complete steps 1–5 first, then set
`TELEGRAM_API_ID`, `TELEGRAM_API_HASH`, and `TELEGRAM_LOCAL_DIR` in `.env`.
Create `TELEGRAM_LOCAL_DIR` on the WSL ext4 filesystem before starting.

```bash
docker compose up -d --build
docker compose logs -f asr-bot
```

Do not run the Docker bot and a host-run bot with the same token at the same
time: their polling loops will compete for updates.

**CLI options:**

| Option | Short | Description |
|--------|-------|-------------|
| `--input` | `-i` | Input audio file path |
| `--output` | `-o` | Output transcript path; omit to print to the terminal |
| `--speaker-labels` | `-s` | Enable speaker labels |
| `--bot` | `-b` | Start Telegram Bot mode |

**Bot commands:**

| Command | Description |
|---------|-------------|
| `/start` | Welcome message and feature overview |
| `/help` | Usage instructions |
| `/status` | Current file, queue, model, and the GPU and RAM of the machine doing the transcription |
| `/model` | Show the current engine, or switch it (buttons, or `/model firered\|breeze\|moss`; moss runs on Modal) |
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

### Modal cloud transcription (optional)

With `ASR_ENGINE=modal` the bot still receives files as usual, but uploads the
original audio to a [Modal](https://modal.com) cloud GPU that runs the whole
MOSS pipeline (conversion, Demucs, VAD, MOSS). The local machine only uploads,
waits and formats the result, so it needs no GPU. Pre-processing and VAD
settings (`ENABLE_VOCAL_SEPARATION`, `VAD_*`, ...) are sent from the local
`.env` with every job, so both sides always use the same values.

You need a Modal account with a payment method on file to use GPUs.

```bash
# 1. Local: install modal and log in (opens a browser)
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/modal setup

# 2. Build the image and deploy (the first build takes tens of minutes),
#    then download the weights into a Volume (one-off)
.venv/bin/modal deploy modal_app.py
.venv/bin/modal run modal_app.py::download_weights
```

The Docker container does not mount `~/.modal.toml`, so for the containerised
bot set `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` in `.env` (copy `token_id` /
`token_secret` from the host's `~/.modal.toml`), set `ASR_ENGINE=modal`, and run
`docker compose restart asr-bot`. In Telegram both the MOSS button and
`/model moss` use Modal; local MOSS is only available via `ASR_ENGINE=moss` in `.env`.

- **GPU**: falls back in order L40S → A100-40GB → A10 when the preferred type
  is unavailable; at most 5 containers at once. The GPU actually used is logged.
- **Time limit and cost**: each job has a local deadline of
  max(20 minutes, 0.5 × audio length), covering queueing and crash retries;
  when it expires the cloud job is cancelled. Containers scale to zero after
  2 idle minutes; that idle wait is billed as GPU time too. /stop, bot shutdown and Ctrl-C in the CLI all terminate the
  cloud job.
- **Progress**: the processing message is a step list (upload, GPU start-up,
  conversion, vocal separation, speech recognition); finished steps are ticked
  with their duration and recognition shows a part progress bar. On completion
  it becomes a summary (audio length, processing time and speed-up, characters,
  speakers).
  User-facing messages never mention Modal or the cloud; the model is shown as moss.
- **/status**: shows only the machine running the transcription — the Modal
  container, never the bot host's hardware. While transcribing it shows the GPU
  model, VRAM, utilisation and temperature plus the container's RAM (used vs. the
  16 GB it is allocated; refreshed every 15 seconds, with an "updated N seconds
  ago" note); right after submission it
  shows "starting"; when idle it shows "standing by (shuts down after 2 idle
  minutes)" or "off (not billed)" depending on whether a container is still up,
  and "not ready" while the engine is loading after a switch or a switch has failed;
  none of these states shows a RAM line.
- **Cleanup**: uploads are deleted when a job ends; leftovers from a killed bot
  are swept at startup and by the daily cleanup once older than 24 hours.

---

## 🧪 Development

```bash
.venv/bin/python -m pytest -q      # unit tests; CPU only, no GPU or weights required
```

The tests stub the sidecars and the Telegram API, so they run in a few seconds
and the same suite runs in GitHub Actions on every push and pull request. GPU
behaviour (decode speed, VRAM, multi-file residency) is covered by the tools in
[`scripts/`](scripts/README.md); their findings are collected in
[`docs/performance-notes.md`](docs/performance-notes.md).

---

## 📁 Project Layout

```text
.
├── main.py                     # CLI / Bot entry point
├── modal_app.py                # Modal cloud transcription: image, Volumes, GPU function
├── sidecar/
│   ├── firered_server.py       # FireRed persistent HTTP server
│   ├── moss_server.py          # MOSS-Transcribe-Diarize persistent HTTP server
│   ├── diar_runner.py          # pyannote community-1 diarization
│   └── vocal_separate.py       # Demucs-based vocal enhancement
├── src/
│   ├── asr_base.py             # ASR model interface
│   ├── asr_model.py            # Engine loading
│   ├── sidecar_client.py       # Shared sidecar lifecycle (start / health / restart)
│   ├── firered_model.py        # FireRed sidecar client
│   ├── breeze_model.py         # Breeze-ASR-26 CT2 (faster-whisper)
│   ├── moss_model.py           # MOSS sidecar client: windowing + speaker reconciliation
│   ├── modal_remote.py         # ASR_ENGINE=modal: upload, submit, poll, cancel, cleanup
│   ├── remote_pipeline.py      # Transcription body run inside the Modal container
│   ├── remote_contract.py      # Names and data format shared by bot and cloud
│   ├── diarization.py          # Speaker-label wrapper and segment merging
│   ├── vad.py                  # Silero VAD
│   ├── audio_utils.py          # Conversion, enhancement, and cleanup
│   ├── transcriber.py          # Unified transcription flow
│   ├── config.py               # Configuration loading and validation
│   ├── logger.py               # Logging
│   └── telegram_bot.py         # Telegram Bot
├── tests/                      # pytest unit tests (CPU only, no model weights needed)
├── scripts/                    # Benchmark tools (see scripts/README.md)
├── docs/
│   ├── performance-notes.md    # Where the time goes and what was changed (zh-TW, EN summary)
│   └── research/               # Preprocessing and model-selection research (zh-TW)
├── .github/workflows/ci.yml    # Unit tests on push / pull request
├── Dockerfile                  # Thin WSL2/Linux runtime image
├── docker-compose.yml          # Local Telegram API + ASR bot
└── requirements.txt            # Main-environment dependencies
```

Not in the repository: `envs/` (isolated Python environments and model
weights), `data/` (your recordings, transcripts and benchmark output) and
`.env`. `.gitignore` also excludes every audio format and `transcript*.txt`
so a private recording cannot be committed by accident.

---

## 📜 License

- **This project's code**: MIT (see [LICENSE](LICENSE))
- **FireRedASR2-AED**: Apache 2.0 ([model card](https://huggingface.co/FireRedTeam/FireRedASR2-AED))
- **MOSS-Transcribe-Diarize**: Apache 2.0 ([model card](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize))
- **pyannote/speaker-diarization-community-1**: CC-BY-4.0 ([model card](https://huggingface.co/pyannote/speaker-diarization-community-1); conditions acceptance required)
- **Demucs**: MIT ([repository](https://github.com/facebookresearch/demucs))
