# 🎙️ ASR Bot — Speech-to-Text Tool

[![lang-en](https://img.shields.io/badge/lang-en-red.svg)](README.md) [![lang-zh--TW](https://img.shields.io/badge/lang-zh--TW-lightgrey.svg)](README.zh-TW.md)

A speech-to-text tool optimized for **everyday Taiwanese-Mandarin conversation** (quiet voices, noisy backgrounds, long recordings): the **FireRedASR2-AED** transcription engine (sidecar architecture), **Demucs vocal separation** pre-processing, **Silero VAD** segmentation, and **pyannote community-1** speaker labels — usable both as a **CLI** and as a **Telegram Bot**.

> Engine selection rationale: in July 2026 four engines (Breeze-ASR-25/26, SenseVoice-Small, FireRedASR2-AED)
> were benchmarked on real recordings; FireRed came out best overall on accuracy, hallucination rate and
> speed (reports: `docs/asr_engine_comparison*.html`).
> The multi-engine version is preserved at git tag **`multi-engine-final`**.

---

## ✨ Features

- **FireRedASR2-AED transcription**: an industrial-grade model with SOTA results on Mainland-Chinese dialect/accent benchmarks, near-zero hallucination, RTF ~0.03 (about 2 minutes for a 1-hour recording); output converted to Taiwan Traditional Chinese via OpenCC `s2twp`
- **Sidecar architecture**: FireRed officially requires Python 3.11+, so the model runs in an isolated environment and the bot calls it over localhost HTTP — main-environment dependencies are unaffected
- **Vocal separation (optional)**: Demucs extracts the vocal stem from noisy backgrounds before recognition, improving quiet-voice + noise scenarios
- **Speaker labels (optional)**: pyannote community-1 (isolated environment), exclusive diarization precisely aligned with transcription timestamps, adjacent same-speaker micro-segments merged automatically
- **VAD pre-processing**: Silero VAD silence-based segmentation (tunable threshold, suited to quiet voices), with overlong speech split intelligently at silence
- **Robustness**: hallucination-loop filter, gain-boost retry for blank segments, explicit markers for unrecognizable segments (nothing silently lost), full-lifecycle temp-file cleanup
- **Telegram Bot**: self-hosted Bot API server lifts the 20MB limit (up to 2GB), user whitelist, `/status` for GPU/RAM, transcripts always returned as .txt files (with duration and processing-time stats)

---

## 🔄 Processing Pipeline

```mermaid
flowchart TD
    Audio(["Audio file (m4a/mp3/ogg/...)"]) --> Wav["Convert to mono 16kHz WAV"]
    Wav --> CheckSep{"Vocal separation? (optional)"}
    CheckSep -- "yes" --> Demucs["Demucs vocal stem extraction (venv_diar subprocess)"]
    Demucs --> CheckDia
    CheckSep -- "no" --> CheckDia{"Speaker labels? (optional)"}

    CheckDia -- "yes" --> Dia["pyannote community-1 diarization (venv_diar subprocess)"]
    Dia --> Merge["Merge adjacent same-speaker micro-segments (≤0.6s gap, ≤20s)"]
    Merge --> DiaASR["Transcribe each segment via FireRed sidecar"]
    DiaASR --> OutDia(["[Speaker N] [MM:SS - MM:SS] text"])

    CheckDia -- "no" --> Vad["Silero VAD silence-based segmentation"]
    Vad --> VadASR["Transcribe each segment via FireRed sidecar"]
    VadASR --> OutNormal(["[MM:SS - MM:SS] text"])

    DiaASR -.-> Retry["Blank/hallucinated segments: retry with gain + widened padding; mark [low volume] if still empty"]
    VadASR -.-> Retry
```

---

## 📋 Requirements

- **Main environment**: Python 3.10+, CUDA GPU (8GB+ recommended), FFmpeg
- **FireRed sidecar environment**: Python 3.11+, torch 2.7+ (isolated venv)
- **Diarization / vocal-separation environment**: Python 3.11, pyannote.audio 4.x + demucs (isolated venv, can be shared)
- WSL2 users: keep each environment's data directories on ext4; 7GB RAM is enough (FireRed loads with mmap+bf16 for low memory)

---

## 🚀 Quick Start

### 1. Main environment

```bash
pip install -r requirements.txt
# Install PyTorch for your CUDA version, e.g.:
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### 2. FireRed sidecar environment

```bash
uv venv --python 3.11 <repo>/envs/venv_firered
uv pip install --python <repo>/envs/venv_firered/bin/python torch==2.7.1 torchaudio==2.7.1 \
    --index-url https://download.pytorch.org/whl/cu126
git clone https://github.com/FireRedTeam/FireRedASR2S <repo>/envs/FireRedASR2S
# Install the remaining dependencies per the official instructions,
# and download the FireRedASR2-AED weights
```

### 3. Diarization / vocal-separation environment (optional)

```bash
uv venv --python 3.11 <repo>/envs/venv_diar
uv pip install --python <repo>/envs/venv_diar/bin/python "pyannote.audio>=4" demucs python-dotenv \
    torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
# Accept the pyannote/speaker-diarization-community-1 terms on HuggingFace
```

### 4. Configuration

```bash
cp .env.example .env   # fill in tokens and environment paths; see comments in the file
```

### 5. Usage

```bash
# CLI: transcribe an audio file
python3 main.py -i meeting.m4a -o transcript.txt

# CLI: enable speaker labels
python3 main.py -i meeting.m4a -s

# Telegram Bot (directly on the host)
python3 main.py --bot

# Telegram Bot (Docker, recommended): brings up the self-hosted API server
# and the bot together, restarts on boot; venvs and model weights are
# mounted from the host, not baked into the image
docker compose up -d
docker compose logs -f asr-bot
```

> Note: never run the Docker bot and a host-run bot at the same time
> (the two polling loops would steal each other's messages).

**CLI options:**

| Option | Short | Description |
|--------|-------|-------------|
| `--input` | `-i` | Input audio file path |
| `--output` | `-o` | Output transcript path (omit to print to the terminal) |
| `--speaker-labels` | `-s` | Enable speaker labels |
| `--bot` | `-b` | Start Telegram Bot mode |

**Bot commands:**

| Command | Description |
|---------|-------------|
| `/start` | Welcome message and feature overview |
| `/help` | Usage instructions |
| `/status` | Server GPU / RAM status and the current model |

### Self-hosted Telegram Bot API server (lifting the 20MB limit)

See the comments in `docker-compose.yml`: obtain an api_id/api_hash at
https://my.telegram.org, fill them into `.env`, then `docker compose up -d`
(starts the bot as well; for the API server alone use
`docker compose up -d telegram-bot-api`).
The first switch requires a logOut against the cloud API (switching back
to the cloud takes a 10-minute wait).

---

## 📁 Project Layout

```
.
├── main.py                     # CLI / Bot entry point
├── sidecar/
│   ├── firered_server.py       # FireRed persistent HTTP server (runs in venv_firered)
│   ├── diar_runner.py          # pyannote community-1 diarization (runs in venv_diar)
│   └── vocal_separate.py       # Demucs vocal separation (runs in venv_diar)
├── src/
│   ├── asr_base.py             # ASR model abstract interface
│   ├── asr_model.py            # Engine loading
│   ├── firered_model.py        # FireRed sidecar client (startup/monitoring/transcription/s2twp)
│   ├── diarization.py          # Speaker labels (subprocess wrapper + same-speaker merging)
│   ├── vad.py                  # Silero VAD (tunable threshold, smart splits at silence, gain)
│   ├── audio_utils.py          # Conversion / vocal-separation wrapper / temp cleanup
│   ├── transcriber.py          # Unified transcription flow (retries, hallucination filter, markers)
│   ├── config.py               # Configuration management (validated at startup)
│   ├── logger.py               # Logging
│   └── telegram_bot.py         # Telegram Bot (whitelist, /status, self-hosted API, stats)
├── tests/                      # pytest tests
├── docs/                       # Experiment reports (gitignored)
├── Dockerfile                  # Thin runtime image for the bot (system deps; envs are mounted)
├── docker-compose.yml          # One-command self-hosted Telegram API + bot
└── requirements.txt            # Main-environment dependencies
```

---

## 📜 License

- **This project's code**: MIT (see [LICENSE](LICENSE))
- **FireRedASR2-AED**: Apache 2.0 ([FireRedTeam/FireRedASR2-AED](https://huggingface.co/FireRedTeam/FireRedASR2-AED))
- **pyannote/speaker-diarization-community-1**: CC-BY-4.0 (terms acceptance required)
- **Demucs**: MIT
