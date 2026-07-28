# 🎙️ ASR Bot — 語音轉文字工具

[![lang-en](https://img.shields.io/badge/lang-en-lightgrey.svg)](README.md) [![lang-zh--TW](https://img.shields.io/badge/lang-zh--TW-red.svg)](README.zh-TW.md)

針對**台灣國語日常對話**(人聲偏小、背景吵雜、長錄音)最佳化的語音轉文字工具:
**FireRedASR2-AED** 轉錄引擎(sidecar 架構)、**Demucs 人聲分離**前處理、**Silero VAD** 切段、**pyannote community-1** 語者標籤,提供 **CLI** 與 **Telegram Bot** 兩種使用方式。

> 引擎選型依據:2026-07 以真實錄音對四引擎(Breeze-ASR-25/26、SenseVoice-Small、FireRedASR2-AED)實測,
> FireRed 在準確度、幻覺率、速度的綜合表現最佳(報告:`docs/asr_engine_comparison*.html`)。
> 多引擎版本保留於 git tag **`multi-engine-final`**。

---

## ✨ 特色

- **FireRedASR2-AED 轉錄**:大陸方言/口音基準 SOTA 的工業級模型,幻覺趨近零、RTF ~0.03(1 小時錄音約 2 分鐘);輸出經 OpenCC `s2twp` 轉台灣正體
- **Sidecar 架構**:FireRed 官方需 Python 3.11+,模型跑在獨立環境,bot 透過 localhost HTTP 呼叫 — 主環境依賴不受影響
- **人聲分離(可選)**:Demucs 從吵雜背景抽出人聲 stem 再進辨識,改善小聲＋噪音情境
- **語者標籤(可選)**:pyannote community-1(獨立環境),exclusive diarization 與轉錄時間戳精準對齊,同語者微段自動合併
- **VAD 前處理**:Silero VAD 靜音切段(threshold 可調,適合小聲人聲),超長語音在靜音處智慧切分
- **穩健性**:幻覺迴圈過濾器、空白段增益重試、無法辨識段落標記(不靜默遺失)、暫存檔全生命週期清理
- **Telegram Bot**:自架 Bot API server 解除 20MB 限制(上限 2GB)、使用者白名單、`/status` 查看 GPU/RAM、逐字稿一律以 .txt 檔回傳(附時長與耗時)

---

## 🔄 處理流程

```mermaid
flowchart TD
    Audio(["音訊檔案 (m4a/mp3/ogg/...)"]) --> Wav["轉換為 mono 16kHz WAV"]
    Wav --> CheckSep{"人聲分離?(可選)"}
    CheckSep -- "是" --> Demucs["Demucs 抽出人聲 stem(venv_diar 子行程)"]
    Demucs --> CheckDia
    CheckSep -- "否" --> CheckDia{"語者標籤?(可選)"}

    CheckDia -- "是" --> Dia["pyannote community-1 語者分離(venv_diar 子行程)"]
    Dia --> Merge["同語者相鄰微段合併(≤0.6s gap, ≤20s)"]
    Merge --> DiaASR["逐段送 FireRed sidecar 轉錄"]
    DiaASR --> OutDia(["[Speaker N] [MM:SS - MM:SS] 文字"])

    CheckDia -- "否" --> Vad["Silero VAD 靜音切段"]
    Vad --> VadASR["逐段送 FireRed sidecar 轉錄"]
    VadASR --> OutNormal(["[MM:SS - MM:SS] 文字"])

    DiaASR -.-> Retry["空白/幻覺段:增益+加寬 padding 重試,仍無果標記[低音量]"]
    VadASR -.-> Retry
```

---

## 📋 系統需求

- **主環境**:Python 3.10+、CUDA GPU(建議 8GB+)、FFmpeg
- **FireRed sidecar 環境**:Python 3.11+、torch 2.7+(獨立 venv)
- **語者分離/人聲分離環境**:Python 3.11、pyannote.audio 4.x + demucs(獨立 venv,可共用)
- WSL2 使用者:各環境的資料目錄置於 ext4;7GB RAM 亦可運行(FireRed 以 mmap+bf16 低記憶體載入)

---

## 🚀 快速開始

### 1. 主環境

```bash
pip install -r requirements.txt
# PyTorch 依 CUDA 版本安裝(例):
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### 2. FireRed sidecar 環境

```bash
uv venv --python 3.11 <repo>/envs/venv_firered
uv pip install --python <repo>/envs/venv_firered/bin/python torch==2.7.1 torchaudio==2.7.1 \
    --index-url https://download.pytorch.org/whl/cu126
git clone https://github.com/FireRedTeam/FireRedASR2S <repo>/envs/FireRedASR2S
# 依官方說明安裝其餘依賴,並下載 FireRedASR2-AED 權重
```

### 3. 語者分離 / 人聲分離環境(可選)

```bash
uv venv --python 3.11 <repo>/envs/venv_diar
uv pip install --python <repo>/envs/venv_diar/bin/python "pyannote.audio>=4" demucs python-dotenv \
    torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
# 到 HuggingFace 接受 pyannote/speaker-diarization-community-1 條款
```

### 4. 設定

```bash
cp .env.example .env   # 填入 token 與各環境路徑,見檔內註解
```

### 5. 使用

```bash
# CLI:轉錄音檔
python3 main.py -i 會議錄音.m4a -o 逐字稿.txt

# CLI:啟用語者標籤
python3 main.py -i 會議錄音.m4a -s

# Telegram Bot(主機直跑)
python3 main.py --bot

# Telegram Bot(Docker,建議):一次帶起自架 API server + bot,
# 開機自動重啟;venv 與模型由主機掛載,不打包進映像
docker compose up -d
docker compose logs -f asr-bot
```

> 注意:Docker 與主機直跑的 bot 不能同時開(兩個輪詢會互搶訊息)。

**CLI 參數:**

| 參數 | 縮寫 | 說明 |
|------|------|------|
| `--input` | `-i` | 輸入音訊檔案路徑 |
| `--output` | `-o` | 輸出逐字稿路徑(省略則輸出到終端) |
| `--speaker-labels` | `-s` | 啟用語者標籤 |
| `--bot` | `-b` | 啟動 Telegram Bot 模式 |

**Bot 指令:**

| 指令 | 說明 |
|------|------|
| `/start` | 歡迎訊息與功能簡介 |
| `/help` | 使用說明 |
| `/status` | 伺服器 GPU / RAM 狀態與目前模型 |

### 自架 Telegram Bot API server(解除 20MB 限制)

見 `docker-compose.yml` 檔內說明:到 https://my.telegram.org 取得 api_id/api_hash,
填入 `.env` 後 `docker compose up -d`(會連同 bot 一起啟動;只要 API server
可用 `docker compose up -d telegram-bot-api`)。
首次切換需對雲端 API 執行 logOut(切回雲端要等 10 分鐘)。

---

## 📁 專案結構

```
.
├── main.py                     # CLI / Bot 入口
├── sidecar/
│   ├── firered_server.py       # FireRed 常駐 HTTP server(venv_firered 執行)
│   ├── diar_runner.py          # pyannote community-1 語者分離(venv_diar 執行)
│   └── vocal_separate.py       # Demucs 人聲分離(venv_diar 執行)
├── src/
│   ├── asr_base.py             # ASR 模型抽象介面
│   ├── asr_model.py            # 引擎載入
│   ├── firered_model.py        # FireRed sidecar client(啟動/監控/轉錄/簡轉繁)
│   ├── diarization.py          # 語者標籤(子行程封裝 + 同語者合併)
│   ├── vad.py                  # Silero VAD(threshold 可調、靜音處智慧切分、增益)
│   ├── audio_utils.py          # 轉檔 / 人聲分離封裝 / 暫存清理
│   ├── transcriber.py          # 統一轉錄流程(重試、幻覺過濾、標記)
│   ├── config.py               # 設定管理(啟動期驗證)
│   ├── logger.py               # 日誌
│   └── telegram_bot.py         # Telegram Bot(白名單、/status、自架 API、統計)
├── tests/                      # pytest 測試
├── docs/                       # 實驗報告(gitignored)
├── Dockerfile                  # bot 薄運行時映像(系統依賴;環境用掛載)
├── docker-compose.yml          # 自架 Telegram API + bot 一鍵啟動
└── requirements.txt            # 主環境依賴
```

---

## 📜 授權

- **本專案程式碼**:MIT(見 [LICENSE](LICENSE))
- **FireRedASR2-AED**:Apache 2.0([FireRedTeam/FireRedASR2-AED](https://huggingface.co/FireRedTeam/FireRedASR2-AED))
- **pyannote/speaker-diarization-community-1**:CC-BY-4.0(需接受條款)
- **Demucs**:MIT
