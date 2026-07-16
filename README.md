# 🎙️ ASR Bot — 語音轉文字工具

支援 **Qwen3-ASR**、**Breeze-ASR-25** 與 **SenseVoice-Small** 三引擎的語音辨識工具，內建 **Silero VAD** 前處理與 **pyannote 語者標籤**，提供 **CLI**、**Telegram Bot** 與 **GUI 桌面模式**（可打包為 Windows EXE）三種使用方式。

---

## ✨ 特色

- **三 ASR 引擎**
  - **Qwen3-ASR**：多語言支援、ForcedAligner 時間戳記對齊
  - **Breeze-ASR-25**：基於 Whisper-large-v2 微調，專為繁體中文與中英混用情境最佳化
  - **SenseVoice-Small**：輕量快速（funasr），輸出經 OpenCC s2twp 轉台灣正體
- **語者標籤**：使用 pyannote/speaker-diarization-3.1 辨識不同語者，以語者段落為單位送 ASR，精確標註每句話的說話者
- **VAD 前處理**：使用 Silero VAD 自動偵測語音段落，跳過靜音，適合 1 小時以上的長錄音
- **Telegram Bot**：傳送語音訊息或音訊檔案，即時回傳逐字稿
- **CLI 模式**：直接在終端轉錄音訊檔案
- **GUI 桌面模式**：tkinter 圖形介面，選擇音檔即可轉錄，支援打包為 Windows EXE
- **多格式支援**：m4a、mp3、ogg、flac、wav、opus、aac 等
- **時間戳記**：自動產生帶時間標記的逐字稿

---

## 🔄 處理流程

```mermaid
flowchart TD
    Audio(["音訊檔案 (m4a/mp3/ogg/...)"]) --> Wav["audio_utils：轉換為 mono 16kHz WAV"]
    Wav --> CheckDia{"啟用語者標籤？"}

    CheckDia -- "是" --> Dia["pyannote 語者分離 (speaker-diarization-3.1)"]
    Dia -- "成功" --> DiaExtract["逐語者段落擷取音訊 (前後加 0.2s padding)"]
    DiaExtract --> DiaASR["分別送 ASR 轉錄，時間戳對齊原始音檔 (每段帶上該語者身份)"]
    DiaASR --> OutDia(["輸出：[Speaker N] [MM:SS - MM:SS]  文字"])

    Dia -. "失敗或未偵測到段落 (自動回退)" .-> CheckVAD
    CheckDia -- "否 (預設)" --> CheckVAD{"啟用 VAD？ (預設開啟)"}

    CheckVAD -- "是" --> Vad["Silero VAD 偵測語音段落 (過濾靜音)"]
    Vad --> VadExtract["逐段擷取音訊 (前後加 0.4s padding)"]
    VadExtract --> VadASR["分別送 ASR 轉錄，並將時間戳對齊原始音檔"]
    VadASR --> OutNormal(["輸出：[MM:SS - MM:SS]  文字"])

    CheckVAD -- "否" --> Direct["整段 WAV 直接送 ASR 模型"]
    Direct --> OutNormal
```

> **設計備註**
> - **語者標籤架構**：以 pyannote 的語者段落為單位送 ASR（而非 ASR 後貼標籤），每段音訊只含單一語者，確保標籤準確性。
> - **Padding 會自動避開重疊**：VAD 現在會用較細的切段參數，並依相鄰段落間距自動收斂前後 padding，避免切得更細時在交界處重複辨識。
> - **不做 Volume Normalization**：Whisper / Qwen3 內部做了自己的特徵正規化，外部 Peak Normalize 反而可能因為偶發峰值壓低整段語音音量。
> - **人聲偏小的錄音**：音量小的問題主要發生在 VAD 端（小聲段落被當靜音整段丟掉），而非 ASR 端。將 `VAD_THRESHOLD` 由預設 0.5 調低至 0.3 通常即可解決；`VAD_MIN_SPEECH_DURATION_MS` 預設 250ms 以保留對話中的短應答。

---

## 📋 系統需求

- Python 3.10+
- CUDA 相容 GPU（建議，CPU 亦可執行但較慢）
- FFmpeg（音訊格式轉換）
- Docker（選用）

---

## 🚀 快速開始

### 1. 安裝依賴

```bash
pip install -r requirements.txt

# 安裝 Qwen3-ASR（使用 Qwen 引擎時需要）
pip install qwen-asr

# 安裝 PyTorch（根據你的 CUDA 版本選擇）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### 2. 設定環境變數

```bash
cp .env.example .env
```

編輯 `.env` 檔案：

```env
# ASR 引擎選擇（qwen / breeze / sensevoice）
ASR_ENGINE=breeze

# Telegram Bot Token（Bot 模式需要）
TELEGRAM_BOT_TOKEN=your-telegram-bot-token-here

# Qwen 模型設定
QWEN_MODEL_NAME=Qwen/Qwen3-ASR-1.7B
QWEN_FORCED_ALIGNER_NAME=Qwen/Qwen3-ForcedAligner-0.6B
ENABLE_TIMESTAMPS=true
MAX_NEW_TOKENS=512

# Breeze 模型設定
BREEZE_MODEL_NAME=MediaTek-Research/Breeze-ASR-25

# SenseVoice 模型設定
SENSEVOICE_MODEL_NAME=FunAudioLLM/SenseVoiceSmall

# HuggingFace 模型快取路徑（選用，預設 ~/.cache/huggingface）
# HF_HOME=/mnt/data/HF_Models

# VAD（語音活動偵測，預設開啟）
ENABLE_VAD=true
VAD_THRESHOLD=0.5
VAD_MIN_SPEECH_DURATION_MS=250
VAD_MIN_SILENCE_DURATION_MS=250
VAD_MERGE_GAP_SEC=0.35
VAD_MAX_SEGMENT_DURATION_SEC=20.0

# 語者標籤（預設關閉，需要 HuggingFace Token）
ENABLE_SPEAKER_LABELS=false
HF_TOKEN=your-huggingface-token-here
```

#### 使用語者標籤的額外步驟

1. 前往 [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) 接受模型條款
2. 前往 [HuggingFace Settings](https://huggingface.co/settings/tokens) 產生 Access Token
3. 將 Token 填入 `.env` 的 `HF_TOKEN`

### 3. 使用

#### CLI 模式

```bash
# 轉錄音檔，輸出到終端
python3 main.py -i 會議錄音.m4a

# 轉錄音檔，儲存到檔案
python3 main.py -i 會議錄音.m4a -o 逐字稿.txt

# 指定 ASR 引擎
python3 main.py -i 會議錄音.m4a -e breeze
python3 main.py -i 會議錄音.m4a -e qwen

# 啟用語者標籤（需先設定 HF_TOKEN）
python3 main.py -i 會議錄音.m4a -s

# 組合使用
python3 main.py -i 會議錄音.m4a -e qwen -s -o 逐字稿.txt
```

**CLI 參數一覽：**

| 參數 | 縮寫 | 說明 |
|------|------|------|
| `--input` | `-i` | 輸入音訊檔案路徑 |
| `--output` | `-o` | 輸出逐字稿路徑（省略則輸出到終端） |
| `--engine` | `-e` | ASR 引擎：`qwen` / `breeze` / `sensevoice`（預設讀 .env） |
| `--speaker-labels` | `-s` | 啟用語者標籤 |
| `--bot` | `-b` | 啟動 Telegram Bot 模式 |

#### GUI 桌面模式

```bash
python gui.py
```

啟動後會出現圖形介面，選擇音檔後點擊「開始轉錄」即可。GUI 模式固定使用 Breeze-ASR-25 + CPU，不需設定 `.env`。

#### Telegram Bot 模式

```bash
# 啟動 Bot（需先設定 TELEGRAM_BOT_TOKEN）
python3 main.py --bot
```

啟動後，在 Telegram 中傳送語音訊息或上傳音訊檔案給 Bot，即可收到逐字稿（.txt 檔，附語言、音檔時長與處理耗時）。

**Bot 指令一覽：**

| 指令 | 說明 |
|------|------|
| `/start` | 顯示歡迎訊息與功能簡介 |
| `/help` | 顯示使用說明 |
| `/model` | 查看目前語音辨識模型，並附按鈕（🇹🇼 Breeze / 🌏 Qwen / ⚡ SenseVoice），點按鈕即切換 |
| `/model <名稱>` | 直接切換模型（`breeze` / `qwen` / `sensevoice`，進階用法）。切換為 runtime 狀態，不寫回 .env，重啟後回到 `ASR_ENGINE` 設定 |

---

## 🐳 Docker

```bash
# 建置映像
docker build -t asr-bot .

# 啟動容器（掛載 GPU）
docker run --gpus all -it \
  -v $(pwd)/.env:/workspace/.env \
  -v /path/to/hf-cache:/data/hf \
  asr-bot python3 main.py --bot
```

---

## 📦 Windows EXE 打包

將 GUI 模式打包為 Windows 可執行檔，讓非技術使用者雙擊即可使用。

### 打包步驟

```bash
# 1. 安裝打包依賴
pip install -r requirements-build.txt

# 2. 執行打包腳本（自動下載模型 + ffmpeg + PyInstaller 打包）
python build_exe.py
```

打包完成後，產物在 `dist/ASR-Bot/` 目錄，將整個資料夾壓縮即可分發。

### 產出結構

```
dist/ASR-Bot/
├── ASR-Bot.exe       # 雙擊啟動
├── models/           # Breeze-ASR-25 模型權重
├── ffmpeg/           # ffmpeg 執行檔
└── _internal/        # PyInstaller 依賴
```

### 注意事項

- 需在 **Windows** 環境下執行打包
- 打包腳本會自動掃描產物，確保不含 `.env` 或 HF Token 等敏感資訊
- CPU 推理速度較 GPU 慢，5 分鐘音檔可能需要數分鐘處理
- 建議使用者電腦至少 8GB RAM

---

## 🔧 ASR 引擎比較

| 特性 | Qwen3-ASR | Breeze-ASR-25 | SenseVoice-Small |
|------|-----------|---------------|------------------|
| 基礎架構 | Qwen3 | Whisper-large-v2 | SenseVoice（funasr） |
| 繁體中文 | ✅ | ✅ 強化 | ✅（輸出經 OpenCC s2twp 轉台灣正體） |
| 中英混用 | ✅ | ✅ 強化 | ✅ |
| 多語言 | ✅ 多語言 | 主要中英 | 中英日韓粵（本專案強制 zh） |
| 時間戳記 | ✅ ForcedAligner（字元級 → 句子級合併） | ✅ Pipeline 內建（段落級） | ❌ 無細粒度時間戳（以 VAD 段落時間補） |
| 語者標籤相性 | ✅ 佳（句子級細粒度） | 尚可（段落級較粗） | 尚可（段落級） |
| 內部 chunking | energy-based split (≤1200s) | 30s sliding window | funasr batch_size_s=60 |
| 模型大小 | 1.7B | ~1.5B (large-v2) | ~234M（輕量、CPU 也快） |

---

## 📁 專案結構

```
.
├── main.py                 # CLI / Bot 入口
├── gui.py                  # GUI 桌面模式入口（tkinter）
├── build_exe.py            # Windows EXE 打包腳本
├── build_exe.spec          # PyInstaller 打包設定
├── src/
│   ├── asr_base.py         # ASR 模型抽象介面
│   ├── asr_model.py        # 模型載入與引擎分派
│   ├── qwen_model.py       # Qwen3-ASR 模型（含字元→句子時間戳合併）
│   ├── breeze_model.py     # Breeze-ASR-25 模型
│   ├── sensevoice_model.py # SenseVoice-Small 模型（funasr + OpenCC s2twp）
│   ├── diarization.py      # 語者標籤（pyannote speaker-diarization-3.1）
│   ├── vad.py              # VAD 語音活動偵測（Silero VAD）
│   ├── audio_utils.py      # 音訊格式轉換工具
│   ├── config.py           # 設定管理
│   ├── logger.py           # 日誌工具
│   ├── telegram_bot.py     # Telegram Bot 模組
│   └── transcriber.py      # 轉錄器（Diarization / VAD + ASR 統一流程）
├── tests/
│   ├── test_gui.py         # GUI 設定測試
│   ├── test_30s.py         # 30 秒音檔測試
│   └── test_transcribe.py  # 完整轉錄測試
├── .env.example            # 環境變數範例
├── Dockerfile              # Docker 建置檔
├── requirements.txt        # Python 依賴
├── requirements-build.txt  # EXE 打包專用依賴
└── README.md               # 本文件
```

---

## 📜 授權

本專案中使用的模型各有其授權條款：
- **Qwen3-ASR**：請參閱 [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
- **Breeze-ASR-25**：請參閱 [MediaTek-Research/Breeze-ASR-25](https://huggingface.co/MediaTek-Research/Breeze-ASR-25)
- **pyannote/speaker-diarization-3.1**：請參閱 [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
