# 🎙️ ASR Bot — 語音轉文字工具

支援 **Qwen3-ASR** 與 **Breeze-ASR-25** 雙引擎的語音辨識工具，內建 **Silero VAD** 前處理，提供 CLI 與 Telegram Bot 兩種使用模式。

---

## ✨ 特色

- **雙 ASR 引擎**
  - **Qwen3-ASR**：多語言支援、ForcedAligner 時間戳記對齊
  - **Breeze-ASR-25**：基於 Whisper-large-v2 微調，專為繁體中文與中英混用情境最佳化
- **VAD 前處理**：使用 Silero VAD 自動偵測語音段落，跳過靜音，適合 1 小時以上的長錄音
- **Telegram Bot**：傳送語音訊息或音訊檔案，即時回傳逐字稿
- **CLI 模式**：直接在終端轉錄音訊檔案
- **多格式支援**：m4a、mp3、ogg、flac、wav、opus、aac 等
- **時間戳記**：自動產生帶時間標記的逐字稿

---

## � 處理流程

```
音訊檔案（m4a/mp3/ogg/...）
  │
  ▼
audio_utils：轉換為 mono 16kHz WAV
  │
  ▼
┌─ VAD 開啟（預設）─────────────────────────────┐
│ Silero VAD 偵測語音段落                         │
│   → 過濾靜音，只保留有語音的時間範圍              │
│   → 合併相鄰過近的語音段（< 1 秒間隔）           │
│                                                │
│ 逐段擷取音訊（前後各加 0.4s padding 防吃字）      │
│   → 分別送 ASR 模型                             │
│   → 模型內部自動處理 chunking：                  │
│     • Qwen：energy-based split (≤1200s)        │
│     • Breeze：30s sliding window               │
│                                                │
│ 時間戳偏移回原始音檔時間 → 合併所有段落結果        │
└────────────────────────────────────────────────┘
┌─ VAD 關閉 ─────────────────────────────────────┐
│ 整段 WAV 直接送 ASR 模型                         │
└────────────────────────────────────────────────┘
  │
  ▼
格式化輸出（含時間戳記）
```

> **設計備註**
> - **Padding 不會造成重複辨識**：VAD 的 `merge_gap_sec=1.0s` 保證相鄰段落間距 > 1 秒，而雙邊 padding 總和僅 `0.4s × 2 = 0.8s`，因此段落音訊在時間軸上不會重疊。
> - **不做 Volume Normalization**：Whisper / Qwen3 內部做了自己的特徵正規化，外部 Peak Normalize 反而可能因為偶發峰值（咳嗽、摔門）壓低整段語音音量。
> - **Qwen 內部 chunking**：`qwen_asr` 的 `split_audio_into_chunks` 使用 energy-based boundary search，不是 VAD。我們的 VAD 負責過濾靜音，Qwen 自己負責長段落的內部分割。

---

## �📋 系統需求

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
# ASR 引擎選擇（qwen 或 breeze）
ASR_ENGINE=qwen

# Telegram Bot Token（Bot 模式需要）
TELEGRAM_BOT_TOKEN=your-telegram-bot-token-here

# Qwen 模型設定
MODEL_NAME=Qwen/Qwen3-ASR-1.7B
FORCED_ALIGNER_NAME=Qwen/Qwen3-ForcedAligner-0.6B
ENABLE_TIMESTAMPS=true
MAX_NEW_TOKENS=512

# Breeze 模型設定
BREEZE_MODEL_NAME=MediaTek-Research/Breeze-ASR-25

# VAD（語音活動偵測，預設開啟）
ENABLE_VAD=true
```

### 3. 使用

#### CLI 模式

```bash
# 轉錄音檔，輸出到終端
python3 main.py --input 會議錄音.m4a

# 轉錄音檔，儲存到檔案
python3 main.py --input 會議錄音.m4a --output 逐字稿.txt

# 使用 Breeze 引擎
ASR_ENGINE=breeze python3 main.py --input 會議錄音.m4a

# 使用 Qwen3 引擎
ASR_ENGINE=qwen python3 main.py --input 會議錄音.m4a

# 關閉 VAD（直接整段送模型）
ENABLE_VAD=false python3 main.py --input 會議錄音.m4a
```

#### Telegram Bot 模式

```bash
# 啟動 Bot（需先設定 TELEGRAM_BOT_TOKEN）
python3 main.py --bot
```

啟動後，在 Telegram 中傳送語音訊息或上傳音訊檔案給 Bot，即可收到逐字稿。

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

## 🔧 ASR 引擎比較

| 特性 | Qwen3-ASR | Breeze-ASR-25 |
|------|-----------|---------------|
| 基礎架構 | Qwen3 | Whisper-large-v2 |
| 繁體中文 | ✅ | ✅ 強化 |
| 中英混用 | ✅ | ✅ 強化 |
| 多語言 | ✅ 多語言 | 主要中英 |
| 時間戳記 | ✅ ForcedAligner（字元級 → 句子級合併） | ✅ Pipeline 內建（段落級） |
| 內部 chunking | energy-based split (≤1200s) | 30s sliding window |
| 模型大小 | 1.7B | ~1.5B (large-v2) |

---

## 📁 專案結構

```
.
├── main.py                 # 應用程式入口
├── src/
│   ├── asr_base.py         # ASR 模型抽象介面
│   ├── asr_model.py        # 模型載入與引擎分派
│   ├── qwen_model.py       # Qwen3-ASR 模型（含字元→句子時間戳合併）
│   ├── breeze_model.py     # Breeze-ASR-25 模型
│   ├── vad.py              # VAD 語音活動偵測（Silero VAD）
│   ├── audio_utils.py      # 音訊格式轉換工具
│   ├── config.py           # 設定管理
│   ├── logger.py           # 日誌工具
│   ├── telegram_bot.py     # Telegram Bot 模組
│   └── transcriber.py      # 轉錄器（VAD + ASR 統一流程）
├── tests/
│   ├── test_30s.py         # 30 秒音檔測試
│   └── test_transcribe.py  # 完整轉錄測試
├── .env.example            # 環境變數範例
├── Dockerfile              # Docker 建置檔
├── requirements.txt        # Python 依賴
└── README.md               # 本文件
```

---

## 📜 授權

本專案中使用的模型各有其授權條款：
- **Qwen3-ASR**：請參閱 [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
- **Breeze-ASR-25**：請參閱 [MediaTek-Research/Breeze-ASR-25](https://huggingface.co/MediaTek-Research/Breeze-ASR-25)
