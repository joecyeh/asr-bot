# 🎙️ ASR Bot — 語音轉文字工具

[![lang-en](https://img.shields.io/badge/lang-en-lightgrey.svg)](README.md) [![lang-zh--TW](https://img.shields.io/badge/lang-zh--TW-red.svg)](README.zh-TW.md)

針對台灣國語日常對話自架的語音轉文字工具，特別處理人聲偏小、背景吵雜與長錄音情境。整合 **FireRedASR2-AED**、可選的 **Demucs 人聲增強**、**Silero VAD**，以及可選的 **pyannote community-1** 語者標籤，支援 CLI 與 Telegram Bot。

> 先前的多引擎版本保留於 git tag **`multi-engine-final`**。

---

## ✨ 特色

- **FireRedASR2-AED 轉錄**：[上游專案](https://github.com/FireRedTeam/FireRedASR2S)在公開華語及中文方言／口音基準上報告了領先結果；輸出再經 OpenCC `s2twp` 轉為台灣正體中文
- **獨立 Sidecar**：已測試的 FireRed 環境使用 Python 3.11 與 torch 2.7.1，主程式則使用 Python 3.10 與 torch 2.6.0；Bot 透過 localhost HTTP 呼叫模型
- **人聲增強（可選）**：Demucs 估計 vocal stem，再與原音混合，以降低人聲分離造成的失真；預設為 80% vocals + 20% original
- **語者標籤（可選）**：使用 pyannote community-1 exclusive diarization 協助語者段落與轉錄片段對齊，並自動合併相鄰的同語者微段
- **MOSS-Transcribe-Diarize 引擎（可選）**：[OpenMOSS 的 0.9B 模型](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)一次推論同時輸出轉錄、語者標籤與時間戳；長錄音在靜音處切成重疊的視窗，跨視窗的語者編號保持一致，`/stop` 不必等整窗跑完，會在下一個取消檢查點中斷（`hf` 每個 token、`fast` 每 16 個 token）
- **Modal 雲端轉錄（可選）**：`ASR_ENGINE=modal` 時同一條 MOSS 管線整檔交給 Modal 雲端 GPU（L40S 優先，排不到自動改用 A100、A10）執行，本機不佔顯卡；有總時限、取消與殘檔清理，見[下方章節](#modal-雲端轉錄可選)
- **VAD 前處理**：Silero VAD 依靜音切段，門檻可調，過長語音會優先在靜音附近切開
- **穩健性**：重複幻覺過濾、以原音或正規化音訊重試、無法辨識段落明確標記，以及依生命週期清除暫存檔
- **Telegram Bot**：可選自架 Bot API、使用者白名單、FIFO 轉錄佇列、`/status` GPU／RAM 狀態，以及附音檔時長與處理時間的 `.txt` 逐字稿

---

## 📊 引擎快照

2026 年 9 月以本 repository 現行的引擎重新量測：3 小時 21 分的私人台灣國語錄音
（三段、兩位語者）。FireRed 與 Breeze 透過 bot 自己的引擎程式吃同一批 2,041 個
Silero VAD 段落；MOSS 以自己的 600 秒切窗整檔轉錄。RTX 4060 8GB、WSL2、人聲增強
關閉，模型載入與一段暖機不計時。

| 引擎 | ASR 耗時 | RTF ↓ | 輸出 | GPU 記憶體峰值 |
|------|---------:|----:|-----:|----------------:|
| **FireRedASR2-AED**（sidecar，逐段一個請求） | **9:43** | **0.048** | **90.5% 段落有輸出** | **2.69 GB** |
| Breeze-ASR-26（CTranslate2 fp16、beam 5） | 47:28 | 0.236 | 100% 段落有輸出 | 4.36 GB |
| MOSS-Transcribe-Diarize（600 秒視窗、`fast` 解碼） | 29:17 † | 0.146 † | 4,855 個帶語者段落 | 6.02 GB |

† 已扣除某一個視窗停擺 30 分鐘：整卡用量碰到上限時 WSL2 把顯存溢到系統記憶體而不是
報 CUDA OOM，直到請求逾時、重試 115 秒完成；實際牆鐘時間 59:23。sidecar 現在會限制
配置器上限（`MOSS_VRAM_MARGIN_MIB`），讓這種情況變成乾淨的 OOM 與視窗減半重試，見
[docs/performance-notes.md](docs/performance-notes.md)。

FireRed 仍是預設引擎：2026 年 7 月的抽樣並排檢視中，它在小聲或模糊段落的中文結果最
合理、明顯幻覺最少，成本也最低。要一次拿到語者標籤與時間戳、且不在意速度與 VRAM 時
選 MOSS。本測試使用私人資料、沒有人工標準逐字稿，未計算 CER／WER，也無法由此
repository 獨立重現；「有輸出的段落比例」不是準確率。工具為
[`scripts/benchmark_engines.py`](scripts/README.md)。

---

## 🔄 處理流程

```mermaid
flowchart TD
    Audio(["音訊檔案（m4a/mp3/ogg/...）"]) --> Wav["轉換為 WAV"]
    Wav --> CheckSep{"啟用人聲增強？"}
    CheckSep -- "是" --> Demucs["Demucs：預設 80% vocals + 20% original"]
    CheckSep -- "否" --> CheckSelf
    Demucs --> CheckSelf{"引擎自帶語者分離？（MOSS）"}

    CheckSelf -- "是" --> Moss["依 VAD 靜音切窗（≤MOSS_WINDOW_SEC，重疊 30 秒）"]
    Moss --> OutDia

    CheckSelf -- "否" --> CheckDia{"啟用語者標籤？"}
    CheckDia -- "是" --> Dia["pyannote community-1 exclusive diarization"]
    Dia --> Merge["合併相鄰同語者段落（間隔 ≤0.35s、總長 ≤20s）"]
    Merge --> DiaASR["逐一轉錄語者段落"]
    DiaASR --> OutDia(["[Speaker N] [MM:SS - MM:SS] 文字"])

    CheckDia -- "否" --> CheckVAD{"啟用 VAD？"}
    CheckVAD -- "是" --> Vad["Silero VAD 切段"]
    Vad --> VadASR["逐一轉錄語音段落"]
    VadASR --> OutNormal(["[MM:SS - MM:SS] 文字"])
    CheckVAD -- "否" --> Direct["整段 WAV 直接轉錄"]
    Direct --> OutDirect(["純文字或含時間戳文字"])

    DiaASR -.-> Retry["空白或重複結果：重試；仍無法辨識則標記 [低音量，無法辨識]"]
    VadASR -.-> Retry
```

---

## 📋 系統需求

目前實際測試的部署環境為 **WSL2、Ubuntu 24.04 與 NVIDIA GPU**。下方使用主機掛載的 Docker 設定也是針對這套環境設計。

- `uv`、Git 與 FFmpeg
- **主環境**：Python 3.10、torch 2.6.0 + CUDA 12.4
- **FireRed sidecar**：Python 3.11、torch 2.7.1 + CUDA 12.6
- **語者分離／人聲增強環境**：Python 3.11、torch 2.8.0 + CUDA 12.6、pyannote.audio 4.0.7、Demucs 4.1.0
- **MOSS sidecar（可選）**：Python 3.12、torch 2.8.0 + CUDA 12.6、transformers 5.16.1；可選裝預編譯的 flash-attn 2.8.3
- 建議 NVIDIA GPU 至少 8GB VRAM；CPU 可回退執行，但速度會慢很多
- 安裝三個核心環境與模型權重約需 25GB 可用空間（可選的 MOSS 環境與權重另需約 5GB）

在 WSL2 中，請將 repository、虛擬環境、模型權重及 Telegram API 資料放在 ext4 檔案系統，不要放在 `/mnt/*`。

---

## 🚀 快速開始

以下指令都從 repository 根目錄執行。

### 0. 系統工具

```bash
sudo apt update
sudo apt install -y ca-certificates curl ffmpeg git
curl -LsSf https://astral.sh/uv/install.sh | sh
```

若安裝後找不到 `uv`，請重新開啟 shell。

### 1. 主環境

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python \
    torch==2.6.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/bin/python -r requirements.txt
```

### 2. FireRed sidecar 環境

下方 commit 是本專案實際測試的版本。固定 commit 可避免上游內部 API 或依賴檔更新後造成無預警的不相容。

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

### 3. 語者分離／人聲增強環境（可選）

首次使用前，請先接受
[`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1)
的使用條件，並建立 Hugging Face access token。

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

TorchCodec 是 pyannote 的相依套件，但本專案會將已解碼的 waveform 直接
傳入 pyannote，執行時不會使用 TorchCodec；安裝 CPU wheel 可避免帶入不需要的
CUDA 視訊解碼函式庫。

### 4. MOSS sidecar 環境（可選）

[MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)
需要 Python 3.12 與 transformers 5.x，故跑在獨立環境。sidecar 以
`trust_remote_code` 直接從權重目錄載入模型，不需安裝上游 Python 套件。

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

flash-attn 為可選。WSL2 通常沒有 `nvcc` 無法自行編譯，但
[官方 release 頁面](https://github.com/Dao-AILab/flash-attention/releases)
提供 Linux 預編譯 wheel；挑 torch 2.8／CUDA 12／Python 3.12／`cxx11abiTRUE`
那一顆：

```bash
uv pip install --python envs/venv_moss/bin/python \
    https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
```

RTX 4060 實測 FA2 的解碼速度比 `sdpa` 慢 20-30%、VRAM 峰值相同
（5 分鐘窗 36 vs 50 token/s；20 分鐘窗 22 vs 27），因此 `MOSS_ATTN`
預設為 `sdpa`，FA2 需自行開啟。

不過預設的解碼路徑會用到 flash-attn。`MOSS_DECODE` 決定 sidecar 怎麼產生 token：

| 值 | 做什麼 | 什麼時候用 |
|---|---|---|
| `fast`（預設） | 自寫解碼迴圈：flash-attn 的 KV cache kernel 加 CUDA graph。600 秒視窗生成約 2 倍快（RTX 4060 上 10 分鐘檔端到端 264 秒→128 秒）。需要 CUDA 與 flash-attn，缺任一者自動退回 `hf`。輸出與 `hf` 約 99% 相同，差異是近乎平手的用字；同一輸入跨行程可能有極少量差異。 | 日常使用 |
| `hf` | 純 `transformers` `generate()`。輸出位元固定可重現，速度約慢一倍。 | 要對照結果、懷疑 `fast` 輸出異常、或想省 VRAM |

MOSS sidecar 在多檔之間常駐。開啟 Demucs 人聲增強時，它只丟掉預配置的 cache
與編譯結果（權重留在 GPU）而不結束行程，第二檔起省掉重啟行程與重新載入模型。

本專案的 MOSS 用法：整檔依 Silero VAD 的靜音切成不超過 `MOSS_WINDOW_SEC`
（預設 600 秒；VRAM 峰值約 3GB，1200 秒約 4.6GB）的視窗。相鄰視窗重疊
30 秒，各視窗的 `[S01]`／`[S02]` 依時間重疊對回全域的 `Speaker N`；
若某位語者整整 30 秒重疊區都沒說話，下一個視窗會給他新的編號。視窗推論
CUDA OOM 時自動減半重試。選用此引擎時不論 `ENABLE_SPEAKER_LABELS`
一律輸出語者標籤；輸出同 FireRed 經 OpenCC `s2twp` 轉台灣正體。

### 5. 設定

```bash
cp .env.example .env
```

若依照上方目錄結構安裝，預設路徑不需修改。請依需求編輯 `.env`：

- Bot 模式需設定 `TELEGRAM_BOT_TOKEN`。
- 公開部署前應設定 `TELEGRAM_ALLOWED_USER_IDS`；留空代表任何找到 Bot 的人都能使用。
- Bot 模式設定 `HF_TOKEN` 及 `ENABLE_SPEAKER_LABELS=true` 可啟用語者標籤；CLI 可直接傳入 `--speaker-labels`。
- 設定 `ENABLE_VOCAL_SEPARATION=true` 可啟用 Demucs 人聲增強。
- 設定 `ASR_ENGINE=moss` 即可在本機使用 MOSS；不需要 `HF_TOKEN`。Telegram 上的 `/model moss` 走的是 Modal（見下方章節）。
- `MOSS_DECODE=fast|hf` 選 MOSS 解碼路徑（見第 4 節）；`MOSS_WINDOW_SEC`、`MOSS_ATTN`、`MOSS_VRAM_MARGIN_MIB`（配置器上限，讓 WSL2 顯存用完時乾淨 OOM 縮窗而不是停擺）的說明在 `.env.example`。

### 6. 使用

```bash
# CLI：轉錄音檔
.venv/bin/python main.py -i 會議錄音.m4a -o 逐字稿.txt

# CLI：啟用語者標籤
.venv/bin/python main.py -i 會議錄音.m4a -s

# 在主機執行 Telegram Bot
.venv/bin/python main.py --bot
```

### 7. WSL2／Linux Docker 部署

這份 Compose 設定會掛載主機上的虛擬環境與模型權重，不是完全自包含、可攜式的映像。請先完成步驟 1～5，再於 `.env` 設定 `TELEGRAM_API_ID`、`TELEGRAM_API_HASH` 與 `TELEGRAM_LOCAL_DIR`，並事先在 WSL ext4 檔案系統建立 `TELEGRAM_LOCAL_DIR`。

```bash
docker compose up -d --build
docker compose logs -f asr-bot
```

請勿使用同一個 token 同時執行 Docker Bot 與主機 Bot，否則兩個 polling loop 會互搶更新。

**CLI 參數：**

| 參數 | 縮寫 | 說明 |
|------|------|------|
| `--input` | `-i` | 輸入音訊檔案路徑 |
| `--output` | `-o` | 輸出逐字稿路徑；省略則輸出至終端 |
| `--speaker-labels` | `-s` | 啟用語者標籤 |
| `--bot` | `-b` | 啟動 Telegram Bot 模式 |

**Bot 指令：**

| 指令 | 說明 |
|------|------|
| `/start` | 歡迎訊息與功能簡介 |
| `/help` | 使用說明 |
| `/status` | 目前檔案、佇列、模型，以及跑轉錄那台電腦的 GPU 與 RAM |
| `/model` | 查看或切換 ASR 引擎（按鈕，或 `/model firered\|breeze\|moss`；moss 在 Modal 上跑） |
| `/stop` | 停止轉錄（按鈕，或 `/stop all` 停止全部） |

### 自架 Telegram Bot API

雲端 Bot API 的 `getFile` 下載上限為 20MB。Telegram local Bot API server 不限制下載大小；本專案另外設定 2000MB 的輸入安全上限。詳見 [Telegram 官方 local Bot API 說明](https://core.telegram.org/bots/api#using-a-local-bot-api-server)。

到 [my.telegram.org](https://my.telegram.org) 取得 `api_id` 與 `api_hash`，填入 `.env` 後再啟動 Compose。若只需啟動 API server：

```bash
docker compose up -d telegram-bot-api
```

從雲端 API 切換至 local server 前，需依官方文件呼叫 `logOut`。切回雲端 API 後，需等待 10 分鐘才能重新登入。

### Modal 雲端轉錄（可選）

`ASR_ENGINE=modal` 時 bot 照常收檔，但把原始音檔上傳到 [Modal](https://modal.com)
的雲端 GPU 跑完整條 MOSS 管線（轉檔、Demucs、VAD、MOSS），本機只負責上傳、等結果
與排版，不佔顯卡。前處理與 VAD 參數（`ENABLE_VOCAL_SEPARATION`、`VAD_*` 等）每件
工作都從本機 `.env` 送過去，兩邊不會各用各的設定。

需要 Modal 帳號，且帳號要綁付款方式才能用 GPU。

```bash
# 1. 本機：裝 modal 並登入（會開瀏覽器）
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/modal setup

# 2. 建映像並部署（首次建映像約數十分鐘），再下載權重到 Volume（一次性）
.venv/bin/modal deploy modal_app.py
.venv/bin/modal run modal_app.py::download_weights
```

docker 容器沒有掛 `~/.modal.toml`，容器內的 bot 要在 `.env` 設 `MODAL_TOKEN_ID` 與
`MODAL_TOKEN_SECRET`（可從主機 `~/.modal.toml` 的 `token_id`／`token_secret` 複製），
再設 `ASR_ENGINE=modal` 並 `docker compose restart asr-bot`。Telegram 的 MOSS 按鈕與
`/model moss` 都走 Modal；本機 MOSS 只能由 `.env` 的 `ASR_ENGINE=moss` 啟用。

- **GPU**：依序備援 L40S → A100-40GB → A10，前一種排不到就自動用下一種；同時最多
  5 個容器。實際拿到的型號記在 bot 日誌。
- **時限與費用**：每件工作有本機總時限 max(20 分鐘, 音檔長度 × 0.5)，含排隊與崩潰
  重試，到期會取消雲端工作。閒置 2 分鐘後容器縮到零；這 2 分鐘的等待也照 GPU 計費。/stop、關機與 CLI 的
  Ctrl-C 都會終止雲端工作。
- **進度**：處理中訊息是一份步驟清單（上傳、啟動 GPU、轉檔、人聲分離、語音辨識），完成的步驟打勾並
  標出耗時，語音辨識附段數進度條；完成後換成摘要（音檔長度、處理時間與倍速、字數、語者數）。
  使用者看到的訊息不提 Modal 或雲端，模型一律顯示為 moss。
- **/status**：只顯示正在跑轉錄的那台電腦，也就是 Modal 的容器，不放 bot 主機的硬體。轉錄中顯示
  GPU 型號、VRAM、使用率與溫度，以及容器的 RAM（已用量對配置的 16 GB；容器每 15 秒更新一次，
  附「N 秒前更新」）。剛送出還沒開好顯示「啟動中」；閒置時依容器是否還在，顯示
  「待命中（閒置 2 分鐘後自動關機）」或「未開機（不計費）」；切換模型載入中或切換失敗時顯示「未就緒」；這些狀態都不顯示 RAM。
- **清理**：上傳檔在工作結束時刪除；bot 中途被殺留下的殘檔，由啟動時與每日清理掃掉
  超過 24 小時的。

---

## 🧪 開發

```bash
.venv/bin/python -m pytest -q      # 單元測試；純 CPU，不需 GPU 或權重
```

測試以假件取代 sidecar 與 Telegram API，幾秒內跑完；同一套測試在 GitHub Actions
上每次 push／PR 都會跑。GPU 相關行為（解碼速度、VRAM、多檔常駐）由
[`scripts/`](scripts/README.md) 的工具量測，結果整理在
[`docs/performance-notes.md`](docs/performance-notes.md)。

---

## 📁 專案結構

```text
.
├── main.py                     # CLI／Bot 入口
├── modal_app.py                # Modal 雲端轉錄的映像、Volume 與 GPU function
├── sidecar/
│   ├── firered_server.py       # FireRed 常駐 HTTP server
│   ├── moss_server.py          # MOSS-Transcribe-Diarize 常駐 HTTP server
│   ├── diar_runner.py          # pyannote community-1 語者分離
│   └── vocal_separate.py       # Demucs 人聲增強
├── src/
│   ├── asr_base.py             # ASR 模型介面
│   ├── asr_model.py            # 引擎載入
│   ├── sidecar_client.py       # sidecar 共用生命週期（啟動／健康檢查／重啟）
│   ├── firered_model.py        # FireRed sidecar client
│   ├── breeze_model.py         # Breeze-ASR-26 CT2（faster-whisper）
│   ├── moss_model.py           # MOSS sidecar client：切窗＋跨窗語者對位
│   ├── modal_remote.py         # ASR_ENGINE=modal：上傳、提交、輪詢、取消、清理
│   ├── remote_pipeline.py      # Modal 容器內執行的轉錄本體
│   ├── remote_contract.py      # 本機與雲端共用的名稱與資料格式
│   ├── diarization.py          # 語者標籤封裝與段落合併
│   ├── vad.py                  # Silero VAD
│   ├── audio_utils.py          # 轉檔、人聲增強與暫存清理
│   ├── transcriber.py          # 統一轉錄流程
│   ├── config.py               # 設定載入與驗證
│   ├── logger.py               # 日誌
│   └── telegram_bot.py         # Telegram Bot
├── tests/                      # pytest 單元測試（純 CPU，不需模型權重）
├── scripts/                    # 基準測試工具（見 scripts/README.md）
├── docs/
│   ├── performance-notes.md    # 時間花在哪、改了什麼、沒採用什麼
│   └── research/               # 前處理與模型選型研究
├── .github/workflows/ci.yml    # push／PR 自動跑單元測試
├── Dockerfile                  # WSL2／Linux 薄運行時映像
├── docker-compose.yml          # Local Telegram API + ASR Bot
└── requirements.txt            # 主環境依賴
```

不在版控內：`envs/`（獨立 Python 環境與模型權重）、`data/`（你的錄音、逐字稿與
基準輸出）與 `.env`。`.gitignore` 另外排除所有音訊格式與 `逐字稿*.txt`，避免
私人錄音被誤 commit。

---

## 📜 授權

- **本專案程式碼**：MIT（見 [LICENSE](LICENSE)）
- **FireRedASR2-AED**：Apache 2.0（[模型頁面](https://huggingface.co/FireRedTeam/FireRedASR2-AED)）
- **MOSS-Transcribe-Diarize**：Apache 2.0（[模型頁面](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)）
- **pyannote/speaker-diarization-community-1**：CC-BY-4.0（[模型頁面](https://huggingface.co/pyannote/speaker-diarization-community-1)，需接受使用條件）
- **Demucs**：MIT（[專案頁面](https://github.com/facebookresearch/demucs)）
