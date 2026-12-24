# ASR Bot — 語音轉文字工具

[![lang-en](https://img.shields.io/badge/lang-en-lightgrey.svg)](README.md) [![lang-zh--TW](https://img.shields.io/badge/lang-zh--TW-red.svg)](README.zh-TW.md)

針對台灣國語日常對話自架的語音轉文字工具，特別處理人聲偏小、背景吵雜與長錄音情境。每個檔案都由 **MOSS-Transcribe-Diarize** 轉錄，一次同時產生文字與說話者；前面可以加 **Demucs 人聲增強**，並用 **Silero VAD** 找出語音。模型跑在哪個 GPU 由你選：[Modal](https://modal.com) 的雲端 GPU，或你電腦裡的 NVIDIA 顯示卡。不論哪一種，Telegram Bot 或命令列都跑在你自己的電腦上：收音檔或影片（影片先在本機抽出音軌）、追蹤進度、整理逐字稿。

這個專案還有一個用途。只要我對[怎麼和 AI 協作開發](#開發方式)有新點子，就會在這裡試。

## 雲端 GPU 與本機 GPU

跑模型需要 GPU，來源有兩種，用 `.env` 的 `ASR_ENGINE` 選：

- **雲端 GPU**（`ASR_ENGINE=modal`，預設）：向 [Modal](https://modal.com) 租用，用多少時間付多少錢，自己的電腦不需要顯示卡。GPU 端部署到你自己的 Modal 帳號，費用由 Modal 直接向你收取；每個錄音都會上傳到那裡轉錄。
- **本機 GPU**（`ASR_ENGINE=local`）：模型跑在你電腦裡的 NVIDIA 顯示卡上，沒有雲端費用，錄音也不會為了轉錄而上傳。但顯示卡的記憶體要夠（實際跑過最小的是 8 GB），而且 bot 開著的期間這些記憶體會一直被佔用。

兩種模式跑的是同一套流程，產生的逐字稿格式也相同。兩者不會互相頂替：選定的那一種起不來時，程式會報錯停下，不會悄悄改用另一種，也就不會在你不知情下開始付 GPU 費用。安裝方式見[快速開始](#快速開始)，兩種模式只有步驟 2 不同。

> **從舊版升級**（git tag [`multi-engine-final`](https://github.com/joecyeh/asr-bot/tree/multi-engine-final)，只留作參考、已停止更新）：把 `.env` 的 `ASR_ENGINE` 改成 `modal` 或 `local`。舊的引擎名稱（`firered`、`breeze`、`moss`）現在會讓 bot 啟動即報錯。如果還留著舊版的 `envs/`，執行安裝腳本前先刪掉 `envs/venv_moss` 與 `envs/venv_diar`：腳本遇到已經存在的環境會保留、不重建。

---

## 特色

- **MOSS-Transcribe-Diarize**：[OpenMOSS 的 0.9B 模型](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)一次產生逐字稿、語者標籤與時間戳；長錄音在靜音處切成互相重疊的視窗，整份檔案的語者編號保持一致，輸出以 OpenCC `s2twp` 轉成台灣正體
- **雲端 GPU 或自己的顯示卡**：在 Modal 上，容器優先用 L40S，排不到依序改用 A100-40GB、A10，有總時限、取消與殘檔清理，見[在 Modal 上執行](#在-modal-上執行)；用本機的 NVIDIA 顯示卡時，同一套流程直接跑在 bot 旁邊，見[在本機 GPU 上執行](#在本機-gpu-上執行)
- **人聲增強（可選）**：Demucs 估計 vocal stem，再與原音混合，以降低人聲分離造成的失真；預設為 80% vocals + 20% original
- **VAD 前處理**：Silero VAD 只跑一次，MOSS 依其中的靜音切窗
- **穩健性**：重複幻覺過濾、人聲增強把大部分語音濾掉時改用原音、視窗 GPU 記憶體不足時減半重試，以及依生命週期清除暫存檔
- **Telegram Bot**：收音檔或影片（含 iPhone .mov）、可選自架 Bot API、使用者白名單、介面可切換繁體中文與英文（每個人各自選）、FIFO 轉錄佇列、逐步顯示的進度清單、`/status` 顯示目前步驟與負責轉錄的 GPU 狀態，以及附音檔時長與處理時間的 `.txt` 逐字稿

---

## 引擎比較（歷史）

2026 年 9 月以當時 repository 內的引擎量測（現為 tag `multi-engine-final`）：3 小時 21 分的私人台灣國語錄音
（三段、兩位語者）。FireRed 與 Breeze 透過 bot 自己的引擎程式吃同一批 2,041 個
Silero VAD 段落；MOSS 以自己的 600 秒切窗整檔轉錄。RTX 4060 8GB、WSL2、人聲增強
關閉，模型載入與一段暖機不計時。

| 引擎 | ASR 耗時 | RTF ↓ | 輸出 | GPU 記憶體峰值 |
|------|---------:|----:|-----:|----------------:|
| **FireRedASR2-AED**（sidecar，逐段一個請求） | **9:43** | **0.048** | **90.5% 段落有輸出** | **2.69 GB** |
| Breeze-ASR-26（CTranslate2 fp16、beam 5） | 47:28 | 0.236 | 100% 段落有輸出 | 4.36 GB |
| MOSS-Transcribe-Diarize（600 秒視窗、`fast` 解碼） | 29:17 † | 0.146 † | 4,855 個帶語者段落 | 6.02 GB |

† 已扣除某一個視窗停擺 30 分鐘：WSL2 把顯存溢到系統記憶體而不是報 CUDA OOM；實際牆鐘
時間 59:23。sidecar 現在會限制配置器上限，讓這種情況變成乾淨的 OOM 與視窗減半重試。

2026 年 7 月的抽樣並排檢視中，FireRed 在小聲或模糊段落的中文結果最合理、明顯幻覺最少，
成本也最低，但不分說話者；MOSS 分說話者分得好，文字卻有時會整段漏掉。在 FireRed 上加
pyannote 語者標籤的效果不好，Breeze-ASR-26 則慢、也沒有公開的華語數字。本測試使用私人資料、
沒有人工標準逐字稿，未計算 CER／WER，也無法由此 repository 獨立重現；「有輸出的段落比例」
不是準確率。量測工具 `scripts/benchmark_engines.py` 也在同一個 tag。

---

## 處理流程

兩種模式的步驟相同。`modal` 模式下這些步驟在 GPU 容器內執行，bot 只上傳檔案並輪詢進度；`local` 模式下則在 bot 所在的這台電腦上執行。影片先在本機抽出一條音軌（串流複製、不重新編碼）；`modal` 模式只上傳那條音軌。

```mermaid
flowchart TD
    Audio(["音訊或影片檔案（m4a/mp3/ogg/mov/mp4/...）"]) --> Wav["轉換為 WAV"]
    Wav --> CheckSep{"啟用人聲增強？"}
    CheckSep -- "是" --> Demucs["Demucs：預設 80% vocals + 20% original"]
    CheckSep -- "否" --> Vad
    Demucs --> Vad["Silero VAD 跑一次"]
    Vad --> Moss["MOSS：依靜音切窗（≤MOSS_WINDOW_SEC，重疊 30 秒）"]
    Moss --> Out(["[Speaker N] [MM:SS - MM:SS] 文字"])
```

若人聲增強後的語音比原音少很多，改用原音。

MOSS 把整檔切成不超過 `MOSS_WINDOW_SEC`（預設 600 秒）的視窗。相鄰視窗重疊 30 秒，
各視窗的 `[S01]`／`[S02]` 依時間重疊對回全域的 `Speaker N`；若某位語者整整 30 秒重疊區
都沒說話，下一個視窗會給他新的編號。視窗推論 CUDA OOM 時自動減半重試，不斷重複同一段話的
段落會被丟掉。MOSS 使用 `fast` 解碼（flash-attn 的 KV cache kernel 加 CUDA graph），在多檔
之間常駐；Demucs 前只丟掉 cache、權重留在 GPU 上。

---

## 系統需求

兩種模式都需要：

- Linux 或 WSL2 主機，裝有 `uv`、Git 與 FFmpeg（bot 用 `ffprobe` 讀音檔長度，bot 與 CLI 用 `ffmpeg` 抽出影片的音軌）
- **主環境**：Python 3.13，torch 裝 CPU 版（`local` 模式用它跑 VAD；`modal` 模式只有容器側模組的單元測試會用到）

雲端 GPU（`modal`）：

- 綁好付款方式的 [Modal](https://modal.com) 帳號；主機不需要 GPU

本機 GPU（`local`）：

- `nvidia-smi` 看得到的 NVIDIA 顯示卡，驅動程式 580 以上：Demucs 環境裝的是 CUDA 13 的 torch。WSL2 用的是 Windows 的
  驅動程式，不要在 WSL 裡另外安裝。實際跑過的只有 WSL2 上的 RTX 4060 8 GB
- `gcc` 與 `libc6-dev`：快速解碼需要 C 編譯器（Triton 用它編譯 kernel 的啟動程式）
- 不用 Docker 時，這個模式的轉檔也用主機的 FFmpeg。建議 FFmpeg 9.1 以上：Modal 的映像與本機 GPU 的 Docker 映像
  固定用的都是 9.1，而不同版本的 FFmpeg 解損壞音檔的結果不一樣。實際跑過的是 FFmpeg 6.1.1

在 WSL2 中，請將 repository 與 Telegram API 資料放在 ext4 檔案系統，不要放在 `/mnt/*`。

---

## 快速開始

以下指令都從 repository 根目錄執行。

### 0. 系統工具

```bash
sudo apt update
sudo apt install -y ca-certificates curl ffmpeg git
curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh
```

若安裝後找不到 `uv`，請重新開啟 shell。後面的步驟需要 uv 0.14.0 以上，從這一版才有 Python 3.13.18。

### 1. 主環境

```bash
uv venv --managed-python --python 3.13.18 .venv
uv pip install --python .venv/bin/python \
    torch==2.15.0 torchaudio==2.11.1 \
    --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt
```

torch 從 CPU 版的索引安裝，因為這個環境不跑 MOSS 與 Demucs：用本機 GPU 時，它們在步驟 2B 各有自己的環境。
其餘套件在 `requirements.txt` 都釘確切版本，只有 certifi 設最低版本。

`--managed-python` 讓 uv 使用它自己放在 `~/.local/share/uv` 的 Python，而不是主機上別處找到的。步驟 5 的
Docker 部署靠這一點：容器只掛載那個資料夾，看不到主機上其他的 Python。

### 2. GPU 端

雲端 GPU 做 2A，本機 GPU 做 2B。

#### 2A. 雲端 GPU：部署到 Modal

```bash
# 登入（會開瀏覽器）
.venv/bin/modal setup

# 建映像並部署（首次建映像約數十分鐘），再把 MOSS 與 Demucs 權重下載到 Volume（一次性）
.venv/bin/modal deploy modal_app.py
.venv/bin/modal run modal_weights.py
```

Modal 1.7 起不再用 2024.10 或更早的 Image Builder 版本建映像；本專案用 2026.10（Debian 13）建置。
部署前先確認目標環境的建置版本：看 `.venv/bin/modal environment list --json` 裡的 `image_builder_version`；
是 `null` 時沿用工作區的預設，用 `.venv/bin/modal workspace settings list` 看。

映像裡的三個環境都用 Python 3.13.18：主環境（torch 2.15.0、Silero VAD 6.3）、MOSS 環境
（torch 2.8.0、transformers 5.27.1、預編譯的 flash-attn 2.8.3.post2）與 Demucs 環境（torch 2.16.0、
Demucs 4.1.0）。轉檔用 FFmpeg 9.1 的靜態建置（FFmpeg-Builds）；映像不裝 apt 的 FFmpeg，WAV 的讀寫用
soundfile。

#### 2B. 本機 GPU：建立模型環境

```bash
sudo apt install -y gcc libc6-dev
nvidia-smi                                   # 要列得出你的顯示卡
.venv/bin/python scripts/setup_local_gpu.py
```

腳本另外用 Python 3.13.18 建兩個環境：`envs/venv_moss`（CUDA 12.6 版的 torch 2.8.0、transformers 5.27.1、
預編譯的 flash-attn 2.8.3.post2）與 `envs/venv_diar`（CUDA 13.2 版的 torch 2.16.0、Demucs 4.1.0），把固定 commit
的 MOSS 權重與 Demucs 模型下載到 `envs/`，最後確認兩個環境都用得到 CUDA。安裝的內容和 Modal 映像出自同一份定義
（`src/model_envs.py`），兩邊不會各走各的。下載到一半斷線時可以直接重跑。不需要 Modal 帳號。

### 3. 設定

```bash
cp .env.example .env
```

請依需求編輯 `.env`：

- Bot 模式需設定 `TELEGRAM_BOT_TOKEN`。
- 公開部署前應設定 `TELEGRAM_ALLOWED_USER_IDS`；留空代表任何找到 Bot 的人都能使用。
- 設定 `ENABLE_VOCAL_SEPARATION=true` 可啟用 Demucs 人聲增強。
- `ASR_ENGINE` 設成 `modal`（預設）或 `local`。
- `modal` 模式：前處理與 VAD 參數（`ENABLE_VOCAL_SEPARATION`、`VAD_*` 等）與 `MOSS_WINDOW_SEC` 每件工作都會送到 GPU 端；其他 MOSS 設定固定在 `modal_app.py` 裡。Docker 裡的 bot 要設 `MODAL_TOKEN_ID` 與 `MODAL_TOKEN_SECRET`（可從主機 `~/.modal.toml` 的 `token_id`／`token_secret` 複製）：容器沒有掛那個檔案。
- `local` 模式：所有設定都從 `.env` 讀，包含 MOSS 的各項設定；預設值與安裝腳本裝出來的位置一致。不需要 Modal 憑證。

### 4. 使用

```bash
# CLI：轉錄音檔（在 ASR_ENGINE 選的 GPU 上跑）
.venv/bin/python main.py -i 會議錄音.m4a -o 逐字稿.txt

# CLI：轉錄影片（先抽出音軌）
.venv/bin/python main.py -i 錄影.mov

# 在主機執行 Telegram Bot
.venv/bin/python main.py --bot
```

### 5. WSL2／Linux Docker 部署

這份 Compose 設定會掛載主機上的 `.venv`，不是完全自包含、可攜式的映像。請先完成步驟 1～3，再於 `.env` 設定 `TELEGRAM_API_ID`、`TELEGRAM_API_HASH` 與 `TELEGRAM_LOCAL_DIR`，並事先在 WSL ext4 檔案系統建立 `TELEGRAM_LOCAL_DIR`。

兩個容器預設以 uid／gid 1000 執行，你的不同就設定 `HOST_UID` 與 `HOST_GID`。bot 容器另外以唯讀掛載 `~/.local/share/uv`，因為 `.venv` 裡的 Python 是連到 uv 放在那裡的直譯器。

```bash
docker compose up -d --build
docker compose logs -f asr-bot
```

Docker 裡的 bot 要用本機 GPU 時，先在主機完成步驟 2B，之後每個 `docker compose` 指令都加上疊加檔：

```bash
docker compose -f docker-compose.yml -f docker-compose.local-gpu.yml up -d --build
```

疊加檔把 GPU 交給容器，改建一個多了 C 編譯器、FFmpeg 換成和 Modal 映像同一份 9.1 的映像，並且自己設定 `ASR_ENGINE=local`：用了它就是本機模式，不管 `.env` 怎麼寫。Docker 要能把 GPU 交給容器（NVIDIA Container Toolkit，或 WSL2 上 Docker Desktop 內建的 GPU 支援）。MOSS 與 Demucs 在容器裡從掛載進來的專案的 `envs/` 執行，所以三個環境都必須用 uv 管理的 Python 建立：步驟 1 加了 `--managed-python`，安裝腳本建那兩個環境時也一樣。

請勿使用同一個 token 同時執行 Docker Bot 與主機 Bot，否則兩個 polling loop 會互搶更新。

**CLI 參數：**

| 參數 | 縮寫 | 說明 |
|------|------|------|
| `--input` | `-i` | 輸入音訊或影片檔案路徑 |
| `--output` | `-o` | 輸出逐字稿路徑；省略則輸出至終端 |
| `--bot` | `-b` | 啟動 Telegram Bot 模式 |

**Bot 指令：**

| 指令 | 說明 |
|------|------|
| `/start` | 歡迎訊息與功能簡介 |
| `/help` | 使用說明 |
| `/status` | 目前檔案與步驟、佇列、模型，以及負責轉錄那台電腦的 GPU 與 RAM |
| `/stop` | 停止轉錄（按鈕，或 `/stop all` 停止全部） |
| `/language` | 切換介面語言（繁體中文、English），只改自己的 |

### 自架 Telegram Bot API

雲端 Bot API 的 `getFile` 下載上限為 20MB。Telegram local Bot API server 不限制下載大小；本專案另外設定 2000MB 的輸入安全上限。詳見 [Telegram 官方 local Bot API 說明](https://core.telegram.org/bots/api#using-a-local-bot-api-server)。

到 [my.telegram.org](https://my.telegram.org) 取得 `api_id` 與 `api_hash`，填入 `.env` 後再啟動 Compose。若只需啟動 API server：

```bash
docker compose up -d telegram-bot-api
```

從雲端 API 切換至 local server 前，需依官方文件呼叫 `logOut`。切回雲端 API 後，需等待 10 分鐘才能重新登入。

影片（以「影片」或「檔案」傳都可以）在 bot 主機先抽出音軌，所以 `modal` 模式只上傳幾 MB（58 秒、30 MB 的 iPhone 影片只上傳 1.29 MB）。自架模式直接從共用目錄的原檔抽取，不先整支複製一份；原檔在工作結束時刪除。

### 在 Modal 上執行

`ASR_ENGINE=modal` 時，bot 照常收檔，把原始音檔（影片則是抽出的音軌）上傳到 GPU 容器並輪詢結果；上面的步驟都在那裡執行。

- **GPU**：依序備援 L40S → A100-40GB → A10，前一種排不到就自動用下一種；同時最多
  5 個容器。實際拿到的型號記在 bot 日誌。
- **時限與費用**：每件工作有本機總時限 max(20 分鐘, 音檔長度 × 0.5)，含排隊與崩潰
  重試，到期會取消雲端工作。閒置 2 分鐘後容器縮到零；這 2 分鐘的等待也照 GPU 計費。/stop、
  關機，以及 CLI 的 Ctrl-C 或 `kill`（SIGTERM）都會終止雲端工作。
- **進度**：處理中訊息是一份步驟清單（上傳、啟動 GPU、轉檔、人聲分離、語音辨識）；完成的步驟
  打勾並標出耗時，語音辨識有段數進度條。容器崩潰重跑時，清單以重跑這一輪的時間重新計算。完成後
  換成摘要（音檔長度、處理時間、字數、語者數）。使用者看到的訊息不提 Modal 或雲端，模型
  顯示為 MOSS。
- **/status**：只顯示正在跑轉錄的那台電腦，也就是 Modal 的容器，不放 bot 主機的硬體。轉錄中時
  檔名的下一行是目前步驟：第一個階段回報前是「準備中」，接著是帶大小的上傳與各個步驟，語音辨識
  附段數：

  ```text
  轉錄中：voice.ogg
  步驟：語音辨識 3／8
  ```

  下方的 GPU 區塊顯示 GPU 型號、VRAM、使用率與溫度，以及容器的 RAM（已用量對配置的 16 GB；
  容器每 15 秒更新一次，附「N 秒前更新」）。剛送出還沒開好顯示「啟動中」；閒置時依容器是否還在，
  顯示「閒置中（滿 2 分鐘自動關機）」或「未開機（不計費）」；這些狀態都不顯示 RAM。
- **清理**：上傳檔在工作結束時刪除；bot 中途被殺留下的殘檔，由啟動時與每日清理掃掉
  超過 24 小時的。自架模式下，bot 在共用目錄裡自己那個資料夾的媒體子目錄（`voice`、`music`、
  `documents`、`videos`）也會掃：啟動時全部清掉，每日清理只刪超過 24 小時的檔；不碰其他 bot
  的資料夾、伺服器下載中的 `temp/` 與 binlog。

### 在本機 GPU 上執行

`ASR_ENGINE=local` 時，整套流程由 bot 或命令列自己執行：FFmpeg 與 VAD 直接跑，Demucs 是子行程，MOSS 也是
子行程、在多檔之間常駐。不會送任何東西到 Modal。

- **啟動檢查**：開始收檔之前，程式先確認 `nvidia-smi` 看得到 GPU、MOSS 的環境與權重都在，開了人聲增強時
  還要有 Demucs 的環境；錯誤訊息會指出缺哪一項、該執行哪個指令。MOSS 行程如果跑在 CPU 上，算啟動失敗。
  開了人聲增強時 MOSS 延到第一個檔案才啟動，讓 Demucs 先拿到空的顯示卡；這時最後那項檢查會讓第一個檔案
  失敗，而不是在啟動時擋下。
- **進度**：步驟清單沒有「上傳」與「啟動 GPU」，只有轉檔、人聲分離（有開才列）、語音辨識。
- **/status**：顯示這台電腦。每張 NVIDIA 顯示卡各列一段（型號、VRAM、使用率、溫度，都是當下的數字），
  之後是這台電腦的 RAM；沒有「啟動中」「閒置中」「未開機」這些狀態。
- **停止**：/stop 會結束正在跑的轉檔或人聲分離，語音辨識則在視窗中途停下。只有 VAD 是在 bot 行程裡跑的，
  要等它跑完。MOSS 行程會跟著 bot 或命令列一起結束：正常結束、按 Ctrl-C、被 `kill`（SIGTERM）停止、關掉終端機
  都算。只有被強制結束（`kill -9`）時 MOSS 會留下；下次啟動會停在錯誤訊息，裡面有它的 PID，照著手動結束即可。
- **顯示記憶體**：bot 開著的期間 MOSS 的權重一直留在顯示卡上，閒置時不會自動釋放；要拿顯示卡做別的事，
  先停掉 bot。Demucs 執行前 MOSS 會丟掉 cache，視窗記憶體不足時減半重試。在 WSL2 的 RTX 4060 8 GB 上，
  開人聲增強轉 76 分鐘的錄音花了 11 分鐘，顯示記憶體峰值 5.4 GB（2026 年 12 月量測）；關閉人聲增強轉 30 分鐘的
  錄音，峰值也一樣。
- **FFmpeg**：Docker 部署的轉檔用和 Modal 映像相同、固定版本的 FFmpeg 9.1 建置。不用 Docker 時用主機的 FFmpeg
  （建議 9.1 以上，見[系統需求](#系統需求)）。
- **檔案**：環境、權重，以及模型行程的快取（Demucs 模型、Transformers 的快取、編譯好的 kernel）都放在
  `envs/` 底下；已經設定 `TORCH_HOME`、`HF_HOME`、`TRITON_CACHE_DIR` 或 `TORCHINDUCTOR_CACHE_DIR` 的就照你的
  設定。暫存檔在工作結束時刪除，殘檔由啟動時與每日清理掃掉。

本機模式的已知限制：

- **同一時間只能有一個在轉錄。**要用命令列就先停掉 bot。兩邊都在主機上時，第二個 MOSS 會因為埠已被佔用而
  被擋下，而且 bot 啟動時會清掉命令列正在用的暫存檔。bot 在 Docker 裡、命令列在主機上時，兩邊看不到對方的埠，
  會各載入一份 MOSS、搶同一張顯示卡的記憶體。
- **只適合單人使用、可信任的電腦。**MOSS 行程聽 `127.0.0.1`（預設埠 8083），沒有任何驗證：它收檔案路徑、
  回傳逐字稿，前面沒有 bot 的白名單，同一台電腦上的其他使用者連得到。不要把這個埠對外開放。
- **沒有整體時限**：沒有費用要擋。
- **多張顯示卡**：MOSS 用第一張，`/status` 全部列出。
- **排隊超過一天的檔案**可能被每日清理刪掉，清理只看檔案時間（24 小時）。
- **安裝之後 CUDA 壞掉時**（例如驅動程式出問題），人聲分離會先用 CPU 跑完，之後才輪到 MOSS 報錯。

---

## 開發

```bash
uv pip install --python .venv/bin/python pytest==9.2.0
.venv/bin/python -m pytest -q      # 單元測試；純 CPU，不需 GPU 或權重
```

測試以假件取代 sidecar 與 Telegram API，幾秒內跑完；同一套測試在 GitHub Actions
上每次推送到 `main` 和每個 PR 都會跑。GPU 相關行為（解碼速度、VRAM、多檔常駐）由
[`scripts/`](scripts/README.md) 的工具量測。

Telegram 介面有繁體中文與英文兩份，每則訊息的兩種文字並排放在 `src/telegram_text.py`；
程式的註解、docstring 與日誌用英文。

### 開發方式

我在開發這個機器人的過程中，逐步設計出自己的 AI 開發流程。程式由 AI 撰寫。我訂定需求，
決定合併哪些改動、是否部署，以及何時部署。下圖是一般的開發流程。

```mermaid
flowchart TD
    S["Claude 撰寫規格"] --> A{{"我看過規格摘要後<br/>決定是否開始實作"}}
    A --> T["Claude 先寫會失敗的測試，<br/>再實作讓測試通過"]
    T --> C["Claude 開新對話審查"]
    T --> G["GPT 開新對話審查"]
    C --> F["審查指出的程式錯誤<br/>必須先重現才能修正"]
    G --> F
    F --> M{{"我決定是否合併"}}
    M --> D{{"我決定是否部署、何時部署"}}
```

規格中每個能自動驗證的情境，Claude 都會先確認測試失敗，再實作對應的行為。兩個審查者看不到
實作時的對話，各自檢查程式有沒有錯、測試有沒有漏掉情境。

每項改動都按適用的最高風險等級決定流程。例如，修正權限設定即使只改一行、預期行為也很明確，
仍算高風險。

| 改動類型 | 規格 | 獨立程式審查（預設） |
|---|---|---|
| 低風險（例如修改文件，或只改一兩行且預期行為明確的修正） | 不寫 | 不送審，由 Claude 自行檢查 |
| 一般（見上圖） | 撰寫 | 一輪 |
| 高風險（例如改動計費邏輯或部署設定、刪檔，或可能造成資料遺失） | 撰寫並送交獨立審查 | 兩輪 |

---

## 專案結構

```text
.
├── main.py                     # CLI／Bot 入口
├── modal_app.py                # Modal 雲端轉錄的映像、Volume 與 GPU function
├── modal_weights.py            # 一次性：把權重下載到 Modal Volume（用 modal run）
├── sidecar/
│   ├── moss_server.py          # MOSS-Transcribe-Diarize 常駐 HTTP server
│   └── vocal_separate.py       # Demucs 人聲增強
├── src/
│   ├── asr_base.py             # ASR 模型介面
│   ├── asr_model.py            # 引擎載入
│   ├── sidecar_client.py       # sidecar 共用生命週期（啟動／健康檢查／重啟）
│   ├── moss_model.py           # MOSS sidecar client：切窗＋跨窗語者對位
│   ├── model_envs.py           # MOSS 與 Demucs 環境裝什麼（Modal 映像與本機安裝共用）
│   ├── modal_remote.py         # bot 端：上傳、提交、輪詢、取消、清理
│   ├── remote_pipeline.py      # Modal 容器內執行的轉錄本體
│   ├── remote_contract.py      # 本機與雲端共用的名稱與資料格式
│   ├── vad.py                  # Silero VAD
│   ├── audio_utils.py          # 轉檔、影片音軌抽取、人聲增強與暫存清理
│   ├── transcriber.py          # 統一轉錄流程
│   ├── config.py               # 設定載入與驗證
│   ├── gpu_status.py           # /status 用的 nvidia-smi 查詢與格式化
│   ├── logger.py               # 日誌
│   ├── telegram_text.py        # bot 傳給 Telegram 使用者的文字
│   └── telegram_bot.py         # Telegram Bot
├── tests/                      # pytest 單元測試（純 CPU，不需模型權重）
├── scripts/                    # 本機 GPU 安裝腳本與基準測試工具（見 scripts/README.md）
├── .github/workflows/ci.yml    # push／PR 自動跑單元測試
├── Dockerfile                  # WSL2／Linux 薄運行時映像
├── docker-compose.yml          # Local Telegram API + ASR Bot
├── docker-compose.local-gpu.yml  # 疊加檔：Docker 裡的 bot 用本機的 NVIDIA 顯示卡
└── requirements.txt            # 主環境依賴
```

不在版控內：`envs/`（本機 GPU 模式的模型環境、權重與快取，基準測試工具也會用到）、`data/`（你的錄音、
逐字稿與基準輸出）、`user_languages.json`（每個人選的介面語言）與 `.env`。
`.gitignore` 另外排除所有音訊與影片格式與 `逐字稿*.txt`，
避免私人錄音、錄影被誤 commit。

---

## 授權

- **本專案程式碼**：MIT（見 [LICENSE](LICENSE)）
- **MOSS-Transcribe-Diarize**：Apache 2.0（[模型頁面](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)）
- **Demucs**：MIT（[專案頁面](https://github.com/facebookresearch/demucs)）

這是個人專案，依現狀分享，不承諾提供支援。
