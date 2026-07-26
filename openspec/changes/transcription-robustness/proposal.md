# 轉錄穩健性修復（transcription-robustness）

## Why（依據）

2026-07-26 雙模型對抗式審查（Fable 6 視角 + GPT-5.6 xhigh）加實機驗證，
證實一條會**默默污染逐字稿**的故障鏈，以及數個資源保護缺口：

1. **200 秒硬牆（實測證實）**：FireRed 位置編碼上限 5000 frames（25 frames/秒
   → 200 秒）。密集語音階梯實測：180s 正常（233 字）、210s 起 0.3 秒內回
   **空字串 + HTTP 200**。sidecar 日誌可見被掛載 runtime 吞掉的
   `RuntimeError: The size of tensor a (7500) must match tensor b (1251)`。
2. **語者段落無長度上限**：`_merge_adjacent_same_speaker` 的 20 秒上限只擋
   「合併」，不拆 pyannote 原生的超長單段；語者路徑完全沒有二次保護。
   單人連續講超過 200 秒 → 該段整段變成「[低音量，無法辨識]」，無任何錯誤。
3. **時長無上限**：下載前只驗壓縮後位元組數（自架 2GB）；解碼是整檔進
   RAM（16k 單聲道 PCM 每小時約 115MB、44.1k 立體聲中繼檔每小時約 635MB），
   超長檔會壓垮 WSL2 記憶體。時長在 `_probe_duration_sec` 已經算出來，
   只差沒拿來當關卡。
4. **災難門檻算術洞**：`(orig_cov - mix_cov) > 30.0` 是絕對值門檻，
   短檔整段被 Demucs 錯殺時（如 20 秒小聲檔）永遠不觸發回退；
   混音 VAD 全空時 `retry_wav`（原音）在手上卻從未使用，誤報「未偵測到語音」。

## What Changes（行為變更）

- **transcription**：轉檔改 ffmpeg 串流（RAM 峰值與檔長脫鉤;整檔載入
  實測 4 小時檔在 7.6GB WSL2 被 OOM 擊殺）;語者段落送辨識前強制長度上限（沿用
  `vad_max_segment_duration_sec`，超長段均分拆分、繼承語者）；
  災難門檻改用「絕對值與比例取小」；混音 VAD 全空且有原音時無條件回退原音。
- **sidecar**：空結果列表視為基礎設施故障回 503，不再偽裝成「無語音」的
  HTTP 200 空字串。合法靜音（有結果、文字為空）維持 200。
- **telegram-bot**：新增音檔時長上限 4 小時（14400 秒，可由
  `MAX_AUDIO_DURATION_SEC` 覆蓋）；超限在進入轉錄佇列前即拒絕並明確告知。

## Non-goals

- 不動 `envs/` 裡的 FireRed 第三方程式碼（生產依賴、不在版控；
  吞例外問題由 sidecar 層的 503 防線攔截）。
- 不提高 `pe_maxlen`／不重訓模型；實測顯示 180 秒時品質已在退化，
  正解是切短段落，不是加大位置表。
- 不做靜音感知的智慧拆分（均分已滿足需求；見 design.md 決策 D1）。
- CLI 模式不設時長上限（本機自用、刻意行為）。

## Impact

- 影響程式：`src/diarization.py`、`src/transcriber.py`、`src/config.py`、
  `src/telegram_bot.py`、`sidecar/firered_server.py`、對應測試。
- 行為對使用者的變化：超長單人段落從「默默變低音量標記」變成正常轉錄；
  基礎設施故障從「假成功」變成明確錯誤訊息；超過 4 小時的檔案被立即拒絕。
- 同批次另修 8 條純缺陷（正確行為無爭議，不進 spec，直接 TDD）：
  詳見 tasks.md 批次一。
