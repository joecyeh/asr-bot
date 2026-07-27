# 實作清單（transcription-robustness）

規則:每項先寫測試看它紅、再實作到綠（TDD）。批次二對應 spec 差異;
批次一為純缺陷修復,正確行為無爭議,不進 spec。

## 批次二:spec 對應項（故障鏈根治）

- [x] 2.1 語者段落長度上限（specs/transcription D1）
  - [x] 紅:單段 600s → 30 段 × 20s、繼承語者、時間連續;21s → 2×10.5s;
        8s/19.9s 原樣通過
  - [x] 綠:`src/diarization.py` 拆分實作（`run_diarization` 回傳前）
- [x] 2.2 語者合併參數接上 config（同檔順修,批次一 #8）
  - [x] 紅:`VAD_MERGE_GAP_SEC=0.35` 時合併用 0.35 而非預設 0.6
  - [x] 綠:把 config 值傳入 `_merge_adjacent_same_speaker`
- [x] 2.3 sidecar 空結果 → 503（specs/sidecar D3）
  - [x] 紅:`res == []` → 503 + error JSON;`[{"text": ""}]` → 200
  - [x] 綠:`sidecar/firered_server.py` transcribe 端點
- [x] 2.4 災難門檻比例化（specs/transcription D4-1）
  - [x] 紅:orig 20s/mix 0s → 災難;orig 1400s/mix 1380s → 通過
  - [x] 綠:`_separation_catastrophic` 公式
- [x] 2.5 混音 VAD 全空回退原音（specs/transcription D4-2）
  - [x] 紅:mix VAD 空 + retry_wav 有語音 → 用原音出稿;兩邊都空 → 空結果
  - [x] 綠:`_transcribe_with_vad` 開頭回退分支
- [x] 2.6 時長上限 4 小時（specs/telegram-bot D2）
  - [x] 紅:config 預設 14400/覆蓋/非正數報錯;5 小時檔被拒且訊息含上限;
        None 放行
  - [x] 綠:`src/config.py` + `src/telegram_bot.py`
- [x] 2.7 轉檔改 ffmpeg 串流（specs/transcription D5,2026-07-26 實測後追加）
  - [x] 紅:4 小時檔轉檔被 OOM 擊殺（實測 exit 137,峰值 4.8GB）
  - [x] 綠:convert_to_wav / convert_to_wav_hq 直呼 ffmpeg 串流;
        格式等價測試 + 4 小時重測峰值常數級

## 批次一:純缺陷（TDD,無 spec）

- [x] 1.1 「無法辨識」標記在 `enable_timestamps=false` 時仍出現在純文字輸出
- [x] 1.2 語者路徑遵守 `enable_timestamps`（false 時不印時間區間）
- [x] 1.3 三個 handler 入口先做 None/授權守衛（channel_post 不炸）
- [x] 1.4 「處理中」訊息移入 try + `create_bot` 註冊全域 error handler
- [x] 1.5 `_terminate_proc` 第二次逾時:記 error log（含 PID）,不靜默
- [x] 1.6 sidecar GPU OOM 退 CPU:先離開 except、`gc.collect()` +
      `empty_cache()` 再載 CPU 模型,並印明確警告
- [x] 1.7 CLI 暫存檔命名改為清理樣式可涵蓋（或啟動清理涵蓋輸出目錄）
- [x] 1.8 （併入 2.2）
- [x] 1.9 假整合測試處置:`test_30s.py`/`test_transcribe.py` 改為
      pytest 整合測試(音檔路徑走環境變數、無檔案時 skip、斷言文字非空
      與時間戳單調)

## 收尾

- [x] 全部測試綠 + 既有 47 測試不退步
- [x] 實機驗證:210s 密集語音 CLI 全流程(worktree 程式碼,語者標籤開啟)→
      23 段全 ≤17.6s、1747 字、0 個低音量標記;合併部署後對生產 sidecar
      直測:60s → 200 有字、210s → 0.7s 內 503(重試後)、健康檢查無恙。
      Telegram 上傳路徑與 CLI 共用同一 transcribe_file 管線,留日常使用
      自然驗證
- [x] 5 小時檔拒絕:單元測試涵蓋(訊息含實際時長與上限);Telegram 實傳
      留日常使用驗證
- [x] openspec archive(合併後歸檔 change)

## 批次三:對抗審查修復(2026-07-27,Fable 4 視角×3 反駁者 + codex xhigh 交叉)

- [x] 3.1 _split_overlong 對 max_duration_sec<=0 加無上限守衛(除以零回歸,雙方命中)
- [x] 3.2 _ffmpeg_convert 補 timeout 3600s(掛住的 ffmpeg 不再永久佔轉錄鎖)
- [x] 3.3 轉檔清理改 except BaseException(Ctrl-C 不留部分寫入大檔)
- [x] 3.4 sidecar 空結果先清快取重試一次再 503(暫態 decode OOM 自癒,雙方命中;
      spec/design 同步)
- [x] 3.5 CLI 原子寫入移入 .asr_bot_tmp 專屬子目錄,清理以目錄為所有權邊界
      (不再可能誤刪使用者同前綴檔案)
- [x] 3.6 requirements.txt 移除孤兒依賴 pydub
- [x] 3.7 整合測試斷言改「剝掉標記後仍須有實質文字」+ import 常數(全滅輸出可抓)
- [x] 3.8 sidecar 測試 fixture 還原 sys.path 並清 fireredasr2 stub 模組
