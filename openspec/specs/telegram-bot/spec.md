# telegram-bot Specification

## Purpose
TBD - created by archiving change transcription-robustness. Update Purpose after archive.
## Requirements
### Requirement: 音檔時長上限

系統 SHALL 提供 `MAX_AUDIO_DURATION_SEC` 設定（`AppConfig.
max_audio_duration_sec`,預設 14400 = 4 小時,啟動驗證須為正數）。
bot 在下載後探測出時長時 SHALL 在進入轉錄佇列（取得轉錄鎖）之前檢查:
超過上限者回覆明確訊息（實際時長、上限、建議切檔或改用 CLI）並中止,
SHALL NOT 進入解碼與轉錄。探測不到時長（None）者放行。
CLI 模式不受此上限約束。

#### Scenario: 超長檔在轉錄前被拒絕

- WHEN 使用者上傳時長 5 小時的音檔
- THEN bot 回覆含「5.0 小時」與「上限 4 小時」的訊息,不進入轉錄,
  暫存檔照常清理

#### Scenario: 正常長度照常轉錄

- WHEN 使用者上傳 1 小時音檔
- THEN 照常進入轉錄流程（行為與修改前一致）

#### Scenario: 探測不到時長時放行

- WHEN 音檔 metadata 損壞、時長探測回 None
- THEN 照常進入轉錄流程（維持現行寬容行為）

#### Scenario: 設定值驗證

- WHEN `MAX_AUDIO_DURATION_SEC=0` 或負數或非數字
- THEN 啟動時立即報錯（與其他設定驗證一致）

