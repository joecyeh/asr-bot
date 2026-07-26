# 轉錄管線（transcription）— 差異

## ADDED Requirements

### Requirement: 語者段落長度上限

送入辨識引擎的每一個語者段落長度 SHALL 不超過
`vad_max_segment_duration_sec`（預設 20 秒）。超長的語者段落 SHALL
以均分方式拆開（`n = ceil(duration / max)`，每段 `duration / n` 秒），
拆出的每段 SHALL 繼承原語者標籤,且時間軸連續無縫隙、無重疊。

#### Scenario: 單一超長語者段被拆分

- WHEN 語者分離回傳單段 `Speaker 1, 0–600s`
- THEN 送辨識的段落數為 30、每段 20.0 秒、全部標為 Speaker 1，
  且相鄰段的 end == 下一段的 start

#### Scenario: 略超上限的段落均分而非切尾

- WHEN 語者分離回傳單段 21 秒
- THEN 拆成 2 段、各 10.5 秒（而非 20s + 1s）

#### Scenario: 未超限的段落原樣通過

- WHEN 語者分離回傳 8 秒與 19.9 秒的段落
- THEN 兩段原樣送辨識,不被拆分

### Requirement: 混音 VAD 全空時回退原音

啟用人聲分離時,若混音的 VAD 未偵測到任何語音段落且原音可用,
系統 SHALL 改以原音重跑 VAD 與轉錄,而非直接回報「未偵測到語音」。

#### Scenario: 混音被 Demucs 錯殺、原音有語音

- WHEN 混音 VAD 回傳 0 段,且 retry 用原音存在、原音 VAD 有語音段
- THEN 以原音完成轉錄並回傳逐字稿,不回報「未偵測到語音」

#### Scenario: 原音也確實無語音

- WHEN 混音與原音的 VAD 均回傳 0 段
- THEN 回報「未偵測到語音」（維持現行為）

## MODIFIED Requirements

### Requirement: 人聲分離品質災難門檻

分離品質災難判定 SHALL 使用
`mix_cov < 0.5 * orig_cov AND (orig_cov - mix_cov) > min(30.0, 0.5 * orig_cov)`；
觸發時整檔回退原始音訊。（原絕對值條件 `> 30.0` 使短檔永不觸發。）

#### Scenario: 短檔整段被錯殺觸發回退

- WHEN 原音 VAD 覆蓋 20 秒、混音 VAD 覆蓋 0 秒
- THEN 判定為災難（損失 20 > min(30, 10)），整檔回退原始音訊

#### Scenario: 長檔行為不變

- WHEN 原音 VAD 覆蓋 1400 秒、混音 VAD 覆蓋 1380 秒
- THEN 不觸發回退（損失 20 < min(30, 700) = 30，與修改前行為一致）
