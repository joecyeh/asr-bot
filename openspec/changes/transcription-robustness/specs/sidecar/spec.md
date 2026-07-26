# FireRed sidecar 介面契約（sidecar）— 差異

## ADDED Requirements

### Requirement: 空結果列表視為基礎設施故障

`POST /transcribe` 在模型回傳空結果列表（推論例外被上游 runtime 吞成
`[]`）時 SHALL 回應 503 與 JSON 錯誤內容,SHALL NOT 回應 HTTP 200 空字串。
合法靜音（結果列表有一筆、文字為空字串）SHALL 維持 200 `{"text": ""}`。

（依據:掛載的 FireRed runtime 以 `except Exception: hyps = []` 吞掉所有
推論例外 — 含 CUDA OOM 與 200 秒位置編碼溢位 — 正常推論路徑每個
utterance 必有一筆結果,空列表只出現在例外路徑。）

#### Scenario: 超過 200 秒的段落不再假成功

- WHEN 送入 210 秒音訊,模型內部拋出 tensor 尺寸不符例外、runtime 回傳 `[]`
- THEN sidecar 回 503 與錯誤說明;呼叫端（firered_model）視為確定性錯誤
  拋出,錯誤上浮為使用者可見的失敗,而非「[低音量,無法辨識]」

#### Scenario: 合法靜音維持原行為

- WHEN 送入純靜音短音訊,模型正常回傳一筆文字為空的結果
- THEN sidecar 回 200 `{"text": ""}`（管線照常走空白段重試邏輯）
