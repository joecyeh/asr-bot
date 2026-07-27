# sidecar Specification

## Purpose
TBD - created by archiving change transcription-robustness. Update Purpose after archive.
## Requirements
### Requirement: 空結果列表視為基礎設施故障

`POST /transcribe` 在模型回傳空結果列表（推論例外被上游 runtime 吞成
`[]`）時 SHALL 先清理 GPU 快取（gc + empty_cache）重試一次;重試後仍空
SHALL 回應 503 與 JSON 錯誤內容,SHALL NOT 回應 HTTP 200 空字串。
合法靜音（結果列表有一筆、文字為空字串）SHALL 維持 200 `{"text": ""}`。

（依據:掛載的 FireRed runtime 以 `except Exception: hyps = []` 吞掉
decode 階段所有推論例外 — 含**暫態 CUDA OOM** 與 200 秒位置編碼溢位 —
例外接不到,空列表是唯一症狀。重試一次讓暫態 OOM 可自癒,不會因單段
瞬時壓力中止整檔轉錄;確定性故障重試仍空,503 語意不變。2026-07-27
對抗審查後補強:原版一次就 503,反而比 main 的「空字串 + 段落重試」
更容易讓整檔失敗。）

#### Scenario: 暫態 OOM 自癒

- WHEN 某段因瞬時 VRAM 壓力在 decode 階段 OOM、runtime 回傳 `[]`,
  清快取重試後成功
- THEN 回 200 與辨識文字,整檔轉錄不中斷

#### Scenario: 超過 200 秒的段落不再假成功

- WHEN 送入 210 秒音訊,模型內部拋出 tensor 尺寸不符例外、runtime 回傳 `[]`
- THEN sidecar 回 503 與錯誤說明;呼叫端（firered_model）視為確定性錯誤
  拋出,錯誤上浮為使用者可見的失敗,而非「[低音量,無法辨識]」

#### Scenario: 合法靜音維持原行為

- WHEN 送入純靜音短音訊,模型正常回傳一筆文字為空的結果
- THEN sidecar 回 200 `{"text": ""}`（管線照常走空白段重試邏輯）

