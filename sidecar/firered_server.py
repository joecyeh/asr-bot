"""
FireRedASR2-AED sidecar server。

在獨立的 Python 3.11 環境（venv_firered）中常駐執行，
bot 主行程（Python 3.10）透過 localhost HTTP 呼叫轉錄。
只用標準函式庫 + FireRedASR2S 官方程式碼，不引入額外框架。

用法：
  venv_firered/bin/python sidecar/firered_server.py \
      --port 8082 --code-dir <FireRedASR2S/fireredasr2s> --model-dir <權重目錄>

介面：
  GET  /health              → {"status": "ok"|"loading", "device", "pid"}
  POST /transcribe {"path"} → {"text": "<原始輸出（簡體）>"}
"""

import argparse
import gc
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--code-dir", required=True, help="FireRedASR2S/fireredasr2s 路徑")
    parser.add_argument("--model-dir", required=True, help="FireRedASR2-AED 權重目錄")
    return parser.parse_args()


ARGS = parse_args()
sys.path.insert(0, ARGS.code_dir)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config  # noqa: E402
from fireredasr2.data.asr_feat import ASRFeatExtractor  # noqa: E402
from fireredasr2.models.fireredasr_aed import FireRedAsrAed  # noqa: E402
from fireredasr2.tokenizer.aed_tokenizer import ChineseCharEnglishSpmTokenizer  # noqa: E402

SR = 16_000


def load_aed_low_ram(model_dir: str, use_gpu: bool):
    """
    低 RAM 載入：mmap checkpoint + 直接以 bf16 實體化。

    官方路徑會在 RAM 同時持有 fp32 權重兩份（~4.7GB×2），
    WSL2 7GB RAM 必定 OOM-kill；此作法峰值 ~2.1GB（實驗驗證）。
    """
    config = FireRedAsr2Config(use_gpu=use_gpu, use_half=use_gpu, beam_size=3)
    package = torch.load(
        os.path.join(model_dir, "model.pth.tar"),
        map_location="cpu", weights_only=False, mmap=True,
    )
    if use_gpu:
        torch.set_default_dtype(torch.bfloat16)
    try:
        model = FireRedAsrAed.from_args(package["args"])
    finally:
        torch.set_default_dtype(torch.float32)
    model.load_state_dict(package["model_state_dict"], strict=False)
    del package
    model.eval()
    feat_extractor = ASRFeatExtractor(os.path.join(model_dir, "cmvn.ark"))
    tokenizer = ChineseCharEnglishSpmTokenizer(
        os.path.join(model_dir, "dict.txt"),
        os.path.join(model_dir, "train_bpe1000.model"),
    )
    return FireRedAsr2("aed", feat_extractor, model, tokenizer, None, config)


MODEL = None
DEVICE = "loading"


def _load_model() -> None:
    global MODEL, DEVICE
    print("[sidecar] 載入 FireRedASR2-AED...", flush=True)
    t0 = time.perf_counter()
    use_gpu = torch.cuda.is_available()
    if use_gpu:
        try:
            MODEL = load_aed_low_ram(ARGS.model_dir, use_gpu=True)
        except torch.cuda.OutOfMemoryError:
            # 不在 except 內直接載 CPU 模型:此時 traceback 仍握著載到一半
            # 的 GPU 模型,兩份權重同時佔記憶體,7GB WSL RAM 會被 OOM-kill
            print(
                "[sidecar] CUDA OOM，清理後改用 CPU（推論將大幅變慢，"
                "請檢查 VRAM 佔用）",
                flush=True,
            )
            use_gpu = False
    if not use_gpu:
        gc.collect()  # 先讓失敗載入的殘骸離開 traceback 並回收
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        MODEL = load_aed_low_ram(ARGS.model_dir, use_gpu=False)
    DEVICE = "cuda:0" if use_gpu else "cpu"
    print(f"[sidecar] 模型就緒（{DEVICE}，{time.perf_counter() - t0:.1f}s）", flush=True)

# 模型推論非執行緒安全，序列化
_infer_lock = threading.Lock()


class TranscribeInfraError(RuntimeError):
    """推論基礎設施故障（非「音訊無語音」）。"""


def transcribe_path(wav_path: str) -> str:
    """轉錄單一 wav 檔（任意取樣率，內部轉 16k mono int16）。"""
    wave, sr = torchaudio.load(wav_path)
    if wave.shape[0] > 1:
        wave = wave.mean(dim=0, keepdim=True)
    if sr != SR:
        wave = torchaudio.transforms.Resample(sr, SR)(wave)
    chunk = np.clip(
        wave.squeeze(0).numpy().astype(np.float32) * 32768.0, -32768, 32767
    ).astype(np.int16)

    with _infer_lock:
        try:
            res = MODEL.transcribe(["utt"], [[SR, chunk]])
        except torch.cuda.OutOfMemoryError:
            # 特徵抽取階段的 OOM(decode 階段的會被 runtime 吞掉,走下面空列表路徑)
            torch.cuda.empty_cache()
            res = MODEL.transcribe(["utt"], [[SR, chunk]])
        if not res:
            # FireRed runtime 把 decode 階段所有例外(含暫態 OOM 與位置編碼
            # 溢位,實測 210s 觸發)吞成空列表——例外接不到,空列表是唯一症狀。
            # 清快取重試一次:暫態 OOM 可救回;確定性故障重試仍空 → 503
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            res = MODEL.transcribe(["utt"], [[SR, chunk]])
    if not res:
        # 正常推論含靜音每個 utterance 必有一筆結果 → 重試後仍空
        # 必為基礎設施故障,不可偽裝成「無語音」的 200 空字串
        raise TranscribeInfraError(
            "模型連續兩次回傳空結果列表（推論例外被 runtime 吞掉,詳見 sidecar log）"
        )
    return res[0].get("text", "")


class Handler(BaseHTTPRequestHandler):
    def _reply(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            # pid 供 client 驗證「回應者就是它啟動的行程」,防孤兒 sidecar 假健康
            self._reply(200, {
                "status": "ok" if MODEL is not None else "loading",
                "device": DEVICE,
                "pid": os.getpid(),
            })
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/transcribe":
            self._reply(404, {"error": "not found"})
            return
        if MODEL is None:
            self._reply(503, {"error": "model loading"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length))
            path = req["path"]
            if not os.path.isfile(path):
                self._reply(400, {"error": f"file not found: {path}"})
                return
            self._reply(200, {"text": transcribe_path(path)})
        except TranscribeInfraError as e:
            print(f"[sidecar] 基礎設施故障：{e}", flush=True)
            self._reply(503, {"error": str(e)})
        except Exception as e:  # 單一請求失敗不拖垮 server
            print(f"[sidecar] transcribe 錯誤：{type(e).__name__}: {e}", flush=True)
            self._reply(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, fmt, *args):  # 安靜化 per-request 日誌
        pass


if __name__ == "__main__":
    # 先 bind:port 被占(如孤兒 sidecar)時 1 秒內失敗,
    # 而不是載完 60 秒模型才發現
    server = ThreadingHTTPServer(("127.0.0.1", ARGS.port), Handler)
    print(f"[sidecar] listening on 127.0.0.1:{ARGS.port}", flush=True)
    _load_model()
    server.serve_forever()
