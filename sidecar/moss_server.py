"""
MOSS-Transcribe-Diarize sidecar server。

在獨立的 Python 3.12 環境（venv_moss：torch 2.8 + transformers 5）中常駐執行，
bot 主行程透過 localhost HTTP 呼叫。只用標準函式庫 + transformers 遠端程式碼
（權重目錄內附的 modeling／processing 檔），不安裝上游套件。

用法：
  venv_moss/bin/python sidecar/moss_server.py \\
      --port 8083 --model-dir <權重目錄> [--attn auto|sdpa|flash_attention_2] \\
      [--decode hf|fast]

--decode fast：繞過 transformers generate() 的自寫貪婪解碼——語言模型 attention
換成 flash_attn_with_kvcache（custom op）、StaticCache 依 4096 分桶預配置並重用、
torch.compile(reduce-overhead) 走 CUDA graph、每 16 步才同步檢查 EOS／取消。
600 秒視窗實測生成快約 2 倍；輸出與 hf 路徑非位元相同（bf16 累加順序，貪婪
解碼近平手 token 會分岔，文字相似度約 99%）。prefill 與 Whisper 編碼器不變。

介面：
  GET  /health → {"status": "ok"|"loading", "device", "attn", "decode", "pid"}
  POST /transcribe {"path", "req_id", "max_new_tokens"}
       → {"text": "<模型原始輸出：[start][Sxx]文字[end]…（簡體）>", "cancelled": bool}
       視窗塞不進 VRAM（CUDA OOM）→ 503 {"error", "oom": true}
  POST /release → {"ok": true}
       Demucs 期間讓出 VRAM：丟掉 fast 路徑的預配置 cache 與編譯結果、歸還快取池；
       權重留在 GPU、不殺行程（下次 /transcribe 需重新編譯，見 _release_gpu）
  POST /cancel {"req_id"} → {"ok": true}
       設定取消旗標；對應 req_id 的解碼於下一個檢查點停止（hf 每個 token、
       fast 每 16 個 token），回傳已產生的部分並標 cancelled=true。req_id 不符時無作用。
"""

import argparse
import gc
import importlib.util
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ATTN_CHOICES = ("auto", "sdpa", "flash_attention_2")
DECODE_CHOICES = ("hf", "fast")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--model-dir", required=True, help="MOSS-Transcribe-Diarize 權重目錄")
    parser.add_argument("--attn", default="auto", choices=ATTN_CHOICES)
    parser.add_argument("--decode", default="fast", choices=DECODE_CHOICES)
    parser.add_argument("--vram-margin-mib", type=int, default=512,
                        help="啟動時整卡剩餘顯存扣掉這個額度當作本行程上限；0 = 不設上限")
    return parser.parse_args()


ARGS = parse_args()

# 配置器用可擴張區段：同一個 600 秒視窗實測保留量 5.71→4.95 GiB（已配置 4.68 不變），
# 與 CUDA graph 併用正常（torch ≥ 2.4）。使用者自己設了 PYTORCH_CUDA_ALLOC_CONF 就尊重
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
)

SR = 16_000

# 官方預設 prompt（簡中）；模型輸出簡體，由 bot 端 OpenCC 轉台灣正體
PROMPT = (
    "请将音频转写为文本，每一段需以起始时间戳和说话人编号"
    "（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，"
    "并在段末标注结束时间戳，以清晰标明该段语音范围。"
)

MODEL = None
PROCESSOR = None
DEVICE = "loading"
ATTN = "?"
DECODE = "?"

# --decode fast 的狀態（_setup_fast_decode 建立）
_FAST_ATTN_NAME = "moss_fast"
_FAST_CACHE_BUCKET = 4096
_FAST_CHECK_EVERY = 16
_fast_seqlens = None      # int32[1]，目前有效 KV 長度（flash cache_seqlens）；原地更新供 CUDA graph
_fast_forward = None      # torch.compile 過的 MODEL.forward
_fast_caches: dict = {}   # max_cache_len → StaticCache（重用，避免每次請求換物件觸發重編）
_fast_compiled = False    # 本程序（GPU 執行緒）是否已跑過編譯後的 forward；/release 據此判斷 reset 失敗是否真的異常


def resolve_decode(choice: str, use_gpu: bool) -> str:
    """fast 需要 CUDA 與 flash-attn（kvcache kernel）；缺一就退回 hf，只印警告不中止。"""
    if choice != "fast":
        return choice
    if not use_gpu:
        print("[sidecar] --decode fast 只支援 CUDA，改用 hf", flush=True)
        return "hf"
    if importlib.util.find_spec("flash_attn") is None:
        print("[sidecar] --decode fast 需要 flash-attn 套件（未安裝），改用 hf；安裝方式見 README", flush=True)
        return "hf"
    return "fast"


def resolve_attn(choice: str, use_gpu: bool) -> str:
    """auto：裝了 flash-attn 且有 GPU 就用 FA2，否則 sdpa；FA2 只支援 CUDA 半精度。"""
    if choice == "auto":
        if use_gpu and importlib.util.find_spec("flash_attn") is not None:
            return "flash_attention_2"
        return "sdpa"
    if choice == "flash_attention_2" and not use_gpu:
        return "sdpa"
    return choice


def apply_vram_budget(margin_mib: int) -> int:
    """
    把 torch 配置器的上限設為「啟動時整卡剩餘 − margin」，回傳預算（bytes；0 = 未設）。

    WSL2／WDDM 下顯存用完不會報 CUDA OOM，而是溢到系統記憶體、推論近乎停擺
    （實測一個 600 秒視窗卡 30 分鐘直到客戶端逾時）。配置器上限讓超額配置在向驅動
    要記憶體之前就丟 torch.cuda.OutOfMemoryError，走既有的釋放→503→客戶端縮窗重試。
    上限含 CUDA graph 私有池；基準是整卡總量，所以要用剩餘量把 Windows 端已佔的扣掉。
    """
    if margin_mib <= 0:
        return 0
    free, total = torch.cuda.mem_get_info()
    budget = free - margin_mib * 2**20
    if budget <= 0:
        print(f"[sidecar] 剩餘顯存 {free / 2**20:.0f} MiB 不足保留額度 {margin_mib} MiB，不設上限", flush=True)
        return 0
    torch.cuda.set_per_process_memory_fraction(budget / total)
    print(
        f"[sidecar] VRAM 上限 {budget / 2**30:.2f} GiB（整卡 {total / 2**30:.2f}，啟動時已用 "
        f"{(total - free) / 2**30:.2f}，保留 {margin_mib} MiB）",
        flush=True,
    )
    return budget


def _cudagraph_pool_bytes() -> int:
    """CUDA graph 私有池目前向驅動保留的量（memory_snapshot 依 pool id 分組）。"""
    return sum(seg["total_size"] for seg in torch.cuda.memory_snapshot()
               if tuple(seg.get("segment_pool_id", (0, 0))) != (0, 0))


def _load_model() -> None:
    global MODEL, PROCESSOR, DEVICE, ATTN, DECODE
    print("[sidecar] 載入 MOSS-Transcribe-Diarize...", flush=True)
    t0 = time.perf_counter()
    use_gpu = torch.cuda.is_available()
    if use_gpu:
        apply_vram_budget(ARGS.vram_margin_mib)
    attn = resolve_attn(ARGS.attn, use_gpu)
    device = "cuda:0" if use_gpu else "cpu"
    # bf16 只在 CUDA；CPU 走 fp32（FA2 亦不支援 CPU，見 resolve_attn）
    dtype = torch.bfloat16 if use_gpu else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        ARGS.model_dir,
        trust_remote_code=True,
        dtype=dtype,
        attn_implementation=attn,
    )
    MODEL = model.to(device).eval()
    PROCESSOR = AutoProcessor.from_pretrained(ARGS.model_dir, trust_remote_code=True)
    DEVICE = device
    ATTN = attn
    DECODE = resolve_decode(ARGS.decode, use_gpu)
    if DECODE == "fast":
        _setup_fast_decode()
    print(
        f"[sidecar] 模型就緒（{DEVICE}，attn={ATTN}，decode={DECODE}，{time.perf_counter() - t0:.1f}s）",
        flush=True,
    )


# 所有 GPU 工作（推論、/release）固定在同一條專用執行緒上執行：
# torch.compile 的 CUDA graph 樹是執行緒區域狀態，HTTP server 每個請求都是新執行緒，
# 若直接在請求執行緒跑，每個請求都會重建／重錄 graph，_dynamo.reset() 也會找不到狀態而失敗。
# 單工也自然序列化推論（模型非執行緒安全）。
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

_gpu_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="moss-gpu")
_infer_lock = threading.Lock()
# /cancel 設定的目標 req_id。str 指派在 CPython 為原子操作，
# generate 每步由 _CancelCriteria 讀取比對，不需再加鎖
_cancel_req_id: str | None = None


class WindowTooLarge(RuntimeError):
    """單一視窗塞不進 VRAM（CUDA OOM）；client 據此縮小視窗重試。"""


class _CancelCriteria(StoppingCriteria):
    """每產生一個 token 檢查一次取消旗標；命中則停止並記錄。"""

    def __init__(self, req_id: str):
        self.req_id = req_id
        self.triggered = False

    def __call__(self, input_ids, scores, **kwargs):
        if not self.triggered and _cancel_req_id == self.req_id:
            self.triggered = True
        return torch.full(
            (input_ids.shape[0],), self.triggered, dtype=torch.bool, device=input_ids.device
        )


def _load_audio(wav_path: str) -> np.ndarray:
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        import torchaudio

        audio = torchaudio.functional.resample(
            torch.from_numpy(audio), sr, SR
        ).numpy()
    return np.ascontiguousarray(audio, dtype=np.float32)


def _setup_fast_decode() -> None:
    """註冊 flash kvcache custom op 與自訂 attention，並編譯逐步 forward。"""
    global _fast_seqlens, _fast_forward
    from flash_attn import flash_attn_with_kvcache
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    F = torch.nn.functional
    _fast_seqlens = torch.zeros(1, dtype=torch.int32, device=DEVICE)

    # flash_attn 的 kvcache kernel 是 pybind 擴充，dynamo 不會追蹤；包成 custom op
    @torch.library.custom_op("moss::flash_kvcache", mutates_args=())
    def flash_kvcache(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      seqlens: torch.Tensor, scale: float) -> torch.Tensor:
        return flash_attn_with_kvcache(q, k, v, cache_seqlens=seqlens, softmax_scale=scale)

    @flash_kvcache.register_fake
    def _(q, k, v, seqlens, scale):
        return torch.empty_like(q)

    def fast_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        # query [B,H,S,D]；key/value 為 StaticCache 回傳的整條預配置張量 [B,KV,Lmax,D]
        if query.shape[2] > 1:  # prefill：只取前 S 個位置，走 sdpa 因果路徑（與 hf 路徑同 kernel）
            n = query.shape[2]
            out = F.scaled_dot_product_attention(
                query, key[:, :, :n], value[:, :, :n], is_causal=True, enable_gqa=True, scale=scaling
            )
            return out.transpose(1, 2).contiguous(), None
        out = flash_kvcache(
            query.transpose(1, 2).contiguous(), key.transpose(1, 2), value.transpose(1, 2),
            _fast_seqlens, float(scaling),
        )
        return out, None

    ALL_ATTENTION_FUNCTIONS.register(_FAST_ATTN_NAME, fast_attention)
    # 只換語言模型；Whisper 編碼器維持 sdpa。名稱不在 HF mask 對照表 → 不建 mask
    MODEL.model.language_model.config._attn_implementation = _FAST_ATTN_NAME
    _fast_forward = torch.compile(MODEL.forward, mode="reduce-overhead", fullgraph=True)


def _fast_cache(max_len: int):
    """
    取得（或建立）指定長度的 StaticCache 並歸零；同長度重用物件避免重編。

    同時只留一個分桶：換桶前先釋放舊桶（連編譯結果一起，因 CUDA graph 樹抓著舊 cache），
    否則 600 秒桶 2.3 GB＋較短尾窗的桶 1.4 GB 加權重會逼近 8 GB VRAM。換桶代價約 3 秒重編。
    """
    from transformers import StaticCache

    cache = _fast_caches.get(max_len)
    if cache is not None:
        cache.reset()
        return cache
    if _fast_caches:
        _release_gpu_unlocked()
    cache = StaticCache(config=MODEL.config, max_cache_len=max_len)
    _fast_caches[max_len] = cache
    return cache


def _fast_generate(inputs, prompt_len: int, max_new_tokens: int, req_id: str) -> tuple[torch.Tensor, bool]:
    """自寫貪婪解碼；回傳（生成 token 序列（含 EOS）, 是否被取消）。呼叫端已在 inference_mode/autocast 內。"""
    import math

    global _fast_compiled
    eos_id = MODEL.generation_config.eos_token_id
    if _cancel_req_id == req_id:
        # /cancel 早於 prefill 抵達：連 prefill 都省
        return torch.empty(0, dtype=torch.long), True
    max_len = math.ceil((prompt_len + max_new_tokens) / _FAST_CACHE_BUCKET) * _FAST_CACHE_BUCKET
    cache = _fast_cache(max_len)
    out = MODEL(
        input_ids=inputs["input_ids"], attention_mask=None,
        input_features=inputs["input_features"], audio_feature_lengths=inputs["audio_feature_lengths"],
        audio_chunk_mapping=inputs["audio_chunk_mapping"], past_key_values=cache,
        cache_position=torch.arange(prompt_len, device=DEVICE), use_cache=True, logits_to_keep=1,
    )
    tok = out.logits[:, -1].argmax(-1, keepdim=True)
    _fast_seqlens.fill_(prompt_len)
    pos = torch.tensor([prompt_len], device=DEVICE)
    toks = [tok]
    checked = 0  # toks[:checked] 已經檢查過 EOS；prefill 產生的第一個 token 也要看
    cancelled = False
    while len(toks) < max_new_tokens:
        _fast_compiled = True
        for _ in range(_FAST_CHECK_EVERY):
            _fast_seqlens.add_(1)
            out = _fast_forward(input_ids=tok, past_key_values=cache, cache_position=pos,
                                use_cache=True, logits_to_keep=1)
            pos.add_(1)
            tok = out.logits[:, -1].argmax(-1, keepdim=True)
            toks.append(tok)
            if len(toks) >= max_new_tokens:
                break
        # 每 _FAST_CHECK_EVERY 步只同步一次：EOS 與取消都在這裡看
        recent = torch.cat(toks[checked:]).flatten().tolist()
        checked = len(toks)
        if eos_id in recent:
            break
        if _cancel_req_id == req_id:
            cancelled = True
            break
    ids = torch.cat(toks).flatten().cpu()
    hits = (ids == eos_id).nonzero()
    if len(hits):
        ids = ids[: int(hits[0]) + 1]
    return ids, cancelled


def _release_gpu() -> None:
    """
    Demucs 期間讓出 VRAM：權重留在 GPU（約 2.1 GB），丟掉 fast 路徑的預配置 cache 與編譯結果。

    CUDA graph 樹會把被原地改寫的 cache 張量當靜態輸入留住，只清 cache 池放不掉 VRAM，
    必須連 torch._dynamo.reset() 一起做；下次 /transcribe 重新編譯（熱快取約 5 秒），
    但省下行程重啟與權重載入。實測搬權重到 CPU 來回約 10 秒，與重啟相當，故不搬。
    等進行中的推論結束後才釋放。
    """
    with _infer_lock:
        _release_gpu_unlocked()


def _release_gpu_unlocked() -> None:
    """_release_gpu 的本體；呼叫端須已持有 _infer_lock（或在推論流程內）。"""
    global _fast_forward, _fast_compiled
    _fast_caches.clear()
    if DECODE == "fast":
        try:
            torch._dynamo.reset()
        except AssertionError:
            # 本執行緒尚未編譯過時 CUDA graph 樹的 TLS 不存在，reset 會斷言——這是正常的「無東西可清」。
            # 已編譯過還斷言就是真的釋放失敗：往上拋，讓 /release 回錯誤、client 改走關閉 sidecar
            if _fast_compiled:
                raise
        _fast_compiled = False
        _fast_forward = torch.compile(MODEL.forward, mode="reduce-overhead", fullgraph=True)
    gc.collect()
    torch.cuda.empty_cache()


def transcribe_path(wav_path: str, req_id: str, max_new_tokens: int) -> tuple[str, bool]:
    """轉錄單一 wav；回傳（模型原始輸出, 是否被 /cancel 中止）。"""
    started = time.perf_counter()
    if DEVICE.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    audio = _load_audio(wav_path)
    messages = [{
        "role": "user",
        "content": [
            {"type": "audio", "audio": wav_path},
            {"type": "text", "text": PROMPT},
        ],
    }]
    text = PROCESSOR.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    use_gpu = DEVICE.startswith("cuda")
    criteria = _CancelCriteria(req_id)

    with _infer_lock:
        oom = False
        generated = None
        try:
            with torch.inference_mode(), (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if use_gpu
                else torch.no_grad()
            ):
                inputs = PROCESSOR(
                    text=text,
                    audio=[audio],
                    max_length=131072,
                    # 特徵抽取（STFT）直接在 GPU 上做
                    audio_kwargs={"device": DEVICE} if use_gpu else {},
                    return_tensors="pt",
                ).to(DEVICE)
                prompt_len = int(inputs["attention_mask"][0].sum().item())
                prepared = time.perf_counter()
                if DECODE == "fast":
                    outputs = None
                    generated, criteria.triggered = _fast_generate(
                        inputs, prompt_len, max_new_tokens, req_id
                    )
                else:
                    outputs = MODEL.generate(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        input_features=inputs["input_features"],
                        audio_feature_lengths=inputs["audio_feature_lengths"],
                        audio_chunk_mapping=inputs["audio_chunk_mapping"],
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        stopping_criteria=StoppingCriteriaList([criteria]),
                    )
                    generated = outputs[0][prompt_len:].cpu()
        except torch.cuda.OutOfMemoryError:
            # 不在 except 內清理：traceback 仍握著半成品張量
            oom = True
        finally:
            inputs = outputs = None
        if oom:
            # fast 路徑：連預配置 cache 與編譯結果一起放掉，client 縮窗重試才有空間
            _release_gpu_unlocked()
            raise WindowTooLarge(
                f"視窗 {len(audio) / SR:.0f}s 推論 CUDA OOM，請縮小 MOSS_WINDOW_SEC"
            )

    if use_gpu and DECODE == "fast":
        # 視窗之間把配置器閒置區塊還給驅動（幾乎零成本）。注意：一小時檔實測這不會降低
        # 視窗「進行中」的 GPU 總用量峰值（7.5 GB：權重 1.7 + cache 2.2 + prefill 暫存 +
        # CUDA graph 私有池／碎片約 1 GB + Windows 端 1.5 GB），只讓視窗間的足跡較小
        torch.cuda.empty_cache()
    raw = PROCESSOR.tokenizer.decode(generated, skip_special_tokens=True).strip()
    finished = time.perf_counter()
    generation_sec = finished - prepared
    print(
        f"[sidecar] MOSS 完成：音訊 {len(audio) / SR:.1f}s，"
        f"前處理 {prepared - started:.2f}s，生成 {generation_sec:.2f}s，"
        f"{len(generated)} tokens，{len(generated) / max(generation_sec, 1e-9):.1f} token/s，"
        f"cancelled={criteria.triggered}"
        + (f"，峰值 VRAM 已配置 {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB／"
           f"保留 {torch.cuda.max_memory_reserved() / 1024**3:.2f} GiB"
           f"（graph 池 {_cudagraph_pool_bytes() / 1024**3:.2f} GiB）" if use_gpu else ""),
        flush=True,
    )
    return raw, criteria.triggered


class Handler(BaseHTTPRequestHandler):
    def _reply(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length))

    def do_GET(self):
        if self.path == "/health":
            # pid 供 client 驗證「回應者就是它啟動的行程」,防孤兒 sidecar 假健康
            self._reply(200, {
                "status": "ok" if MODEL is not None else "loading",
                "device": DEVICE,
                "attn": ATTN,
                "decode": DECODE,
                "pid": os.getpid(),
            })
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self):
        global _cancel_req_id
        if self.path == "/cancel":
            try:
                req_id = str(self._read_json().get("req_id") or "")
            except Exception as e:
                self._reply(400, {"error": f"{type(e).__name__}: {e}"})
                return
            if req_id:
                _cancel_req_id = req_id
            self._reply(200, {"ok": True})
            return
        if self.path == "/release":
            if MODEL is None:
                self._reply(503, {"error": "model loading"})
                return
            try:
                if DEVICE.startswith("cuda"):
                    _gpu_worker.submit(_release_gpu).result()
            except Exception as e:  # 釋放失敗要讓 client 知道（它會改為關閉 sidecar）
                print(f"[sidecar] /release 失敗：{type(e).__name__}: {e}", flush=True)
                self._reply(500, {"error": f"{type(e).__name__}: {e}"})
                return
            self._reply(200, {"ok": True})
            return
        if self.path != "/transcribe":
            self._reply(404, {"error": "not found"})
            return
        if MODEL is None:
            self._reply(503, {"error": "model loading"})
            return
        try:
            req = self._read_json()
            path = req["path"]
            if not os.path.isfile(path):
                self._reply(400, {"error": f"file not found: {path}"})
                return
            text, cancelled = _gpu_worker.submit(
                transcribe_path,
                path,
                str(req.get("req_id") or ""),
                int(req.get("max_new_tokens") or 5120),
            ).result()
            self._reply(200, {"text": text, "cancelled": cancelled})
        except WindowTooLarge as e:
            print(f"[sidecar] {e}", flush=True)
            self._reply(503, {"error": str(e), "oom": True})
        except Exception as e:  # 單一請求失敗不拖垮 server
            print(f"[sidecar] transcribe 錯誤：{type(e).__name__}: {e}", flush=True)
            self._reply(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, fmt, *args):  # 安靜化 per-request 日誌
        pass


if __name__ == "__main__":
    # 先 bind:port 被占(如孤兒 sidecar)時 1 秒內失敗,
    # 而不是載完模型才發現
    server = ThreadingHTTPServer(("127.0.0.1", ARGS.port), Handler)
    print(f"[sidecar] listening on 127.0.0.1:{ARGS.port}", flush=True)
    _load_model()
    server.serve_forever()
