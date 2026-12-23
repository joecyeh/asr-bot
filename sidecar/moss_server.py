"""
MOSS-Transcribe-Diarize sidecar server.

Runs resident in its own Python 3.13 environment (venv_moss: torch 2.8 + transformers 5),
and the bot's main process calls it over localhost HTTP. Uses only the standard library
+ transformers remote code (the modeling / processing files shipped in the weights
directory); the upstream package is not installed.

Usage:
  venv_moss/bin/python sidecar/moss_server.py \\
      --port 8083 --model-dir <weights dir> [--attn auto|sdpa|flash_attention_2] \\
      [--decode hf|fast]

--decode fast: our own greedy decoding that bypasses transformers generate(): the
language model's attention becomes flash_attn_with_kvcache (a custom op), StaticCache
is preallocated in 4096-token buckets and reused, torch.compile(reduce-overhead) runs
CUDA graphs, and EOS / cancellation are checked with a sync only every 16 steps.
Generation on 600-second windows measured about 2x faster; the output is not
bit-identical to the hf path (bf16 accumulation order makes greedy decoding diverge on
near-tie tokens, about 99% text similarity). Prefill and the Whisper encoder are
unchanged.

Interface:
  GET  /health → {"status": "ok"|"loading", "device", "attn", "decode", "pid"}
  POST /transcribe {"path", "req_id", "max_new_tokens"}
       → {"text": "<raw model output: [start][Sxx]text[end]… (Simplified)>", "cancelled": bool}
       a window that does not fit in VRAM (CUDA OOM) → 503 {"error", "oom": true}
  POST /release → {"ok": true}
       Gives back VRAM during Demucs: drops the fast path's preallocated cache and
       compiled results and returns the cache pool; the weights stay on the GPU and the
       process keeps running (the next /transcribe recompiles, see _release_gpu)
  POST /cancel {"req_id"} → {"ok": true}
       Sets the cancel flag; decoding for that req_id stops at the next checkpoint (hf
       every token, fast every 16 tokens) and returns what it produced so far with
       cancelled=true. No effect when req_id does not match.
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
    parser.add_argument("--model-dir", required=True, help="MOSS-Transcribe-Diarize weights directory")
    parser.add_argument("--attn", default="auto", choices=ATTN_CHOICES)
    parser.add_argument("--decode", default="fast", choices=DECODE_CHOICES)
    parser.add_argument("--vram-margin-mib", type=int, default=512,
                        help="Cap this process at the card's free VRAM at startup minus this margin; 0 = no cap")
    return parser.parse_args()


ARGS = parse_args()

# Expandable segments for the allocator: on the same 600-second window the reserved
# amount measured 5.71→4.95 GiB (allocated stayed at 4.68), and it works with CUDA graphs
# (torch ≥ 2.4). A PYTORCH_CUDA_ALLOC_CONF the user set is respected
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# The weights, the processor and the model's own code all load from --model-dir, so
# nothing here needs the Hub. Offline mode turns any Hub request into an error instead
# of a download: transformers can fetch and run Hub code by default (from 5.25 on, a
# flash-attn replacement kernel that use_kernels does not cover), and an upgrade can
# add another such path without any error. Set before huggingface_hub is imported
os.environ["HF_HUB_OFFLINE"] = "1"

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

# The official default prompt (Simplified Chinese); the model outputs Simplified Chinese,
# which the bot side converts to Taiwan Traditional with OpenCC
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

# State of --decode fast (created by _setup_fast_decode)
_FAST_ATTN_NAME = "moss_fast"
_FAST_CACHE_BUCKET = 4096
_FAST_CHECK_EVERY = 16
_fast_seqlens = None      # int32[1], current valid KV length (flash cache_seqlens); updated in place for CUDA graphs
_fast_forward = None      # MODEL.forward after torch.compile
_fast_caches: dict = {}   # max_cache_len → StaticCache (reused, so a new object per request does not trigger a recompile)
_fast_compiled = False    # whether this process (GPU thread) ran the compiled forward; /release uses it to tell if a failed reset is real


def resolve_decode(choice: str, use_gpu: bool) -> str:
    """fast needs CUDA and flash-attn (kvcache kernel); without either it falls back to hf, printing a warning instead of stopping."""
    if choice != "fast":
        return choice
    if not use_gpu:
        print("[sidecar] --decode fast needs CUDA; using hf", flush=True)
        return "hf"
    if importlib.util.find_spec("flash_attn") is None:
        print("[sidecar] --decode fast needs the flash-attn package (not installed); using hf. modal_app.py installs it in the image", flush=True)
        return "hf"
    return "fast"


def resolve_attn(choice: str, use_gpu: bool) -> str:
    """auto: FA2 when flash-attn is installed and there is a GPU, otherwise sdpa; FA2 supports only CUDA half precision."""
    if choice == "auto":
        if use_gpu and importlib.util.find_spec("flash_attn") is not None:
            return "flash_attention_2"
        return "sdpa"
    if choice == "flash_attention_2" and not use_gpu:
        return "sdpa"
    return choice


def apply_vram_budget(margin_mib: int) -> int:
    """
    Cap the torch allocator at the card's free VRAM at startup minus margin; returns
    the budget (bytes; 0 = not set).

    Under WSL2 / WDDM running out of VRAM raises no CUDA OOM but spills into system
    memory, and inference nearly stalls (one 600-second window was measured stuck for
    30 minutes until the client timed out). With the cap, an allocation over budget
    raises torch.cuda.OutOfMemoryError before asking the driver for memory, taking the
    existing release → 503 → client retries with a smaller window path. The cap
    includes the CUDA graph private pools; it is relative to the card's total, so the
    free amount is used to subtract what the Windows side already holds.
    """
    if margin_mib <= 0:
        return 0
    free, total = torch.cuda.mem_get_info()
    budget = free - margin_mib * 2**20
    if budget <= 0:
        print(f"[sidecar] Free VRAM {free / 2**20:.0f} MiB is below the {margin_mib} MiB margin; no cap set", flush=True)
        return 0
    torch.cuda.set_per_process_memory_fraction(budget / total)
    print(
        f"[sidecar] VRAM cap {budget / 2**30:.2f} GiB (card {total / 2**30:.2f}, in use at startup "
        f"{(total - free) / 2**30:.2f}, margin {margin_mib} MiB)",
        flush=True,
    )
    return budget


def _cudagraph_pool_bytes() -> int:
    """How much the CUDA graph private pools currently reserve from the driver (memory_snapshot grouped by pool id)."""
    return sum(seg["total_size"] for seg in torch.cuda.memory_snapshot()
               if tuple(seg.get("segment_pool_id", (0, 0))) != (0, 0))


def _load_model() -> None:
    global MODEL, PROCESSOR, DEVICE, ATTN, DECODE
    print("[sidecar] Loading MOSS-Transcribe-Diarize...", flush=True)
    t0 = time.perf_counter()
    use_gpu = torch.cuda.is_available()
    if use_gpu:
        apply_vram_budget(ARGS.vram_margin_mib)
    attn = resolve_attn(ARGS.attn, use_gpu)
    device = "cuda:0" if use_gpu else "cpu"
    # bf16 only on CUDA; the CPU uses fp32 (FA2 does not support the CPU either, see
    # resolve_attn)
    dtype = torch.bfloat16 if use_gpu else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        ARGS.model_dir,
        trust_remote_code=True,
        dtype=dtype,
        attn_implementation=attn,
        # From transformers 5.25 on, loading fetches kernel code from the Hub (by a
        # version number, not a commit) and swaps it into RMSNorm, RoPE and the
        # activations unless told not to. Keep the torch layers, so the compiled decode
        # step stays the one that was measured; what blocks Hub downloads is
        # HF_HUB_OFFLINE, set above
        use_kernels=False,
    )
    MODEL = model.to(device).eval()
    PROCESSOR = AutoProcessor.from_pretrained(ARGS.model_dir, trust_remote_code=True)
    DEVICE = device
    ATTN = attn
    DECODE = resolve_decode(ARGS.decode, use_gpu)
    if DECODE == "fast":
        _setup_fast_decode()
    print(
        f"[sidecar] Model ready ({DEVICE}, attn={ATTN}, decode={DECODE}, {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )


# All GPU work (inference, /release) runs on one dedicated thread: torch.compile's CUDA
# graph trees are thread-local state and the HTTP server uses a new thread per request,
# so running on the request thread would rebuild / re-record the graphs on every request,
# and _dynamo.reset() would fail to find the state. A single worker also serializes
# inference naturally (the model is not thread-safe).
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

_gpu_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="moss-gpu")
_infer_lock = threading.Lock()
# The req_id /cancel targets. Assigning a str is atomic in CPython, and _CancelCriteria
# reads and compares it at every generate step, so no lock is needed
_cancel_req_id: str | None = None


class WindowTooLarge(RuntimeError):
    """One window does not fit in VRAM (CUDA OOM); the client shrinks the window and retries."""


class _CancelCriteria(StoppingCriteria):
    """Check the cancel flag on every generated token; on a match, stop and record it."""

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
    """Register the flash kvcache custom op and the custom attention, and compile the per-step forward."""
    global _fast_seqlens, _fast_forward
    from flash_attn import flash_attn_with_kvcache
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    F = torch.nn.functional
    _fast_seqlens = torch.zeros(1, dtype=torch.int32, device=DEVICE)

    # flash_attn's kvcache kernel is a pybind extension that dynamo does not trace, so
    # wrap it as a custom op
    @torch.library.custom_op("moss::flash_kvcache", mutates_args=())
    def flash_kvcache(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      seqlens: torch.Tensor, scale: float) -> torch.Tensor:
        return flash_attn_with_kvcache(q, k, v, cache_seqlens=seqlens, softmax_scale=scale)

    @flash_kvcache.register_fake
    def _(q, k, v, seqlens, scale):
        return torch.empty_like(q)

    def fast_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        # query [B,H,S,D]; key/value are the whole preallocated tensors from StaticCache [B,KV,Lmax,D]
        if query.shape[2] > 1:  # prefill: only the first S positions, causal sdpa (same kernel as the hf path)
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
    # Only the language model switches; the Whisper encoder stays on sdpa. The name is not
    # in HF's mask table → no mask is built
    MODEL.model.language_model.config._attn_implementation = _FAST_ATTN_NAME
    _fast_forward = torch.compile(MODEL.forward, mode="reduce-overhead", fullgraph=True)


def _fast_cache(max_len: int):
    """
    Get (or create) the StaticCache of the given length and zero it; the same length
    reuses the object to avoid a recompile.

    Only one bucket is kept at a time: before switching, the old bucket is released
    (with the compiled results, since the CUDA graph trees hold the old cache); otherwise
    the 600-second bucket's 2.3 GB + a shorter tail window's 1.4 GB plus the weights
    would approach 8 GB of VRAM. Switching costs a recompile of about 3 seconds.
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
    """Our own greedy decoding; returns (generated tokens (EOS included), whether it was cancelled). The caller is already inside inference_mode/autocast."""
    import math

    global _fast_compiled
    eos_id = MODEL.generation_config.eos_token_id
    if _cancel_req_id == req_id:
        # /cancel arrived before prefill: skip even the prefill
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
    checked = 0  # toks[:checked] were checked for EOS; the first token from prefill must be checked too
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
        # Sync only once every _FAST_CHECK_EVERY steps: EOS and cancellation are both
        # checked here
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
    Give back VRAM during Demucs: the weights stay on the GPU (about 2.1 GB), and the
    fast path's preallocated cache and compiled results are dropped.

    The CUDA graph trees keep the cache tensors they rewrite in place as static inputs,
    so clearing the cache pool alone frees no VRAM; torch._dynamo.reset() is needed too.
    The next /transcribe recompiles (about 5 seconds with a warm cache) but saves a
    process restart and weight load. Moving the weights to the CPU and back measured
    about 10 seconds, the same as a restart, so they stay. Releases only after any
    inference in progress ends.
    """
    with _infer_lock:
        _release_gpu_unlocked()


def _release_gpu_unlocked() -> None:
    """The body of _release_gpu; the caller must hold _infer_lock (or be inside the inference flow)."""
    global _fast_forward, _fast_compiled
    _fast_caches.clear()
    if DECODE == "fast":
        try:
            torch._dynamo.reset()
        except AssertionError:
            # Before this thread has compiled anything the CUDA graph trees' TLS does not
            # exist and reset asserts; that is the normal nothing-to-clear case. An assert
            # after compiling is a real release failure: raise it, so /release returns an
            # error and the client closes the sidecar instead
            if _fast_compiled:
                raise
        _fast_compiled = False
        _fast_forward = torch.compile(MODEL.forward, mode="reduce-overhead", fullgraph=True)
    gc.collect()
    torch.cuda.empty_cache()


def transcribe_path(wav_path: str, req_id: str, max_new_tokens: int) -> tuple[str, bool]:
    """Transcribe one wav; returns (raw model output, whether /cancel stopped it)."""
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
                    # Feature extraction (STFT) runs directly on the GPU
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
            # Do not clean up inside except: the traceback still holds the half-built tensors
            oom = True
        finally:
            inputs = outputs = None
        if oom:
            # fast path: release the preallocated cache and compiled results too, so the
            # client's retry with a smaller window has room
            _release_gpu_unlocked()
            raise WindowTooLarge(
                f"CUDA OOM while inferring a {len(audio) / SR:.0f}s window; lower MOSS_WINDOW_SEC"
            )

    if use_gpu and DECODE == "fast":
        # Return the allocator's idle blocks to the driver between windows (almost free).
        # Note: on a one-hour file this did not lower the peak total GPU use during a
        # window (7.5 GB: weights 1.7 + cache 2.2 + prefill temporaries + CUDA graph private
        # pools / fragmentation about 1 GB + 1.5 GB on the Windows side); it only shrinks
        # the footprint between windows
        torch.cuda.empty_cache()
    raw = PROCESSOR.tokenizer.decode(generated, skip_special_tokens=True).strip()
    finished = time.perf_counter()
    generation_sec = finished - prepared
    print(
        f"[sidecar] MOSS done: audio {len(audio) / SR:.1f}s, "
        f"preprocessing {prepared - started:.2f}s, generation {generation_sec:.2f}s, "
        f"{len(generated)} tokens, {len(generated) / max(generation_sec, 1e-9):.1f} token/s, "
        f"cancelled={criteria.triggered}"
        + (f", peak VRAM allocated {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB / "
           f"reserved {torch.cuda.max_memory_reserved() / 1024**3:.2f} GiB"
           f" (graph pools {_cudagraph_pool_bytes() / 1024**3:.2f} GiB)" if use_gpu else ""),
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
            # pid lets the client verify that the responder is the process it started, so
            # an orphan sidecar cannot fake health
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
            except Exception as e:  # the client must learn of a failed release (it then closes the sidecar)
                print(f"[sidecar] /release failed: {type(e).__name__}: {e}", flush=True)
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
        except Exception as e:  # one failed request must not bring down the server
            print(f"[sidecar] transcribe error: {type(e).__name__}: {e}", flush=True)
            self._reply(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, fmt, *args):  # silence the per-request log
        pass


if __name__ == "__main__":
    # Bind first: when the port is taken (e.g. by an orphan sidecar) this fails within a
    # second, instead of after loading the model
    server = ThreadingHTTPServer(("127.0.0.1", ARGS.port), Handler)
    print(f"[sidecar] listening on 127.0.0.1:{ARGS.port}", flush=True)
    _load_model()
    server.serve_forever()
