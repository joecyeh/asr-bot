"""sidecar/moss_server.py 的介面契約測試。

模組在 import 時解析 argv 並 import transformers／soundfile（主環境沒有），
故以 stub 模組 + 動態載入建立可測環境；MODEL／PROCESSOR 以假物件替換。
"""
import importlib.util
import io
import json
import os
import sys
import types
import wave

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SERVER = os.path.join(_REPO, "sidecar", "moss_server.py")


@pytest.fixture
def server(tmp_path, monkeypatch):
    import numpy as np

    # transformers stub：只需要 server 用到的四個名字
    class _StoppingCriteria:
        pass

    tf = types.ModuleType("transformers")
    tf.AutoModelForCausalLM = object
    tf.AutoProcessor = object
    tf.StoppingCriteria = _StoppingCriteria
    tf.StoppingCriteriaList = list
    monkeypatch.setitem(sys.modules, "transformers", tf)

    sf = types.ModuleType("soundfile")

    def _read(path, dtype="float32"):
        with wave.open(path, "rb") as w:
            frames = w.readframes(w.getnframes())
            rate = w.getframerate()
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        return audio, rate

    sf.read = _read
    monkeypatch.setitem(sys.modules, "soundfile", sf)

    monkeypatch.setattr(
        sys, "argv", ["moss_server.py", "--model-dir", str(tmp_path), "--attn", "auto"],
    )
    spec = importlib.util.spec_from_file_location("moss_server_under_test", _SERVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.DEVICE = "cpu"
    return mod


@pytest.fixture
def tiny_wav(tmp_path):
    p = tmp_path / "tiny.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 1600)
    return str(p)


class _FakeTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return "[0.0][S01]你好[1.0]"


class _FakeProcessor:
    tokenizer = _FakeTokenizer()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        assert messages[0]["content"][0]["type"] == "audio"
        return "<prompt>"

    def __call__(self, text, audio, max_length, audio_kwargs, return_tensors):
        import torch

        assert len(audio) == 1 and audio[0].ndim == 1
        return _Inputs(torch.ones(1, 3, dtype=torch.long))


class _Inputs(dict):
    def __init__(self, ids):
        super().__init__(
            input_ids=ids, attention_mask=ids, input_features=ids,
            audio_feature_lengths=ids, audio_chunk_mapping=ids,
        )

    def to(self, device):
        return self


class _FakeModel:
    """逐 token 產生，每步呼叫 stopping criteria——模擬 generate 的取消語意。"""

    def __init__(self, n_tokens=5, on_step=None, raise_oom=False):
        self.n_tokens = n_tokens
        self.on_step = on_step
        self.raise_oom = raise_oom
        self.steps = 0

    def generate(self, input_ids, stopping_criteria, max_new_tokens, **kwargs):
        import torch

        if self.raise_oom:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        ids = input_ids
        for _ in range(min(self.n_tokens, max_new_tokens)):
            self.steps += 1
            ids = torch.cat([ids, torch.tensor([[7]])], dim=1)
            if self.on_step:
                self.on_step(self.steps)
            if any(bool(c(ids, None).all()) for c in stopping_criteria):
                break
        return ids


def _post(mod, path, body):
    handler = mod.Handler.__new__(mod.Handler)
    raw = json.dumps(body).encode()
    handler.path = path
    handler.rfile = io.BytesIO(raw)
    handler.headers = {"Content-Length": str(len(raw))}
    captured = {}
    handler._reply = lambda code, payload: captured.update(code=code, payload=payload)
    handler.do_POST()
    return captured


def test_resolve_attn(server, monkeypatch):
    import importlib.util as iu

    monkeypatch.setattr(iu, "find_spec", lambda name: object())
    assert server.resolve_attn("auto", use_gpu=True) == "flash_attention_2"
    monkeypatch.setattr(iu, "find_spec", lambda name: None)
    assert server.resolve_attn("auto", use_gpu=True) == "sdpa"
    assert server.resolve_attn("auto", use_gpu=False) == "sdpa"
    # FA2 只支援 CUDA：CPU 明確指定也退 sdpa
    assert server.resolve_attn("flash_attention_2", use_gpu=False) == "sdpa"
    assert server.resolve_attn("sdpa", use_gpu=True) == "sdpa"


def test_decode_flag_defaults_to_fast(server):
    """--decode 預設 fast（E08–E11 驗證後切換）；hf 為位元固定的保守路徑。"""
    assert server.ARGS.decode == "fast"
    assert server.DECODE_CHOICES == ("hf", "fast")


def test_fast_decode_dispatch_and_cancel_flag(server, tiny_wav, monkeypatch):
    """DECODE=fast 時 transcribe 走 _fast_generate，不呼叫 generate；取消旗標與 token 原樣回傳。"""
    import torch

    class _NoGenerate:
        def generate(self, *a, **k):
            raise AssertionError("fast 路徑不該呼叫 generate")

    server.MODEL = _NoGenerate()
    server.PROCESSOR = _FakeProcessor()
    server.DECODE = "fast"
    calls = []

    def fake_fast(inputs, prompt_len, max_new_tokens, req_id):
        calls.append((prompt_len, max_new_tokens, req_id))
        return torch.tensor([7, 7, 151645]), req_id == "cancel-me"

    monkeypatch.setattr(server, "_fast_generate", fake_fast)
    out = _post(server, "/transcribe", {"path": tiny_wav, "req_id": "r1", "max_new_tokens": 100})
    assert out["code"] == 200
    assert out["payload"] == {"text": "[0.0][S01]你好[1.0]", "cancelled": False}
    assert calls == [(3, 100, "r1")]
    out = _post(server, "/transcribe", {"path": tiny_wav, "req_id": "cancel-me", "max_new_tokens": 100})
    assert out["payload"]["cancelled"] is True


def test_release_endpoint_clears_fast_caches(server, monkeypatch):
    """/release：清掉預配置 cache 池；模型未載入回 503。CPU 模式下不碰 CUDA。"""
    server.MODEL = None
    assert _post(server, "/release", {})["code"] == 503
    server.MODEL = object()
    server._fast_caches[4096] = object()
    server.DEVICE = "cuda:0"
    called = []
    monkeypatch.setattr(server.torch.cuda, "empty_cache", lambda: called.append("empty"))
    server.DECODE = "hf"
    out = _post(server, "/release", {})
    assert out["code"] == 200 and out["payload"] == {"ok": True}
    assert server._fast_caches == {} and called == ["empty"]


def test_fast_cache_keeps_single_bucket(server, monkeypatch):
    """換桶時先釋放舊桶（含編譯結果），同桶重用並歸零。"""
    import types

    made = []

    class _Cache:
        def __init__(self, config, max_cache_len):
            self.max_cache_len = max_cache_len
            self.resets = 0
            made.append(max_cache_len)

        def reset(self):
            self.resets += 1

    tf = sys.modules["transformers"]
    tf.StaticCache = _Cache
    server.MODEL = types.SimpleNamespace(config=None)
    released = []
    monkeypatch.setattr(server, "_release_gpu_unlocked", lambda: released.append(True) or server._fast_caches.clear())
    a = server._fast_cache(4096)
    assert server._fast_cache(4096) is a and a.resets == 1 and released == []
    b = server._fast_cache(8192)
    assert released == [True] and list(server._fast_caches) == [8192] and b is not a
    server._fast_caches.clear()


def test_transcribe_completes_and_reports_not_cancelled(server, tiny_wav):
    server.MODEL = _FakeModel(n_tokens=5)
    server.PROCESSOR = _FakeProcessor()
    out = _post(server, "/transcribe", {"path": tiny_wav, "req_id": "r1", "max_new_tokens": 100})
    assert out["code"] == 200
    assert out["payload"] == {"text": "[0.0][S01]你好[1.0]", "cancelled": False}
    assert server.MODEL.steps == 5


def test_cancel_stops_generation_at_next_token(server, tiny_wav):
    """推論進行中收到 /cancel（同 req_id）→ 下一步就停，回傳 cancelled=true。"""
    server.PROCESSOR = _FakeProcessor()

    def on_step(step):
        if step == 2:
            assert _post(server, "/cancel", {"req_id": "r1"})["code"] == 200

    server.MODEL = _FakeModel(n_tokens=50, on_step=on_step)
    out = _post(server, "/transcribe", {"path": tiny_wav, "req_id": "r1", "max_new_tokens": 100})
    assert out["code"] == 200
    assert out["payload"]["cancelled"] is True
    assert server.MODEL.steps == 2


def test_cancel_with_other_req_id_is_ignored(server, tiny_wav):
    """早到／晚到或別的請求的 /cancel 不得影響本請求。"""
    server.PROCESSOR = _FakeProcessor()
    assert _post(server, "/cancel", {"req_id": "stale"})["code"] == 200
    server.MODEL = _FakeModel(n_tokens=4)
    out = _post(server, "/transcribe", {"path": tiny_wav, "req_id": "r2", "max_new_tokens": 100})
    assert out["payload"]["cancelled"] is False
    assert server.MODEL.steps == 4


def test_cancel_arriving_before_transcribe_takes_effect_on_first_step(server, tiny_wav):
    """/cancel 比 /transcribe 早到（監看執行緒搶先）→ 第一步就停。"""
    server.PROCESSOR = _FakeProcessor()
    _post(server, "/cancel", {"req_id": "early"})
    server.MODEL = _FakeModel(n_tokens=50)
    out = _post(server, "/transcribe", {"path": tiny_wav, "req_id": "early", "max_new_tokens": 100})
    assert out["payload"]["cancelled"] is True
    assert server.MODEL.steps == 1


def test_oom_maps_to_503_with_oom_flag_and_clears_cache(server, tiny_wav, monkeypatch):
    order = []
    monkeypatch.setattr(server.gc, "collect", lambda: order.append("gc"))
    monkeypatch.setattr(server.torch.cuda, "empty_cache", lambda: order.append("empty_cache"))
    server.PROCESSOR = _FakeProcessor()
    server.MODEL = _FakeModel(raise_oom=True)

    out = _post(server, "/transcribe", {"path": tiny_wav, "req_id": "r3", "max_new_tokens": 10})

    assert out["code"] == 503
    assert out["payload"]["oom"] is True
    assert order == ["gc", "empty_cache"]
    assert not server._infer_lock.locked()  # 例外路徑必須釋放推論鎖


def test_post_rejects_missing_file_and_unknown_path(server):
    server.MODEL = _FakeModel()
    server.PROCESSOR = _FakeProcessor()
    assert _post(server, "/transcribe", {"path": "/nope.wav", "req_id": "x"})["code"] == 400
    assert _post(server, "/other", {})["code"] == 404


def test_post_while_loading_is_503(server, tiny_wav):
    server.MODEL = None
    assert _post(server, "/transcribe", {"path": tiny_wav})["code"] == 503


# ---------- fast 解碼迴圈邊界 ----------

def _fast_loop_harness(server, scripted_tokens, eos=5, vocab=8):
    """用假 forward 跑真的 _fast_generate：scripted_tokens[i] 是第 i 步（含 prefill 為第 0 步）要輸出的 token。"""
    import types

    import torch

    tf = sys.modules["transformers"]

    class _Cache:
        def __init__(self, config, max_cache_len):
            self.max_cache_len = max_cache_len

        def reset(self):
            pass

    tf.StaticCache = _Cache
    calls = {"forward": 0}

    def logits_for(step):
        tok = scripted_tokens[min(step, len(scripted_tokens) - 1)]
        return types.SimpleNamespace(logits=torch.nn.functional.one_hot(torch.tensor([[tok]]), vocab).float())

    def prefill(**kw):
        return logits_for(0)

    def fast_forward(**kw):
        calls["forward"] += 1
        return logits_for(calls["forward"])

    server.MODEL = types.SimpleNamespace(config=None, generation_config=types.SimpleNamespace(eos_token_id=eos))
    server.MODEL.__call__ = prefill
    server.MODEL = type("M", (), {"config": None, "generation_config": types.SimpleNamespace(eos_token_id=eos),
                                  "__call__": staticmethod(prefill)})()
    server._fast_forward = fast_forward
    server._fast_seqlens = torch.zeros(1, dtype=torch.int32)
    server.DEVICE = "cpu"
    server._fast_caches.clear()
    inputs = {"input_ids": torch.ones(1, 3, dtype=torch.long), "input_features": None,
              "audio_feature_lengths": None, "audio_chunk_mapping": None}
    return inputs, calls


@pytest.mark.parametrize("eos_at, expect_len", [(0, 1), (1, 2), (16, 17), (17, 18)])
def test_fast_generate_stops_at_first_eos_including_prefill_token(server, eos_at, expect_len):
    scripted = [7] * 40
    scripted[eos_at] = 5
    inputs, calls = _fast_loop_harness(server, scripted)
    ids, cancelled = server._fast_generate(inputs, prompt_len=3, max_new_tokens=40, req_id="r")
    assert ids.tolist() == [7] * eos_at + [5]
    assert len(ids) == expect_len and not cancelled
    # 最多多跑一批（16 步）就該停，不可跑到上限
    assert calls["forward"] < eos_at + 17


def test_fast_generate_respects_max_new_tokens_and_cancel(server):
    inputs, calls = _fast_loop_harness(server, [7] * 100)
    ids, cancelled = server._fast_generate(inputs, prompt_len=3, max_new_tokens=17, req_id="r")
    assert len(ids) == 17 and calls["forward"] == 16 and not cancelled
    server._cancel_req_id = "r"
    inputs, calls = _fast_loop_harness(server, [7] * 100)
    ids, cancelled = server._fast_generate(inputs, prompt_len=3, max_new_tokens=100, req_id="r")
    assert cancelled and calls["forward"] == 0 and len(ids) == 0  # 取消早於 prefill：不跑
    server._cancel_req_id = None


def test_release_reports_failure_when_compiled_state_cannot_reset(server, monkeypatch):
    """已編譯過卻 reset 失敗 → /release 回 500，client 才會改走關閉 sidecar。"""
    import types

    server.MODEL = types.SimpleNamespace(forward=lambda **k: None)
    server.DEVICE = "cuda:0"
    server.DECODE = "fast"
    server._fast_compiled = True

    def boom():
        raise AssertionError("tls missing")

    monkeypatch.setattr(server.torch._dynamo, "reset", boom, raising=False)
    monkeypatch.setattr(server.torch.cuda, "empty_cache", lambda: None)
    out = _post(server, "/release", {})
    assert out["code"] == 500
    server._fast_compiled = False
    monkeypatch.setattr(server.torch, "compile", lambda *a, **k: None)
    out = _post(server, "/release", {})  # 未編譯過：斷言視為正常
    assert out["code"] == 200


def test_resolve_decode_falls_back_to_hf_without_cuda_or_flash_attn(server, monkeypatch):
    """預設 fast 不能讓沒裝 flash-attn 或沒 GPU 的人啟動失敗：退回 hf。"""
    assert server.resolve_decode("hf", True) == "hf"
    assert server.resolve_decode("fast", False) == "hf"
    monkeypatch.setattr(server.importlib.util, "find_spec", lambda name: None)
    assert server.resolve_decode("fast", True) == "hf"
    monkeypatch.setattr(server.importlib.util, "find_spec", lambda name: object())
    assert server.resolve_decode("fast", True) == "fast"


def test_apply_vram_budget_uses_free_minus_margin(server, monkeypatch):
    """上限 = 啟動時剩餘 − 保留額度（以整卡總量為分母）；額度 0 或剩餘不足則不設。"""
    calls = []
    monkeypatch.setattr(server.torch.cuda, "mem_get_info", lambda: (6 * 2**30, 8 * 2**30), raising=False)
    monkeypatch.setattr(server.torch.cuda, "set_per_process_memory_fraction",
                        lambda f: calls.append(f), raising=False)
    assert server.apply_vram_budget(0) == 0 and calls == []
    assert server.apply_vram_budget(7000) == 0 and calls == []  # 剩餘 6 GiB 扣不起 7000 MiB
    budget = server.apply_vram_budget(1024)
    assert budget == 5 * 2**30
    assert calls == [pytest.approx(5 / 8)]
