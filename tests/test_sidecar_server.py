"""sidecar/firered_server.py 的介面契約測試。

模組在 import 時解析 argv 並載入 FireRed 官方套件,故以 stub 套件 +
動態載入的方式建立可測環境;MODEL 以假物件替換,不載真模型。
"""
import importlib.util
import io
import json
import os
import sys
import wave

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SERVER = os.path.join(_REPO, "sidecar", "firered_server.py")

_STUBS = {
    "fireredasr2/__init__.py": "",
    "fireredasr2/asr.py": (
        "class FireRedAsr2:\n"
        "    def __init__(self, *a, **k):\n        pass\n"
        "class FireRedAsr2Config:\n"
        "    def __init__(self, *a, **k):\n        pass\n"
    ),
    "fireredasr2/data/__init__.py": "",
    "fireredasr2/data/asr_feat.py": (
        "class ASRFeatExtractor:\n"
        "    def __init__(self, *a, **k):\n        pass\n"
    ),
    "fireredasr2/models/__init__.py": "",
    "fireredasr2/models/fireredasr_aed.py": (
        "class FireRedAsrAed:\n"
        "    @staticmethod\n"
        "    def from_args(*a, **k):\n        return FireRedAsrAed()\n"
    ),
    "fireredasr2/tokenizer/__init__.py": "",
    "fireredasr2/tokenizer/aed_tokenizer.py": (
        "class ChineseCharEnglishSpmTokenizer:\n"
        "    def __init__(self, *a, **k):\n        pass\n"
    ),
}


@pytest.fixture
def server(tmp_path, monkeypatch):
    stub_dir = tmp_path / "stub"
    for rel, content in _STUBS.items():
        p = stub_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    monkeypatch.setattr(
        sys, "argv",
        ["firered_server.py", "--code-dir", str(stub_dir), "--model-dir", str(tmp_path)],
    )
    # server 模組 import 時會 sys.path.insert(code_dir) 並 import fireredasr2 stub;
    # teardown 還原兩者,避免 stub 洩漏到其他測試(sys.modules 順序相依陷阱)
    path_snapshot = list(sys.path)
    spec = importlib.util.spec_from_file_location("firered_server_under_test", _SERVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    yield mod
    sys.path[:] = path_snapshot
    for name in [n for n in sys.modules if n == "fireredasr2" or n.startswith("fireredasr2.")]:
        sys.modules.pop(name, None)


@pytest.fixture
def tiny_wav(tmp_path):
    """0.1 秒 16k 單聲道靜音 wav。"""
    p = tmp_path / "tiny.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 1600)
    return str(p)


class _FakeModel:
    def __init__(self, results):
        self._results = results

    def transcribe(self, uttids, batches):
        return self._results


def _run_post(mod, body: dict):
    """不開真 socket,直接驅動 Handler.do_POST,攔截 _reply。"""
    handler = mod.Handler.__new__(mod.Handler)
    raw = json.dumps(body).encode()
    handler.path = "/transcribe"
    handler.rfile = io.BytesIO(raw)
    handler.headers = {"Content-Length": str(len(raw))}
    captured = {}

    def fake_reply(code, payload):
        captured["code"] = code
        captured["payload"] = payload

    handler._reply = fake_reply
    handler.do_POST()
    return captured


def test_empty_result_list_raises_infra_error(server, tiny_wav):
    """runtime 吞例外回空列表 → 必須拋基礎設施錯誤,不可回空字串。"""
    server.MODEL = _FakeModel([])
    with pytest.raises(server.TranscribeInfraError):
        server.transcribe_path(tiny_wav)


def test_legit_silence_returns_empty_text(server, tiny_wav):
    """合法靜音(有一筆結果、文字為空)維持回空字串。"""
    server.MODEL = _FakeModel([{"text": ""}])
    assert server.transcribe_path(tiny_wav) == ""


def test_post_maps_infra_error_to_503(server, tiny_wav):
    server.MODEL = _FakeModel([])
    out = _run_post(server, {"path": tiny_wav})
    assert out["code"] == 503
    assert "error" in out["payload"]


def test_post_normal_result_is_200(server, tiny_wav):
    server.MODEL = _FakeModel([{"text": "你好"}])
    out = _run_post(server, {"path": tiny_wav})
    assert out["code"] == 200
    assert out["payload"] == {"text": "你好"}


def test_gpu_oom_fallback_cleans_up_before_cpu_load(server, monkeypatch):
    """GPU 載入 OOM → 先離開例外情境清理(gc+empty_cache),再載 CPU 模型。"""
    import torch

    order = []

    def fake_load(model_dir, use_gpu):
        order.append(f"load(gpu={use_gpu})")
        if use_gpu:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return "cpu-model"

    monkeypatch.setattr(server, "load_aed_low_ram", fake_load)
    monkeypatch.setattr(server.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(server.gc, "collect", lambda: order.append("gc"))
    monkeypatch.setattr(
        server.torch.cuda, "empty_cache", lambda: order.append("empty_cache")
    )

    server._load_model()

    assert server.MODEL == "cpu-model"
    assert server.DEVICE == "cpu"
    # 清理必須發生在 CPU 載入之前
    assert order.index("gc") < order.index("load(gpu=False)")
    assert order.index("empty_cache") < order.index("load(gpu=False)")


def test_empty_result_retries_with_cache_clear_before_503(server, tiny_wav, monkeypatch):
    """暫態 OOM 被 runtime 吞成空列表 → 清快取重試一次可救回;不可一次就 503。"""
    order = []

    class _FlakyModel:
        calls = 0

        def transcribe(self, uttids, batches):
            _FlakyModel.calls += 1
            order.append(f"call{_FlakyModel.calls}")
            return [] if _FlakyModel.calls == 1 else [{"text": "救回"}]

    monkeypatch.setattr(server.gc, "collect", lambda: order.append("gc"))
    monkeypatch.setattr(
        server.torch.cuda, "empty_cache", lambda: order.append("empty_cache")
    )
    monkeypatch.setattr(server.torch.cuda, "is_available", lambda: True)

    server.MODEL = _FlakyModel()
    assert server.transcribe_path(tiny_wav) == "救回"
    assert _FlakyModel.calls == 2
    assert order.index("gc") > order.index("call1")
    assert order.index("gc") < order.index("call2")  # 清理要在兩次呼叫之間
