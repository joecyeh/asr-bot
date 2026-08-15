import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.breeze_model import BreezeCT2Model, load_breeze_model
from src.config import AppConfig, SUPPORTED_ENGINES


class _SpyLogger:
    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass

    def debug(self, *a, **k):
        pass


def _seg(text, start, end):
    return SimpleNamespace(text=text, start=start, end=end)


class _FakeWhisperModel:
    """記錄建構參數與 transcribe 呼叫的假 CT2 模型。"""

    instances = []

    def __init__(self, model_id, **kwargs):
        self.model_id = model_id
        self.kwargs = kwargs
        self.transcribe_calls = []
        self.segments = []
        _FakeWhisperModel.instances.append(self)

    def transcribe(self, audio, **kwargs):
        self.transcribe_calls.append((audio, kwargs))
        return iter(self.segments), SimpleNamespace(language="zh")


def _make_model(monkeypatch, device="cuda:0", compute_type="float16"):
    """建出掛假 faster_whisper 的 BreezeCT2Model。"""
    _FakeWhisperModel.instances = []
    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        SimpleNamespace(WhisperModel=_FakeWhisperModel),
    )
    # 測試不做 nvidia 函式庫預載
    import src.breeze_model as bm

    monkeypatch.setattr(bm, "_preload_nvidia_libs", lambda logger: None)

    config = AppConfig()
    config.device = device
    config.breeze_compute_type = compute_type

    model = BreezeCT2Model.__new__(BreezeCT2Model)
    model._config = config
    model._logger = _SpyLogger()
    model._model = None
    model._load()
    return model


def test_breeze_registered_in_supported_engines():
    assert "breeze" in SUPPORTED_ENGINES


def test_preload_nvidia_libs_survives_namespace_package(monkeypatch, tmp_path):
    """部分 torch 版本的 nvidia wheels 是 namespace package（__file__=None），
    預載不得拋 TypeError（會炸掉整個模型載入）。"""
    import types

    import src.breeze_model as bm

    ns = types.ModuleType("nvidia")
    ns.__file__ = None
    ns.__path__ = [str(tmp_path)]
    (tmp_path / "cublas" / "lib").mkdir(parents=True)
    (tmp_path / "cublas" / "lib" / "libfake.so.12").write_bytes(b"not a real so")

    monkeypatch.setitem(sys.modules, "nvidia", ns)
    monkeypatch.setattr(bm, "_nvidia_libs_loaded", False)

    bm._preload_nvidia_libs(_SpyLogger())  # 不得拋例外（假 .so 載入失敗會被吞掉）


def test_transcribe_preserves_space_at_ascii_boundaries(monkeypatch, tmp_path):
    """中英夾雜：英數字交界要補空格，不可黏成 Helloworld。"""
    model = _make_model(monkeypatch)
    model._model.segments = [
        _seg(" Hello", 0.0, 1.0),
        _seg(" world", 1.0, 2.0),
        _seg(" 你好", 2.0, 3.0),
    ]
    audio = tmp_path / "seg.wav"
    audio.write_bytes(b"audio")

    results = model.transcribe(str(audio))

    assert results[0].text == "Hello world你好"


def test_load_maps_cuda_device_and_compute_type(monkeypatch):
    model = _make_model(monkeypatch, device="cuda:0", compute_type="float16")

    fake = _FakeWhisperModel.instances[0]
    assert fake.model_id == "paulpengtw/faster-whisper-Breeze-ASR-26"
    assert fake.kwargs["device"] == "cuda"
    assert fake.kwargs["device_index"] == 0
    assert fake.kwargs["compute_type"] == "float16"
    assert model._model is fake


def test_load_downgrades_float16_on_cpu(monkeypatch):
    """CT2 在 CPU 不支援 float16，未明確覆寫時應自動退 int8。"""
    _make_model(monkeypatch, device="cpu", compute_type="float16")

    fake = _FakeWhisperModel.instances[0]
    assert fake.kwargs["device"] == "cpu"
    assert fake.kwargs["compute_type"] == "int8"


def test_transcribe_joins_text_and_maps_timestamps(monkeypatch, tmp_path):
    model = _make_model(monkeypatch)
    model._model.segments = [
        _seg(" 今天帶茉茉來看診", 0.0, 2.5),
        _seg(" 從昨天開始吐", 2.5, 4.0),
        _seg("   ", 4.0, 4.2),  # 空白段應被略過
    ]
    audio = tmp_path / "seg.wav"
    audio.write_bytes(b"audio")

    results = model.transcribe(str(audio), return_time_stamps=True)

    assert len(results) == 1
    r = results[0]
    assert r.text == "今天帶茉茉來看診從昨天開始吐"
    assert r.language == "zh"
    assert [(ts.text, ts.start_time, ts.end_time) for ts in r.time_stamps] == [
        ("今天帶茉茉來看診", 0.0, 2.5),
        ("從昨天開始吐", 2.5, 4.0),
    ]
    # bot 管線已有 VAD，模型內建 VAD 必須關閉
    _, kwargs = model._model.transcribe_calls[0]
    assert kwargs["vad_filter"] is False
    assert kwargs["language"] == "zh"


def test_transcribe_without_timestamps_returns_none(monkeypatch, tmp_path):
    model = _make_model(monkeypatch)
    model._model.segments = [_seg("你好", 0.0, 1.0)]
    audio = tmp_path / "seg.wav"
    audio.write_bytes(b"audio")

    results = model.transcribe(str(audio), return_time_stamps=False)

    assert results[0].text == "你好"
    assert results[0].time_stamps is None


def test_transcribe_reloads_after_close(monkeypatch, tmp_path):
    """close()（閒置釋放）後下一次轉錄必須自動重載模型並成功回傳。"""
    model = _make_model(monkeypatch)
    model.close()
    assert model._model is None

    audio = tmp_path / "next.wav"
    audio.write_bytes(b"audio")
    results = model.transcribe(str(audio))

    assert len(_FakeWhisperModel.instances) == 2  # 重新載入了一次
    assert results[0].text == ""  # 新假模型無段落，回空文字而非炸掉
