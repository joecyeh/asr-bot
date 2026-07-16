import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.vad as vad_mod
from src import transcriber
from src.asr_base import ASRResult, ASRSegment
from src.config import AppConfig
from src.vad import SpeechSegment


class FakeModel:
    """回傳固定結果的假 ASR 模型。"""

    def __init__(self, results=None, error=None):
        self._results = results or []
        self._error = error
        self.calls = 0

    def transcribe(self, audio, language=None, return_time_stamps=False):
        self.calls += 1
        if self._error:
            raise self._error
        return self._results


def _make_seg_file(tmp_path, name="seg.wav"):
    path = tmp_path / name
    path.write_bytes(b"fake")
    return str(path)


def test_transcribe_with_vad_passes_config_params(monkeypatch, tmp_path):
    captured = {}

    def fake_detect(wav_path, **kwargs):
        captured.update(kwargs)
        return [SpeechSegment(1.0, 3.0)]

    seg_file = _make_seg_file(tmp_path)
    monkeypatch.setattr(vad_mod, "detect_speech_segments", fake_detect)
    monkeypatch.setattr(vad_mod, "extract_segment", lambda *a, **k: seg_file)

    model = FakeModel(results=[ASRResult(text="你好", language="zh")])
    config = AppConfig(vad_threshold=0.3, vad_min_speech_duration_ms=300)

    transcriber._transcribe_with_vad(model, "dummy.wav", config)

    assert captured["threshold"] == 0.3
    assert captured["min_speech_duration_ms"] == 300
    assert captured["max_segment_duration_sec"] == config.vad_max_segment_duration_sec


def test_transcribe_with_vad_keeps_text_without_timestamps(monkeypatch, tmp_path):
    """模型只回文字沒回時間戳時，文字不能從 formatted_text 消失。"""
    monkeypatch.setattr(
        vad_mod, "detect_speech_segments",
        lambda wav_path, **kwargs: [SpeechSegment(2.0, 5.0)],
    )
    seg_file = _make_seg_file(tmp_path)
    monkeypatch.setattr(vad_mod, "extract_segment", lambda *a, **k: seg_file)

    model = FakeModel(results=[ASRResult(text="每天要吃兩次", language="zh")])
    config = AppConfig()

    result = transcriber._transcribe_with_vad(model, "dummy.wav", config)

    assert "每天要吃兩次" in result.formatted_text
    # fallback 時間戳應對齊 VAD 段落
    assert result.time_stamps[0].start_time == 2.0
    assert result.time_stamps[0].end_time == 5.0


def test_transcribe_with_vad_cleans_segment_file_on_error(monkeypatch, tmp_path):
    """任一段轉錄失敗，該段暫存檔也必須被清除。"""
    monkeypatch.setattr(
        vad_mod, "detect_speech_segments",
        lambda wav_path, **kwargs: [SpeechSegment(0.0, 2.0)],
    )
    seg_file = _make_seg_file(tmp_path)
    monkeypatch.setattr(vad_mod, "extract_segment", lambda *a, **k: seg_file)

    model = FakeModel(error=RuntimeError("CUDA OOM"))
    config = AppConfig()

    with pytest.raises(RuntimeError):
        transcriber._transcribe_with_vad(model, "dummy.wav", config)

    assert not os.path.exists(seg_file)


def test_compute_segment_padding_converges_on_small_gaps():
    segments = [
        SpeechSegment(0.0, 10.0),
        SpeechSegment(10.2, 20.0),   # 與前段間距 0.2s
        SpeechSegment(25.0, 30.0),   # 與前段間距 5s
    ]
    pad = 0.4

    pre0, post0 = transcriber._compute_segment_padding(0, segments, pad)
    pre1, post1 = transcriber._compute_segment_padding(1, segments, pad)
    pre2, post2 = transcriber._compute_segment_padding(2, segments, pad)

    assert (pre0, post0) == pytest.approx((0.4, 0.1))   # 首段起點吃滿；與後段共享 0.2s gap
    assert (pre1, post1) == pytest.approx((0.1, 0.4))   # 與後段間距 5s，吃滿上限
    assert (pre2, post2) == pytest.approx((0.4, 0.4))   # 末段終點吃滿


def test_join_texts_separates_ascii_words_but_not_chinese():
    assert transcriber._join_texts(["hello", "world"]) == "hello world"
    assert transcriber._join_texts(["今天天氣很好", "對啊超熱的"]) == "今天天氣很好對啊超熱的"
    assert transcriber._join_texts(["先用okay", "So然後"]) == "先用okay So然後"
    assert transcriber._join_texts([]) == ""


def test_compute_segment_padding_zero_gap_gets_zero_padding():
    """gap=0（硬切邊界）時 padding 為 0——此行為由 Silero 靜音切點避免觸發。"""
    segments = [SpeechSegment(0.0, 20.0), SpeechSegment(20.0, 25.0)]
    _, post0 = transcriber._compute_segment_padding(0, segments, 0.4)
    pre1, _ = transcriber._compute_segment_padding(1, segments, 0.4)
    assert post0 == 0.0
    assert pre1 == 0.0


def test_is_hallucination_loop_detects_repetition():
    # Breeze 實際輸出過的幻覺型態
    assert transcriber._is_hallucination_loop("冰淇淋冰淇淋" + "冰" * 100)
    assert transcriber._is_hallucination_loop("呵呵" + "笑" * 90)
    assert transcriber._is_hallucination_loop("謝謝觀看" * 8)


def test_is_hallucination_loop_keeps_normal_speech():
    # 台灣口語常見的自然重複不可誤殺
    assert not transcriber._is_hallucination_loop("對對對就是這樣")
    assert not transcriber._is_hallucination_loop("哈哈哈哈好好笑")
    assert not transcriber._is_hallucination_loop("每天要吃兩次藥，吃完要observe一下")
    assert not transcriber._is_hallucination_loop("好好好，沒問題沒問題")


def test_separation_catastrophic_gate(monkeypatch):
    """混音 VAD 覆蓋驟減(<50% 且差 >30s)才回退;正常略縮不觸發。"""
    import src.vad as vad_mod

    class _L:
        def info(self, *a): pass
        def warning(self, *a): pass

    def fake_detect(path, **kw):
        cov = {"mix_bad.wav": 40.0, "mix_ok.wav": 200.0, "orig.wav": 240.0}[path]
        return [SpeechSegment(0.0, cov)]

    monkeypatch.setattr(vad_mod, "detect_speech_segments", fake_detect)
    config = AppConfig()
    assert transcriber._separation_catastrophic("mix_bad.wav", "orig.wav", config, _L())
    assert not transcriber._separation_catastrophic("mix_ok.wav", "orig.wav", config, _L())


def test_retry_uses_fallback_wav(monkeypatch, tmp_path):
    """分離開啟時,重試必須改用原音(fallback_wav)而非原本的混音。"""
    used_paths = []

    def fake_extract(wav_path, *a, **kw):
        used_paths.append(wav_path)
        p = tmp_path / f"seg{len(used_paths)}.wav"
        p.write_bytes(b"x")
        return str(p)

    import src.vad as vad_mod
    monkeypatch.setattr(vad_mod, "extract_segment", fake_extract)

    class EmptyThenText:
        calls = 0
        def transcribe(self, audio, language=None, return_time_stamps=False):
            EmptyThenText.calls += 1
            text = "" if EmptyThenText.calls == 1 else "原音聽到了"
            return [ASRResult(text=text, language="zh")]

    class _L:
        def info(self, *a): pass
        def warning(self, *a): pass

    segs = [SpeechSegment(0.0, 5.0)]
    result = transcriber._transcribe_segment_with_retry(
        EmptyThenText(), "mix.wav", AppConfig(), segs, 0,
        base_pad_sec=0.4, logger=_L(), label="t", fallback_wav="orig.wav",
    )
    assert result.text == "原音聽到了"
    assert used_paths == ["mix.wav", "orig.wav"]
