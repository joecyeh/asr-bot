import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.vad as vad_mod
from src import transcriber
from src.asr_base import ASRSegment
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


def test_join_texts_separates_ascii_words_but_not_chinese():
    assert transcriber._join_texts(["hello", "world"]) == "hello world"
    assert transcriber._join_texts(["今天天氣很好", "對啊超熱的"]) == "今天天氣很好對啊超熱的"
    assert transcriber._join_texts(["先用okay", "So然後"]) == "先用okay So然後"
    assert transcriber._join_texts([]) == ""


def test_is_hallucination_loop_detects_repetition():
    # Hallucination patterns seen in real transcripts
    assert transcriber._is_hallucination_loop("冰淇淋冰淇淋" + "冰" * 100)
    assert transcriber._is_hallucination_loop("呵呵" + "笑" * 90)
    assert transcriber._is_hallucination_loop("謝謝觀看" * 8)


def test_is_hallucination_loop_keeps_normal_speech():
    # 台灣口語常見的自然重複不可誤殺
    assert not transcriber._is_hallucination_loop("對對對就是這樣")
    assert not transcriber._is_hallucination_loop("哈哈哈哈好好笑")
    assert not transcriber._is_hallucination_loop("每天要吃兩次藥，吃完要observe一下")
    assert not transcriber._is_hallucination_loop("好好好，沒問題沒問題")


def test_separation_catastrophic_gate():
    """混音 VAD 覆蓋驟減(<50% 且差 >30s)才回退;正常略縮不觸發。"""

    class _L:
        def info(self, *a): pass
        def warning(self, *a): pass

    assert transcriber._separation_catastrophic(40.0, 240.0, _L())
    assert not transcriber._separation_catastrophic(200.0, 240.0, _L())


def test_separation_catastrophic_short_file_total_loss():
    """短檔整段被錯殺:損失 20s 雖 <30s 絕對值,仍須按比例觸發回退。"""

    class _L:
        def info(self, *a): pass
        def warning(self, *a): pass

    assert transcriber._separation_catastrophic(0.0, 20.0, _L())


def test_separation_catastrophic_long_file_unchanged():
    """長檔小幅縮減不觸發(維持原行為:損失 20s < 30s)。"""

    class _L:
        def info(self, *a): pass
        def warning(self, *a): pass

    assert not transcriber._separation_catastrophic(1380.0, 1400.0, _L())


# =====================================================
# 引擎自帶語者分離（MOSS）路由
# =====================================================

class _SelfDiarizingModel:
    """有 transcribe_long 的假引擎：整檔一次回傳帶語者的段落。"""

    def __init__(self, segments):
        self._segments = segments
        self.calls = []

    def transcribe_long(self, wav_path, cancel_event=None, speech=None, on_progress=None):
        self.calls.append((wav_path, cancel_event))
        self.speech = speech
        self.on_progress = on_progress
        return self._segments

    def transcribe(self, *a, **k):
        raise AssertionError("自帶切段的引擎不該走逐段 transcribe")


def test_transcribe_file_routes_self_diarizing_engine(monkeypatch, tmp_path):
    """An engine with transcribe_long gets the whole file, no VAD here, and the output has speaker labels."""
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"fake")
    monkeypatch.setattr(
        vad_mod, "detect_speech_segments",
        lambda *a, **k: pytest.fail("不該呼叫 VAD 逐段路徑"),
    )
    model = _SelfDiarizingModel([
        ASRSegment(text="你好", start_time=1.0, end_time=2.0, speaker="Speaker 1"),
        ASRSegment(text="Hi", start_time=2.5, end_time=3.0, speaker="Speaker 2"),
    ])
    config = AppConfig()
    import threading

    cancel = threading.Event()
    result = transcriber.transcribe_file(model, str(wav), config, cancel_event=cancel)

    assert model.calls == [(str(wav), cancel)]  # cancel_event 要原樣傳給引擎
    assert result.text == "你好Hi"
    assert result.language == "zh"
    assert result.formatted_text.splitlines() == [
        "[Speaker 1] [00:01 - 00:02]  你好",
        "[Speaker 2] [00:02 - 00:03]  Hi",
    ]


def test_transcribe_file_self_diarizing_without_timestamps_keeps_speakers(monkeypatch, tmp_path):
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"fake")
    model = _SelfDiarizingModel([
        ASRSegment(text="你好", start_time=1.0, end_time=2.0, speaker="Speaker 1"),
    ])
    config = AppConfig(enable_timestamps=False)

    result = transcriber.transcribe_file(model, str(wav), config)

    assert result.formatted_text == "[Speaker 1]  你好"


def test_transcribe_file_self_diarizing_empty_result(tmp_path):
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"fake")
    result = transcriber.transcribe_file(_SelfDiarizingModel([]), str(wav), AppConfig())
    assert result.text == "" and result.formatted_text == ""


# =====================================================
# 遠端引擎：整檔交給 transcribe_remote，本機不做前處理
# =====================================================

def test_remote_engine_gets_original_file_without_local_preprocessing(monkeypatch, tmp_path):
    import threading

    import src.audio_utils as audio_mod

    def forbidden(*a, **k):
        raise AssertionError("遠端引擎不可在本機轉檔或人聲分離")

    monkeypatch.setattr(transcriber, "convert_to_wav", forbidden)
    monkeypatch.setattr(audio_mod, "convert_to_wav_hq", forbidden)
    monkeypatch.setattr(audio_mod, "separate_vocals", forbidden)
    expected = transcriber.TranscriptResult(text="遠端結果")

    class _Remote:
        def transcribe_remote(self, file_path, cancel_event=None, on_progress=None):
            self.args = (file_path, cancel_event, on_progress)
            return expected

    remote = _Remote()
    audio = tmp_path / "會議.m4a"
    audio.write_bytes(b"m4a")
    cancel = threading.Event()

    def progress(text):
        return None

    result = transcriber.transcribe_file(
        remote, str(audio), AppConfig(enable_vocal_separation=True),
        cancel_event=cancel, on_progress=progress,
    )

    assert result is expected
    assert remote.args == (str(audio), cancel, progress)


# =====================================================
# Segments to transcript (shared by the container pipeline and the remote client)
# =====================================================

def test_result_from_segments_merges_text_and_labels_speakers():
    segments = [
        ASRSegment(text="你好", start_time=1.0, end_time=2.0, speaker="Speaker 1"),
        ASRSegment(text="Hi", start_time=2.5, end_time=3.0, speaker="Speaker 2"),
    ]

    result = transcriber.result_from_segments(segments, AppConfig())

    assert result.text == "你好Hi"
    assert result.language == "zh"
    assert result.time_stamps == segments
    assert result.formatted_text.splitlines() == [
        "[Speaker 1] [00:01 - 00:02]  你好",
        "[Speaker 2] [00:02 - 00:03]  Hi",
    ]


def test_result_from_segments_without_timestamps_keeps_speakers():
    segments = [ASRSegment(text="你好", start_time=1.0, end_time=2.0, speaker="Speaker 1")]

    result = transcriber.result_from_segments(segments, AppConfig(enable_timestamps=False))

    assert result.formatted_text == "[Speaker 1]  你好"


def test_result_from_segments_empty_is_empty_result():
    result = transcriber.result_from_segments([], AppConfig())

    assert result.text == "" and result.formatted_text == ""


# =====================================================
# 人聲分離：VAD 重用、sidecar 背景啟動
# =====================================================

class _SeparationHarness:
    """把 transcribe_file 的人聲分離流程換成假件，記錄 VAD 呼叫與引擎收到的段落。"""

    def __init__(self, monkeypatch, tmp_path, coverage, converted=True):
        import src.audio_utils as audio_mod

        self.vad_calls = []
        self.events = []
        self.coverage = coverage  # path → 覆蓋秒數
        # converted=True：輸入經 ffmpeg 轉成 16k（is_temp），背景原音 VAD 對 src16 做
        self.src16 = None
        if converted:
            src16 = tmp_path / "src16.wav"
            src16.write_bytes(b"s16")
            self.src16 = str(src16)
            monkeypatch.setattr(transcriber, "convert_to_wav", lambda p: self.src16)
        hq = tmp_path / "hq.wav"
        hq.write_bytes(b"hq")
        mix = tmp_path / "mix.wav"
        mix.write_bytes(b"mix")
        orig = tmp_path / "orig.wav"
        orig.write_bytes(b"orig")
        self.mix, self.orig = str(mix), str(orig)

        monkeypatch.setattr(audio_mod, "convert_to_wav_hq", lambda p: str(hq))

        def fake_separate(hq_wav, python, model, mix_ratio):
            self.events.append("demucs")
            return self.mix, self.orig

        monkeypatch.setattr(audio_mod, "separate_vocals", fake_separate)

        def fake_detect(path, config):
            self.vad_calls.append(path)
            covered = self.coverage[path]
            return [SpeechSegment(0.0, covered)] if covered > 0 else []

        monkeypatch.setattr(transcriber, "_detect_speech", fake_detect)

    def make_model(self, segments, release_gpu=False):
        harness = self
        model = _SelfDiarizingModel(segments)
        model.close = lambda: harness.events.append("close")
        model.start_in_background = lambda: harness.events.append("start_bg")
        if release_gpu:
            model.release_gpu = lambda: harness.events.append("release_gpu")
        return model


def test_separation_reuses_vad_and_starts_sidecar_in_background(monkeypatch, tmp_path):
    """
    One VAD each on the mix and the original, and the mix's segments go to the engine;
    the sidecar starts in the background right after Demucs.

    An engine without release_gpu is not closed before Demucs.
    """
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"fake")
    h = _SeparationHarness(monkeypatch, tmp_path, coverage={})
    h.coverage[h.src16] = 100.0
    h.coverage[h.mix] = 95.0
    model = h.make_model([ASRSegment(text="你好", start_time=1.0, end_time=2.0, speaker="Speaker 1")])

    result = transcriber.transcribe_file(model, str(wav), AppConfig(enable_vocal_separation=True))

    assert result.text == "你好"
    assert sorted(h.vad_calls) == sorted([h.src16, h.mix])
    assert model.calls[0][0] == h.mix
    assert model.speech == [SpeechSegment(0.0, 95.0)]
    assert h.events == ["demucs", "start_bg"]


def _separation_run(monkeypatch, tmp_path, on_progress):
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"fake")
    h = _SeparationHarness(monkeypatch, tmp_path, coverage={})
    h.coverage[h.src16] = 100.0
    h.coverage[h.mix] = 95.0
    model = h.make_model([ASRSegment(text="你好", start_time=1.0, end_time=2.0, speaker="Speaker 1")])
    return transcriber.transcribe_file(
        model, str(wav), AppConfig(enable_vocal_separation=True), on_progress=on_progress
    )


def test_progress_reports_conversion_separation_and_recognition_in_order(monkeypatch, tmp_path):
    stages = []

    _separation_run(monkeypatch, tmp_path, stages.append)

    keywords = ["轉檔", "人聲分離", "語音辨識"]
    positions = [
        next(i for i, text in enumerate(stages) if keyword in text) for keyword in keywords
    ]
    assert positions == sorted(positions)


def test_progress_callback_reaches_self_diarizing_engine(tmp_path):
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"fake")
    model = _SelfDiarizingModel([ASRSegment(text="x", start_time=0.0, end_time=1.0, speaker="Speaker 1")])
    stages = []

    transcriber.transcribe_file(model, str(wav), AppConfig(), on_progress=stages.append)

    model.on_progress("語音辨識 第 1／1 段")
    assert stages[-1] == "語音辨識 第 1／1 段"


def test_failing_progress_callback_does_not_stop_transcription(monkeypatch, tmp_path):
    def broken(text):
        raise RuntimeError("telegram down")

    result = _separation_run(monkeypatch, tmp_path, broken)

    assert result.text == "你好"


def test_separation_prefers_release_gpu_over_close(monkeypatch, tmp_path):
    """An engine with release_gpu (MOSS) only releases VRAM before Demucs, never close()."""
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"fake")
    h = _SeparationHarness(monkeypatch, tmp_path, coverage={})
    h.coverage[h.src16] = 100.0
    h.coverage[h.mix] = 95.0
    model = h.make_model([ASRSegment(text="x", start_time=0.0, end_time=1.0, speaker="Speaker 1")], release_gpu=True)

    transcriber.transcribe_file(model, str(wav), AppConfig(enable_vocal_separation=True))

    assert h.events == ["release_gpu", "demucs", "start_bg"]


def test_separation_catastrophic_reuses_original_vad(monkeypatch, tmp_path):
    """災難回退：引擎拿到原音檔與對原音算的段落，不再跑第三次 VAD。"""
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"fake")
    h = _SeparationHarness(monkeypatch, tmp_path, coverage={})
    h.coverage[h.src16] = 240.0
    h.coverage[h.mix] = 40.0
    model = h.make_model([ASRSegment(text="原音", start_time=1.0, end_time=2.0, speaker="Speaker 1")])

    transcriber.transcribe_file(model, str(wav), AppConfig(enable_vocal_separation=True))

    assert len(h.vad_calls) == 2
    assert model.calls[0][0] == h.src16
    assert model.speech == [SpeechSegment(0.0, 240.0)]


def test_empty_mix_on_converted_input_reuses_background_vad(monkeypatch, tmp_path):
    """Mix VAD finds nothing on a converted input: the converted 16k original and its background VAD go to the engine."""
    wav = tmp_path / "in.m4a"
    wav.write_bytes(b"fake")
    h = _SeparationHarness(monkeypatch, tmp_path, coverage={})
    original_speech = [SpeechSegment(1.0, 4.0), SpeechSegment(6.0, 9.0)]

    def fake_detect(path, config):
        h.vad_calls.append(path)
        return list(original_speech) if path == h.src16 else []

    monkeypatch.setattr(transcriber, "_detect_speech", fake_detect)
    model = h.make_model([ASRSegment(text="原音", start_time=1.0, end_time=2.0, speaker="Speaker 1")])

    result = transcriber.transcribe_file(model, str(wav), AppConfig(enable_vocal_separation=True))

    assert model.calls[0][0] == h.src16
    assert model.speech == original_speech
    assert len(h.vad_calls) == 2
    assert result.text == "原音"


def test_empty_mix_on_raw_wav_input_falls_back_and_lets_engine_detect(monkeypatch, tmp_path):
    """Mix VAD finds nothing on a raw .wav upload: the original file goes to the engine with speech=None."""
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"fake")
    h = _SeparationHarness(monkeypatch, tmp_path, coverage={}, converted=False)
    h.coverage[h.orig] = 100.0
    h.coverage[h.mix] = 0.0
    model = h.make_model([ASRSegment(text="原音", start_time=1.0, end_time=2.0, speaker="Speaker 1")])

    result = transcriber.transcribe_file(model, str(wav), AppConfig(enable_vocal_separation=True))

    assert model.calls[0][0] == str(wav)
    assert model.speech is None
    assert result.text == "原音"


def test_empty_mix_and_original_reports_no_speech(monkeypatch, tmp_path):
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"fake")
    h = _SeparationHarness(monkeypatch, tmp_path, coverage={})
    h.coverage[h.src16] = 0.0
    h.coverage[h.mix] = 0.0
    model = h.make_model([ASRSegment(text="x", start_time=0.0, end_time=1.0, speaker="Speaker 1")])
    detect_all = model.transcribe_long

    def transcribe_long(wav_path, cancel_event=None, speech=None, on_progress=None):
        segments = detect_all(wav_path, cancel_event, speech, on_progress)
        return [] if speech == [] else segments

    model.transcribe_long = transcribe_long

    result = transcriber.transcribe_file(model, str(wav), AppConfig(enable_vocal_separation=True))

    assert result.text == ""
    assert result.formatted_text == ""


def test_separation_vad_failure_passes_and_lets_engine_detect(monkeypatch, tmp_path):
    """品質檢查的 VAD 失敗 → 視為通過、用混音，但段落交 None 讓引擎自己算。"""
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"fake")
    h = _SeparationHarness(monkeypatch, tmp_path, coverage={})

    def boom(path, config):
        raise RuntimeError("vad broken")

    monkeypatch.setattr(transcriber, "_detect_speech", boom)
    model = h.make_model([ASRSegment(text="x", start_time=0.0, end_time=1.0, speaker="Speaker 1")])

    transcriber.transcribe_file(model, str(wav), AppConfig(enable_vocal_separation=True))

    assert model.calls[0][0] == h.mix
    assert model.speech is None


def test_separation_failure_waits_for_background_vad_and_reuses_it(monkeypatch, tmp_path):
    """Demucs 失敗：不可讓下游與還在跑的原音 VAD 同時用 Silero；等它做完並重用（asr_wav 就是 source_wav）。"""
    import threading

    import src.audio_utils as audio_mod

    wav = tmp_path / "in.m4a"
    wav.write_bytes(b"fake")
    src16 = tmp_path / "src16.wav"
    src16.write_bytes(b"x")
    hq = tmp_path / "hq.wav"
    hq.write_bytes(b"hq")
    monkeypatch.setattr(transcriber, "convert_to_wav", lambda p: str(src16))
    monkeypatch.setattr(audio_mod, "convert_to_wav_hq", lambda p: str(hq))

    vad_started = threading.Event()
    vad_release = threading.Event()
    calls = []

    def slow_detect(path, config):
        calls.append(path)
        vad_started.set()
        vad_release.wait(5)
        return [SpeechSegment(0.0, 7.0)]

    monkeypatch.setattr(transcriber, "_detect_speech", slow_detect)

    def failing_separate(*a, **k):
        vad_started.wait(5)
        raise RuntimeError("demucs boom")

    monkeypatch.setattr(audio_mod, "separate_vocals", failing_separate)
    # 主流程若沒等 VAD 就往下走，這裡會在 VAD 仍在跑時被呼叫
    model = _SelfDiarizingModel([ASRSegment(text="x", start_time=0.0, end_time=1.0, speaker="Speaker 1")])

    def transcribe_long(wav_path, cancel_event=None, speech=None, on_progress=None):
        assert not (vad_started.is_set() and not vad_release.is_set()) or speech is not None
        model.speech = speech
        model.calls.append((wav_path, cancel_event))
        return model._segments

    model.transcribe_long = transcribe_long
    threading.Timer(0.2, vad_release.set).start()
    transcriber.transcribe_file(model, str(wav), AppConfig(enable_vocal_separation=True))

    assert calls == [str(src16)]  # 只跑一次 VAD，且是背景那次
    assert model.calls[0][0] == str(src16)
    assert model.speech == [SpeechSegment(0.0, 7.0)]


def test_hq_temp_is_removed_when_main_conversion_fails(monkeypatch, tmp_path):
    """16k 轉檔失敗時，背景已產生的 44.1k 中繼檔不可殘留。"""
    import src.audio_utils as audio_mod

    hq = tmp_path / "asr_hq_x" / "in_hq.wav"
    hq.parent.mkdir()
    hq.write_bytes(b"hq")
    monkeypatch.setattr(audio_mod, "convert_to_wav_hq", lambda p: str(hq))

    def broken(p):
        raise RuntimeError("ffmpeg failed")

    monkeypatch.setattr(transcriber, "convert_to_wav", broken)
    with pytest.raises(RuntimeError):
        transcriber.transcribe_file(FakeModel(), str(tmp_path / "in.m4a"), AppConfig(enable_vocal_separation=True))
    assert not hq.exists()


def test_hq_temp_is_removed_on_early_cancel(monkeypatch, tmp_path):
    """轉檔後立刻被 /stop：尚未納入 temp_audio 的 44.1k 中繼檔也要清掉。"""
    import threading

    import src.audio_utils as audio_mod

    hq = tmp_path / "asr_hq_y" / "in_hq.wav"
    hq.parent.mkdir()
    hq.write_bytes(b"hq")
    monkeypatch.setattr(audio_mod, "convert_to_wav_hq", lambda p: str(hq))
    monkeypatch.setattr(transcriber, "convert_to_wav", lambda p: p)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(transcriber.TranscriptionCancelled):
        transcriber.transcribe_file(FakeModel(), str(tmp_path / "in.wav"), AppConfig(enable_vocal_separation=True), cancel_event=cancel)
    assert not hq.exists()


def test_separation_with_raw_wav_input_runs_orig_vad_after_demucs(monkeypatch, tmp_path):
    """使用者直接上傳 .wav（不經轉檔）：不在 Demucs 期間整檔載入原始取樣率做 VAD，改對 orig16 做。"""
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"fake")
    h = _SeparationHarness(monkeypatch, tmp_path, coverage={}, converted=False)
    h.coverage[h.orig] = 100.0
    h.coverage[h.mix] = 95.0
    model = h.make_model([ASRSegment(text="x", start_time=0.0, end_time=1.0, speaker="Speaker 1")])

    transcriber.transcribe_file(model, str(wav), AppConfig(enable_vocal_separation=True))

    assert sorted(h.vad_calls) == sorted([h.orig, h.mix])
    assert model.speech == [SpeechSegment(0.0, 95.0)]
