import os
import sys
import wave

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.vad as vad_mod
from src import transcriber
from src.asr_base import ASRSegment
from src.config import AppConfig
from src.vad import SpeechSegment


class FakeModel:
    """A fake ASR model that returns a fixed result."""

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
    # Natural repeats common in colloquial Taiwanese Mandarin must not be filtered out by mistake
    assert not transcriber._is_hallucination_loop("對對對就是這樣")
    assert not transcriber._is_hallucination_loop("哈哈哈哈好好笑")
    assert not transcriber._is_hallucination_loop("每天要吃兩次藥，吃完要observe一下")
    assert not transcriber._is_hallucination_loop("好好好，沒問題沒問題")


def test_separation_catastrophic_gate():
    """Fall back only when the mix's VAD coverage drops sharply (<50% and >30s less); a normal small shrink does not trigger it."""

    class _L:
        def info(self, *a): pass
        def warning(self, *a): pass

    assert transcriber._separation_catastrophic(40.0, 240.0, _L())
    assert not transcriber._separation_catastrophic(200.0, 240.0, _L())


def test_separation_catastrophic_short_file_total_loss():
    """A short file whose speech was wrongly cut whole: the 20s loss is under the 30s absolute limit, but the ratio must still trigger the fallback."""

    class _L:
        def info(self, *a): pass
        def warning(self, *a): pass

    assert transcriber._separation_catastrophic(0.0, 20.0, _L())


def test_separation_catastrophic_long_file_unchanged():
    """A small shrink on a long file does not trigger it (keeps the old behavior: a 20s loss < 30s)."""

    class _L:
        def info(self, *a): pass
        def warning(self, *a): pass

    assert not transcriber._separation_catastrophic(1380.0, 1400.0, _L())


# =====================================================
# Routing for engines with built-in speaker diarization (MOSS)
# =====================================================

class _SelfDiarizingModel:
    """A fake engine with transcribe_long: returns the whole file's segments, with speakers, at once."""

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
    monkeypatch.setattr(transcriber, "convert_to_wav", lambda p, cancel_event=None: p)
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

    assert model.calls == [(str(wav), cancel)]  # cancel_event must reach the engine as is
    assert result.text == "你好Hi"
    assert result.language == "zh"
    assert result.formatted_text.splitlines() == [
        "[Speaker 1] [00:01 - 00:02]  你好",
        "[Speaker 2] [00:02 - 00:03]  Hi",
    ]


def test_transcribe_file_self_diarizing_without_timestamps_keeps_speakers(monkeypatch, tmp_path):
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"fake")
    monkeypatch.setattr(transcriber, "convert_to_wav", lambda p, cancel_event=None: p)
    model = _SelfDiarizingModel([
        ASRSegment(text="你好", start_time=1.0, end_time=2.0, speaker="Speaker 1"),
    ])
    config = AppConfig(enable_timestamps=False)

    result = transcriber.transcribe_file(model, str(wav), config)

    assert result.formatted_text == "[Speaker 1]  你好"


def test_transcribe_file_self_diarizing_empty_result(monkeypatch, tmp_path):
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"fake")
    monkeypatch.setattr(transcriber, "convert_to_wav", lambda p, cancel_event=None: p)
    result = transcriber.transcribe_file(_SelfDiarizingModel([]), str(wav), AppConfig())
    assert result.text == "" and result.formatted_text == ""


def test_wav_input_reaches_the_engine_as_a_temp_copy_that_is_removed_afterwards(tmp_path):
    """A .wav upload is converted too: the engine gets the converted temp file, and only that file is removed."""
    wav = tmp_path / "in.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 1600)
    model = _SelfDiarizingModel([ASRSegment(text="x", start_time=0.0, end_time=0.1, speaker="Speaker 1")])
    existed = []
    transcribe_long = model.transcribe_long

    def recording_transcribe_long(wav_path, **kwargs):
        existed.append(os.path.exists(wav_path))
        return transcribe_long(wav_path, **kwargs)

    model.transcribe_long = recording_transcribe_long

    transcriber.transcribe_file(model, str(wav), AppConfig(enable_vocal_separation=False))

    given = model.calls[0][0]
    assert given != str(wav)
    assert existed == [True]
    assert not os.path.exists(given)
    assert wav.exists()


# =====================================================
# Remote engine: the whole file goes to transcribe_remote, with no local preprocessing
# =====================================================

def test_remote_engine_gets_original_file_without_local_preprocessing(monkeypatch, tmp_path):
    import threading

    import src.audio_utils as audio_mod

    def forbidden(*a, **k):
        raise AssertionError("遠端引擎不可在本機轉檔、人聲分離或跑 VAD")

    monkeypatch.setattr(transcriber, "convert_to_wav", forbidden)
    monkeypatch.setattr(audio_mod, "convert_to_wav_hq", forbidden)
    monkeypatch.setattr(audio_mod, "separate_vocals", forbidden)
    monkeypatch.setattr(vad_mod, "detect_speech_segments", forbidden)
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
# Damaged audio: the unreadable spans are marked in the transcript
# =====================================================

def _segment(text, start, end, speaker="Speaker 1"):
    return ASRSegment(text=text, start_time=start, end_time=end, speaker=speaker)


def test_damaged_spans_are_marked_between_the_segments_by_time():
    segments = [
        _segment("甲", 0.0, 30.5),
        _segment("乙", 37.2, 50.0, speaker="Speaker 2"),
        _segment("丙", 50.0, 60.0),
    ]
    gaps = [(31.2, 36.5), (61.0, 62.5)]

    result = transcriber.result_from_segments(segments, AppConfig(), audio_damaged=gaps)

    assert result.formatted_text.splitlines() == [
        "[Speaker 1] [00:00 - 00:30]  甲",
        "[00:31 - 00:37]（這段聲音損壞，無法辨識）",
        "[Speaker 2] [00:37 - 00:50]  乙",
        "[Speaker 1] [00:50 - 01:00]  丙",
        "[01:01 - 01:03]（這段聲音損壞，無法辨識）",
    ]
    assert result.text == "甲乙丙"
    assert result.time_stamps == segments
    assert result.audio_damaged == gaps


def test_damaged_span_keeps_its_time_past_an_hour_and_without_timestamps():
    segments = [_segment("甲", 0.0, 10.0), _segment("乙", 3730.0, 3740.0)]

    result = transcriber.result_from_segments(
        segments, AppConfig(enable_timestamps=False), audio_damaged=[(3599.2, 3725.0)]
    )

    assert result.formatted_text.splitlines() == [
        "[Speaker 1]  甲",
        "[59:59 - 01:02:05]（這段聲音損壞，無法辨識）",
        "[Speaker 1]  乙",
    ]


def test_damage_without_known_spans_adds_no_line_and_survives_an_empty_result():
    segments = [_segment("甲", 0.0, 10.0), _segment("乙", 12.0, 20.0)]

    unlocated = transcriber.result_from_segments(segments, AppConfig(), audio_damaged=True)
    intact = transcriber.result_from_segments(segments, AppConfig(), audio_damaged=False)
    silent = transcriber.result_from_segments([], AppConfig(), audio_damaged=[(31.2, 36.5)])

    assert unlocated.formatted_text == intact.formatted_text
    assert "損壞" not in intact.formatted_text
    assert unlocated.audio_damaged is True and intact.audio_damaged is False
    assert silent.text == "" and silent.formatted_text == ""
    assert silent.audio_damaged == [(31.2, 36.5)]


# =====================================================
# Damaged audio: the pipeline reports what the conversions found
# =====================================================

@pytest.fixture
def pipeline_log(caplog):
    """The transcriber logger does not propagate, so hand it caplog's handler directly."""
    import logging

    logger = logging.getLogger("src.transcriber")
    logger.addHandler(caplog.handler)
    yield caplog
    logger.removeHandler(caplog.handler)


@pytest.mark.parametrize("segments", [[_segment("你好", 1.0, 2.0)], []])
def test_the_log_says_where_the_audio_is_damaged(pipeline_log, segments):
    """Both the GPU side and the bot build the result here, so both logs get the times."""
    def logged(damage):
        pipeline_log.clear()
        transcriber.result_from_segments(segments, AppConfig(), audio_damaged=damage)
        return [r.getMessage() for r in pipeline_log.records if "damaged" in r.getMessage()]

    assert "00:31-00:37, 01:00:02-01:00:05" in logged([(31.2, 36.5), (3602.0, 3604.1)])[0]
    assert "unknown" in logged(True)[0]
    assert logged(False) == []


def _run_with_converted(monkeypatch, tmp_path, converted, segments):
    """Run the pipeline with vocal separation off; converted(path) stands in for convert_to_wav."""
    wav = tmp_path / "converted.wav"
    wav.write_bytes(b"wav")
    monkeypatch.setattr(transcriber, "convert_to_wav", lambda p, cancel_event=None: converted(str(wav)))
    return transcriber.transcribe_file(
        _SelfDiarizingModel(segments), str(tmp_path / "in.m4a"), AppConfig(enable_vocal_separation=False)
    )


def test_damage_reported_by_the_16k_conversion_reaches_the_result(monkeypatch, tmp_path, pipeline_log):
    from src.audio_utils import _MediaPath

    result = _run_with_converted(
        monkeypatch, tmp_path, lambda p: _MediaPath(p, "Header missing"), [_segment("你好", 1.0, 2.0)]
    )

    assert result.audio_damaged is True
    assert result.text == "你好"
    assert any(r.levelname == "WARNING" and "Header missing" in r.getMessage() for r in pipeline_log.records)


def test_damage_is_reported_even_without_speech(monkeypatch, tmp_path):
    from src.audio_utils import _MediaPath

    result = _run_with_converted(monkeypatch, tmp_path, lambda p: _MediaPath(p, "Header missing"), [])

    assert result.audio_damaged is True
    assert result.text == ""


def test_plain_converted_path_means_no_damage(monkeypatch, tmp_path):
    result = _run_with_converted(monkeypatch, tmp_path, lambda p: p, [_segment("你好", 1.0, 2.0)])

    assert result.audio_damaged is False


def test_located_gaps_of_the_16k_conversion_are_marked_in_the_transcript(monkeypatch, tmp_path):
    from src.audio_utils import _MediaPath

    result = _run_with_converted(
        monkeypatch, tmp_path,
        lambda p: _MediaPath(p, "Header missing", [(31.2, 36.5)]),
        [_segment("甲", 0.0, 30.0), _segment("乙", 37.0, 50.0)],
    )

    assert result.audio_damaged == [(31.2, 36.5)]
    assert result.formatted_text.splitlines()[1] == "[00:31 - 00:37]（這段聲音損壞，無法辨識）"


# =====================================================
# Vocal separation: VAD reuse, sidecar starting in the background
# =====================================================

class _SeparationHarness:
    """Swap transcribe_file's vocal separation steps for fakes; record VAD calls and the segments the engine gets."""

    def __init__(self, monkeypatch, tmp_path, coverage):
        import src.audio_utils as audio_mod

        self.vad_calls = []
        self.events = []
        self.coverage = coverage  # path → seconds of coverage
        # ffmpeg turned the input into 16k, and the background VAD on the original runs
        # on src16
        src16 = tmp_path / "src16.wav"
        src16.write_bytes(b"s16")
        self.src16 = str(src16)
        monkeypatch.setattr(transcriber, "convert_to_wav", lambda p, cancel_event=None: self.src16)
        hq = tmp_path / "hq.wav"
        hq.write_bytes(b"hq")
        mix = tmp_path / "mix.wav"
        mix.write_bytes(b"mix")
        orig = tmp_path / "orig.wav"
        orig.write_bytes(b"orig")
        self.mix, self.orig = str(mix), str(orig)

        monkeypatch.setattr(audio_mod, "convert_to_wav_hq", lambda p, cancel_event=None: str(hq))

        def fake_separate(hq_wav, python, model, mix_ratio, cancel_event=None):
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
            model.release_gpu = lambda cancel_event=None: harness.events.append("release_gpu")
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


def test_progress_callback_reaches_self_diarizing_engine(monkeypatch, tmp_path):
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"fake")
    monkeypatch.setattr(transcriber, "convert_to_wav", lambda p, cancel_event=None: p)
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
    """Catastrophic fallback: the engine gets the original audio and the segments computed on it, with no third VAD run."""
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
    """Quality-check VAD fails → treat it as passed and use the mix, but pass None segments so the engine computes its own."""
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
    """Demucs fails: downstream must not use Silero while the VAD on the original is still running; wait for it and reuse it (asr_wav is source_wav)."""
    import threading

    import src.audio_utils as audio_mod

    wav = tmp_path / "in.m4a"
    wav.write_bytes(b"fake")
    src16 = tmp_path / "src16.wav"
    src16.write_bytes(b"x")
    hq = tmp_path / "hq.wav"
    hq.write_bytes(b"hq")
    monkeypatch.setattr(transcriber, "convert_to_wav", lambda p, cancel_event=None: str(src16))
    monkeypatch.setattr(audio_mod, "convert_to_wav_hq", lambda p, cancel_event=None: str(hq))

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
    # If the main flow went on without waiting for the VAD, this would be called while
    # the VAD is still running
    model = _SelfDiarizingModel([ASRSegment(text="x", start_time=0.0, end_time=1.0, speaker="Speaker 1")])

    def transcribe_long(wav_path, cancel_event=None, speech=None, on_progress=None):
        assert not (vad_started.is_set() and not vad_release.is_set()) or speech is not None
        model.speech = speech
        model.calls.append((wav_path, cancel_event))
        return model._segments

    model.transcribe_long = transcribe_long
    threading.Timer(0.2, vad_release.set).start()
    transcriber.transcribe_file(model, str(wav), AppConfig(enable_vocal_separation=True))

    assert calls == [str(src16)]  # VAD runs only once, and it is the background run
    assert model.calls[0][0] == str(src16)
    assert model.speech == [SpeechSegment(0.0, 7.0)]


@pytest.mark.parametrize("hq_unreadable", [False, True])
def test_damage_in_the_44k_conversion_is_reported_and_never_fails_the_job(monkeypatch, tmp_path, hq_unreadable):
    """
    The mix sent to the engine comes from the 44.1k conversion, so its damage counts too;
    when that conversion cannot read the file at all, separation falls back to the
    original audio as for any other failure.
    """
    import src.audio_utils as audio_mod

    wav = tmp_path / "in.m4a"
    wav.write_bytes(b"fake")
    h = _SeparationHarness(monkeypatch, tmp_path, coverage={})
    h.coverage[h.src16] = 100.0
    h.coverage[h.mix] = 95.0
    hq = tmp_path / "hq_damaged.wav"

    def convert_hq(path, cancel_event=None):
        if hq_unreadable:
            raise audio_mod.DamagedAudioError("ffmpeg conversion failed (exit 69): too many errors")
        hq.write_bytes(b"hq")
        return audio_mod._MediaPath(str(hq), "Header missing", [(5.0, 8.0)])

    monkeypatch.setattr(audio_mod, "convert_to_wav_hq", convert_hq)
    model = h.make_model([ASRSegment(text="你好", start_time=1.0, end_time=2.0, speaker="Speaker 1")])

    result = transcriber.transcribe_file(model, str(wav), AppConfig(enable_vocal_separation=True))

    assert len(model.calls) == 1
    if hq_unreadable:
        assert result.audio_damaged is True
        assert model.calls[0][0] == h.src16
    else:
        assert result.audio_damaged == [(5.0, 8.0)]
    assert not os.path.exists(h.src16) and not hq.exists()


def test_hq_temp_is_removed_when_main_conversion_fails(monkeypatch, tmp_path):
    """When the 16k conversion fails, the 44.1k intermediate file already made in the background must not be left behind."""
    import src.audio_utils as audio_mod

    hq = tmp_path / "asr_hq_x" / "in_hq.wav"
    hq.parent.mkdir()
    hq.write_bytes(b"hq")
    monkeypatch.setattr(audio_mod, "convert_to_wav_hq", lambda p, cancel_event=None: str(hq))

    def broken(p, cancel_event=None):
        raise RuntimeError("ffmpeg failed")

    monkeypatch.setattr(transcriber, "convert_to_wav", broken)
    with pytest.raises(RuntimeError):
        transcriber.transcribe_file(FakeModel(), str(tmp_path / "in.m4a"), AppConfig(enable_vocal_separation=True))
    assert not hq.exists()


def test_hq_temp_is_removed_on_early_cancel(monkeypatch, tmp_path):
    """/stop right after conversion: the 44.1k intermediate file not yet in temp_audio must be cleaned up too."""
    import threading

    import src.audio_utils as audio_mod

    hq = tmp_path / "asr_hq_y" / "in_hq.wav"
    hq.parent.mkdir()
    hq.write_bytes(b"hq")
    monkeypatch.setattr(audio_mod, "convert_to_wav_hq", lambda p, cancel_event=None: str(hq))
    monkeypatch.setattr(transcriber, "convert_to_wav", lambda p, cancel_event=None: p)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(transcriber.TranscriptionCancelled):
        transcriber.transcribe_file(FakeModel(), str(tmp_path / "in.wav"), AppConfig(enable_vocal_separation=True), cancel_event=cancel)
    assert not hq.exists()


# =====================================================
# /stop ends the step that is running
# =====================================================

class _RecordingEngine:
    """An engine that only records which of its methods the pipeline called."""

    def __init__(self):
        self.called = []

    def release_gpu(self, cancel_event=None):
        self.called.append("release_gpu")

    def start_in_background(self):
        self.called.append("start_in_background")

    def transcribe_long(self, wav_path, cancel_event=None, speech=None, on_progress=None):
        self.called.append("transcribe_long")
        return []


def test_stop_during_the_conversions_ends_both(monkeypatch, tmp_path, stand_ins):
    import tempfile

    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    stand_ins.make("ffmpeg", writes_last_argument=True)
    monkeypatch.setenv("PATH", f"{stand_ins.bin}{os.pathsep}{os.environ['PATH']}")
    audio = tmp_path / "talk.m4a"
    audio.write_bytes(b"m4a")
    engine = _RecordingEngine()

    raised = stand_ins.cancel_once_running(
        lambda cancel: transcriber.transcribe_file(
            engine, str(audio), AppConfig(enable_vocal_separation=True), cancel_event=cancel
        ),
        processes=2,  # the 16 kHz conversion and the 44.1 kHz one for Demucs
    )

    assert isinstance(raised, transcriber.TranscriptionCancelled)
    pids = stand_ins.pids()
    assert len(pids) == 2 and not any(stand_ins.alive(pid) for pid in pids)
    assert engine.called == []
    assert list(temp.iterdir()) == []


def test_stop_during_vocal_separation_does_not_fall_back_to_the_original(monkeypatch, tmp_path, stand_ins):
    import subprocess
    import tempfile

    audio = tmp_path / "talk.m4a"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440", "-t", "2", str(audio)],
        check=True,
    )
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    monkeypatch.setattr(transcriber, "_detect_speech", lambda path, config: [])
    config = AppConfig(
        enable_vocal_separation=True,
        diar_python=stand_ins.make("python", writes_after=("--out-mix", "--out-original")),
    )
    engine = _RecordingEngine()

    raised = stand_ins.cancel_once_running(
        lambda cancel: transcriber.transcribe_file(engine, str(audio), config, cancel_event=cancel)
    )

    assert isinstance(raised, transcriber.TranscriptionCancelled)
    [pid] = stand_ins.pids()
    assert not stand_ins.alive(pid)
    assert engine.called == ["release_gpu"]  # MOSS is neither started nor given audio
    # The two separation outputs, the 44.1 kHz file and the converted file are all gone
    assert list(temp.iterdir()) == []


def test_stop_while_moss_gives_back_gpu_memory_starts_neither_vad_nor_separation(monkeypatch, tmp_path):
    """Both conversions are done and the pipeline waits for /release: a /stop during that wait ends the file there."""
    import threading

    h = _SeparationHarness(monkeypatch, tmp_path, coverage={})
    h.coverage[h.src16] = 100.0
    h.coverage[h.mix] = 95.0
    model = h.make_model([ASRSegment(text="x", start_time=0.0, end_time=1.0, speaker="Speaker 1")])
    cancel = threading.Event()
    model.release_gpu = lambda cancel_event=None: cancel.set()  # /stop comes before /release answers

    with pytest.raises(transcriber.TranscriptionCancelled):
        transcriber.transcribe_file(
            model, str(tmp_path / "in.wav"), AppConfig(enable_vocal_separation=True), cancel_event=cancel
        )

    assert h.vad_calls == [] and h.events == []  # no VAD, no Demucs, no MOSS start
    assert model.calls == []
    assert not os.path.exists(h.src16) and not (tmp_path / "hq.wav").exists()


def test_stop_during_the_vad_on_the_original_starts_no_vad_on_the_mix(monkeypatch, tmp_path):
    """Separation is over and the quality check waits for the VAD on the original: that one finishes, no new one starts."""
    import threading

    import src.audio_utils as audio_mod

    h = _SeparationHarness(monkeypatch, tmp_path, coverage={})
    h.coverage[h.src16] = 100.0
    h.coverage[h.mix] = 95.0
    vad_running, separated, vad_may_end = threading.Event(), threading.Event(), threading.Event()
    detect = transcriber._detect_speech

    def held_detect(path, config):
        if path == h.src16:
            vad_running.set()
            vad_may_end.wait()
        return detect(path, config)

    monkeypatch.setattr(transcriber, "_detect_speech", held_detect)
    model = h.make_model([ASRSegment(text="x", start_time=0.0, end_time=1.0, speaker="Speaker 1")])
    model.start_in_background = separated.set  # the pipeline calls it right after the separation
    cancel = threading.Event()
    raised = []

    def run():
        try:
            transcriber.transcribe_file(
                model, str(tmp_path / "in.wav"), AppConfig(enable_vocal_separation=True), cancel_event=cancel
            )
        except BaseException as e:
            raised.append(e)

    thread = threading.Thread(target=run)
    thread.start()
    # The limits only catch a hang
    assert vad_running.wait(10) and separated.wait(10)
    cancel.set()
    vad_may_end.set()
    thread.join(10)

    assert [type(e) for e in raised] == [transcriber.TranscriptionCancelled]
    assert h.vad_calls == [h.src16]
    assert model.calls == []
