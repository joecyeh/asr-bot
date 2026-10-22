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


def test_separation_catastrophic_gate():
    """混音 VAD 覆蓋驟減(<50% 且差 >30s)才回退;正常略縮不觸發。"""

    class _L:
        def info(self, *a): pass
        def warning(self, *a): pass

    assert transcriber._separation_catastrophic(40.0, 240.0, _L())
    assert not transcriber._separation_catastrophic(200.0, 240.0, _L())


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


def test_transcribe_file_passes_segment_params_to_diarization(monkeypatch):
    """語者路徑要把 config 的 merge gap / 段長上限傳給 run_diarization。"""
    captured = {}

    def fake_diar(wav_path, **kwargs):
        captured.update(kwargs)
        return [transcriber.SpeakerSegment("Speaker 1", 0.0, 3.0)]

    monkeypatch.setattr(transcriber, "convert_to_wav", lambda p: p)
    monkeypatch.setattr(transcriber, "run_diarization", fake_diar)
    monkeypatch.setattr(
        transcriber,
        "_transcribe_with_diarization",
        lambda *a, **k: transcriber.TranscriptResult(text="ok"),
    )

    config = AppConfig(
        enable_speaker_labels=True,
        enable_vocal_separation=False,
        vad_merge_gap_sec=0.4,
        vad_max_segment_duration_sec=15.0,
    )
    result = transcriber.transcribe_file(FakeModel(), "dummy.wav", config)

    assert result.text == "ok"
    assert captured["merge_gap_sec"] == 0.4
    assert captured["max_duration_sec"] == 15.0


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


def test_vad_empty_mix_falls_back_to_original(monkeypatch, tmp_path):
    """混音 VAD 全空且原音在手 → 用原音重跑,不回報「未偵測到語音」。"""
    import src.vad as vad_mod

    def fake_detect(path, **kw):
        return [] if path == "mix.wav" else [SpeechSegment(1.0, 3.0)]

    seg_file = tmp_path / "seg.wav"
    seg_file.write_bytes(b"x")
    monkeypatch.setattr(vad_mod, "detect_speech_segments", fake_detect)
    monkeypatch.setattr(vad_mod, "extract_segment", lambda *a, **k: str(seg_file))

    model = FakeModel(results=[ASRResult(text="原音有話", language="zh")])
    result = transcriber._transcribe_with_vad(
        model, "mix.wav", AppConfig(), retry_wav="orig.wav"
    )
    assert result.text == "原音有話"


def test_vad_empty_both_reports_no_speech(monkeypatch):
    """混音與原音都無語音 → 回空結果(維持原行為)。"""
    import src.vad as vad_mod

    monkeypatch.setattr(vad_mod, "detect_speech_segments", lambda *a, **k: [])
    result = transcriber._transcribe_with_vad(
        FakeModel(), "mix.wav", AppConfig(), retry_wav="orig.wav"
    )
    assert result.text == ""
    assert not result.time_stamps


def test_unrecognized_marker_survives_without_timestamps(monkeypatch, tmp_path):
    """關閉時間戳時,「無法辨識」標記仍須出現在輸出文字,不得無聲蒸發。"""
    import src.vad as vad_mod

    monkeypatch.setattr(
        vad_mod, "detect_speech_segments",
        lambda *a, **k: [SpeechSegment(0.0, 5.0), SpeechSegment(6.0, 9.0)],
    )
    seg_file = tmp_path / "s.wav"
    seg_file.write_bytes(b"x")
    monkeypatch.setattr(vad_mod, "extract_segment", lambda *a, **k: str(seg_file))

    class SeqModel:
        def __init__(self):
            self.calls = 0

        def transcribe(self, *a, **k):
            self.calls += 1
            # 第一段成功;第二段(含增益重試)一律空白 → 失敗標記
            text = "你好" if self.calls == 1 else ""
            return [ASRResult(text=text, language="zh")]

    config = AppConfig(enable_timestamps=False)
    result = transcriber._transcribe_with_vad(SeqModel(), "x.wav", config)
    out = result.formatted_text or result.text
    assert "你好" in out
    assert "無法辨識" in out


def test_diarization_respects_timestamps_flag(monkeypatch, tmp_path):
    """語者路徑在 enable_timestamps=False 時不得印時間區間,語者標籤保留。"""
    import src.vad as vad_mod

    seg_file = tmp_path / "s.wav"
    seg_file.write_bytes(b"x")
    monkeypatch.setattr(vad_mod, "extract_segment", lambda *a, **k: str(seg_file))

    speaker_segs = [transcriber.SpeakerSegment("Speaker 1", 0.0, 5.0)]
    model = FakeModel(results=[ASRResult(text="哈囉", language="zh")])

    off = transcriber._transcribe_with_diarization(
        model, "x.wav", AppConfig(enable_timestamps=False), speaker_segs
    )
    assert "Speaker 1" in off.formatted_text
    assert "哈囉" in off.formatted_text
    assert "[00:" not in off.formatted_text  # 不得出現時間區間

    on = transcriber._transcribe_with_diarization(
        FakeModel(results=[ASRResult(text="哈囉", language="zh")]),
        "x.wav", AppConfig(enable_timestamps=True), speaker_segs,
    )
    assert "[00:00" in on.formatted_text  # 開啟時維持原行為


def test_transcribe_with_diarization_stops_on_cancel(monkeypatch, tmp_path):
    """cancel_event 設起後，逐段轉錄要在下一段開始前拋 TranscriptionCancelled。"""
    import threading

    seg_file = tmp_path / "s.wav"
    seg_file.write_bytes(b"x")
    monkeypatch.setattr(vad_mod, "extract_segment", lambda *a, **k: str(seg_file))

    cancel = threading.Event()

    class _CancellingModel:
        def __init__(self):
            self.calls = 0

        def transcribe(self, audio, language=None, return_time_stamps=False):
            self.calls += 1
            cancel.set()  # 模擬第一段轉錄期間使用者按下 /stop
            return [ASRResult(text="第一段", language="zh")]

    model = _CancellingModel()
    speaker_segs = [
        transcriber.SpeakerSegment("Speaker 1", 0.0, 5.0),
        transcriber.SpeakerSegment("Speaker 1", 5.0, 10.0),
    ]

    with pytest.raises(transcriber.TranscriptionCancelled):
        transcriber._transcribe_with_diarization(
            model, "x.wav", AppConfig(), speaker_segs, cancel_event=cancel
        )

    assert model.calls == 1  # 第二段未開始


def test_transcribe_with_vad_cancelled_during_vad_raises(monkeypatch):
    """VAD 期間被 /stop 且結果為空段落：要拋取消，不得誤報「未偵測到語音」。"""
    import threading

    cancel = threading.Event()

    def fake_detect(*a, **k):
        cancel.set()  # 模擬 VAD 執行期間使用者按下 /stop
        return []

    monkeypatch.setattr(vad_mod, "detect_speech_segments", fake_detect)

    with pytest.raises(transcriber.TranscriptionCancelled):
        transcriber._transcribe_with_vad(
            object(), "x.wav", AppConfig(), cancel_event=cancel
        )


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
    """有 transcribe_long 的引擎：整檔交給引擎，不做 VAD／pyannote，輸出帶語者標籤。"""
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
    config.enable_speaker_labels = False  # 引擎自帶語者標籤，不看此旗標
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
# 段落 → 逐字稿（本機 MOSS 與遠端引擎共用）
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
            return [SpeechSegment(0.0, self.coverage[path])]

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
    """混音／原音 VAD 各恰好一次，混音段落直接交給引擎；Demucs 後立刻背景啟動 sidecar。"""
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
    assert h.events == ["close", "demucs", "start_bg"]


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
    """引擎有 release_gpu（MOSS）：Demucs 前只釋放 VRAM 不殺 sidecar；沒有才 close()。"""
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


def test_transcribe_with_vad_skips_detection_when_speech_given(monkeypatch, tmp_path):
    seg_file = _make_seg_file(tmp_path)
    monkeypatch.setattr(
        transcriber, "_detect_speech",
        lambda *a, **k: pytest.fail("已給段落就不該再跑 VAD"),
    )
    monkeypatch.setattr(vad_mod, "extract_segment", lambda *a, **k: seg_file)
    model = FakeModel(results=[ASRResult(text="你好", language="zh")])

    result = transcriber._transcribe_with_vad(
        model, "dummy.wav", AppConfig(), speech=[SpeechSegment(1.0, 3.0)]
    )
    assert result.text == "你好"
    assert model.calls == 1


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
