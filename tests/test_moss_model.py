import math
import os
import sys
import threading
import time
import wave

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.asr_base import ASRSegment
from src.config import AppConfig
from src.moss_model import (
    MossModel,
    MossWindowTooLarge,
    _LocalSegment,
    map_speakers,
    parse_moss_output,
    plan_windows,
)
from src.transcriber import TranscriptionCancelled
from src.vad import SpeechSegment


class _SpyLogger:
    def __init__(self):
        self.warnings = []

    def info(self, *a, **k):
        pass

    def warning(self, msg, *a, **k):
        self.warnings.append(str(msg))

    def error(self, *a, **k):
        pass


class _CC:
    @staticmethod
    def convert(text):
        return text


def _bare_model(config=None):
    """A MossModel instance that does not start the sidecar."""
    model = MossModel.__new__(MossModel)
    model._config = config or AppConfig()
    model._logger = _SpyLogger()
    model._cc = _CC()
    model._proc = None
    model._log_handle = None
    return model


@pytest.mark.parametrize("separate", [False, True])
def test_vocal_separation_defers_sidecar_until_first_use(monkeypatch, separate):
    from src.sidecar_client import SidecarModel

    events = []
    monkeypatch.setattr(MossModel, "_check_prerequisites", lambda self: events.append("check"))

    def start(self):
        events.append("start")
        self._proc = type("Proc", (), {"poll": lambda self: None})()

    monkeypatch.setattr(MossModel, "_start_sidecar", start)
    config = AppConfig(enable_vocal_separation=separate)
    model = MossModel.__new__(MossModel)
    SidecarModel.__init__(model, config, config.moss_port)
    assert events == (["check"] if separate else ["start"])
    model._ensure_alive()
    model._ensure_alive()
    assert events.count("start") == 1


# ---------- Output parsing ----------

def test_parse_moss_output_extracts_segments():
    raw = "[0.48][S01]Welcome everyone[1.66][12.26][S02]The new pipeline[13.81]"
    assert parse_moss_output(raw) == [
        (0.48, 1.66, "S01", "Welcome everyone"),
        (12.26, 13.81, "S02", "The new pipeline"),
    ]


def test_parse_moss_output_tolerates_whitespace_and_skips_garbage():
    raw = "前言雜訊 [1.0] [S01] 你好 [2.0]\n[2.5][S02]  [3.0][x][S01]bad[4.0][5.0][S03]再見[4.0]"
    # Blank text segments, malformed ones and those with end<start are all skipped
    assert parse_moss_output(raw) == [(1.0, 2.0, "S01", "你好")]
    assert parse_moss_output("") == []


# ---------- Window planning ----------

def test_plan_windows_single_window_when_short():
    speech = [SpeechSegment(1.0, 5.0), SpeechSegment(6.0, 9.0)]
    assert plan_windows(speech, 0.0, 10.0, window_sec=600) == [(0.0, 10.0)]


def test_plan_windows_cuts_at_silence_and_overlaps():
    # 20-second segments 2 seconds apart; 100-second windows overlapping by 30 seconds
    speech = [SpeechSegment(i * 22.0, i * 22.0 + 20.0) for i in range(10)]
    total = speech[-1].end_sec + 5
    wins = plan_windows(speech, 0.0, total, window_sec=100, overlap_sec=30)

    assert wins[0][0] == 0.0
    for start, end in wins:
        assert end - start <= 100 + 1e-6
    for (s0, e0), (s1, e1) in zip(wins, wins[1:]):
        assert s1 == pytest.approx(e0 - 30)  # next window's start = previous window's end − overlap
        # The cut falls in silence (inside no speech segment)
        assert not any(seg.start_sec < e0 < seg.end_sec for seg in speech)
    assert wins[-1][1] == pytest.approx(min(total, speech[-1].end_sec + 1.0))


def test_plan_windows_skips_long_silence_between_clusters():
    """Two speech groups separated by silence far longer than a window: the silence must not be packed into a window, and no window may exceed the window length."""
    speech = [SpeechSegment(0.0, 50.0), SpeechSegment(52.0, 90.0),
              SpeechSegment(1000.0, 1040.0), SpeechSegment(1042.0, 1080.0)]
    wins = plan_windows(speech, 0.0, 1100.0, window_sec=100, overlap_sec=30)

    assert all(e - s <= 100 + 1e-6 for s, e in wins)
    assert wins[0] == (0.0, pytest.approx(91.0))
    # Second group: all silence from the overlap (61-91) to 1000, so drop the overlap and
    # start 1 second before the speech
    assert wins[1][0] == pytest.approx(999.0)
    assert wins[-1][1] == pytest.approx(1081.0)


def test_plan_windows_trims_leading_silence_but_keeps_overlap_speech():
    """When the overlap holds speech from the previous window, trim the start only to just before that speech; never skip the overlap."""
    speech = [SpeechSegment(0.0, 40.0), SpeechSegment(70.0, 95.0), SpeechSegment(97.0, 140.0)]
    wins = plan_windows(speech, 0.0, 150.0, window_sec=100, overlap_sec=30)

    assert len(wins) == 2
    cut = wins[0][1]
    assert 95.0 < cut < 97.0  # cut at the midpoint of the 95-97 silence
    # Next window's start = cut−30 ≈ 66, inside the silence (40-70) → trimmed to 70−1 = 69
    assert wins[1][0] == pytest.approx(69.0)


def test_plan_windows_respects_start_and_splits_overlong_segment():
    # A single 200-second speech segment (when VAD does not split it); with 100-second
    # windows, no window may be longer than that
    speech = [SpeechSegment(0.0, 200.0)]
    wins = plan_windows(speech, 50.0, 200.0, window_sec=100, overlap_sec=10)
    assert wins[0][0] >= 50.0
    assert all(e - s <= 100 + 1e-6 for s, e in wins)
    assert wins[-1][1] == 200.0
    # No speech after the start → empty
    assert plan_windows(speech, 250.0, 300.0, window_sec=100) == []


# ---------- Speaker alignment ----------

def _seg(start, end, speaker, text="x"):
    return ASRSegment(text=text, start_time=start, end_time=end, speaker=speaker)


def test_map_speakers_first_window_assigns_in_order_of_appearance():
    new = [
        _LocalSegment(0, 1, "S02", "a"),
        _LocalSegment(1, 2, "S01", "b"),
        _LocalSegment(2, 3, "S02", "c"),
    ]
    mapping, next_id = map_speakers([], new, -math.inf, 1)
    assert mapping == {"S02": "Speaker 1", "S01": "Speaker 2"}
    assert next_id == 3


def test_map_speakers_votes_by_overlap_in_overlap_region():
    prev = [_seg(90, 100, "Speaker 1"), _seg(100, 110, "Speaker 2")]
    # This window starts at 85; the previous window's end (cut) is 110
    new = [
        _LocalSegment(91, 99, "S01", "a"),    # overlaps Speaker 1 by 8 seconds
        _LocalSegment(99, 101, "S01", "b"),   # overlaps Speaker 1 by 1 and Speaker 2 by 1
        _LocalSegment(101, 109, "S02", "c"),  # overlaps Speaker 2 by 8 seconds
        _LocalSegment(120, 125, "S03", "d"),  # a new person outside the overlap
    ]
    mapping, next_id = map_speakers(prev, new, cut_sec=110, next_id=3)
    assert mapping == {"S01": "Speaker 1", "S02": "Speaker 2", "S03": "Speaker 3"}
    assert next_id == 4


# ---------- transcribe_long ----------

def _make_long_model(monkeypatch, tmp_path, speech, total_sec, window_sec=100.0):
    """A model without a sidecar and a silent 16kHz WAV of total_sec seconds; VAD returns the given speech."""
    import src.vad as vad_mod

    config = AppConfig()
    config.moss_window_sec = window_sec
    model = _bare_model(config)

    monkeypatch.setattr(vad_mod, "detect_speech_segments", lambda *a, **k: speech)

    wav_path = str(tmp_path / "long.wav")
    with wave.open(wav_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(bytes(2 * int(total_sec * 16000)))
    return model, wav_path


def test_transcribe_long_merges_windows_and_reconciles_speakers(monkeypatch, tmp_path):
    speech = [SpeechSegment(i * 22.0, i * 22.0 + 20.0) for i in range(6)]  # ~130s
    model, wav = _make_long_model(monkeypatch, tmp_path, speech, total_sec=135.0, window_sec=100.0)
    calls = []

    def fake_window(wav_path, start, end, cancel_event):
        calls.append((start, end))
        # Each window: local S01 = the first global speaker and S02 = the second, but the
        # second window swaps the labels
        if not calls[:-1]:
            return [
                _LocalSegment(1, 20, "S01", "第一位"),
                _LocalSegment(22, 42, "S02", "第二位"),
                _LocalSegment(44, 64, "S01", "第一位再說"),
                _LocalSegment(66, 86, "S02", "第二位再說"),
            ]
        # The second window starts at 57 (previous end 87 − overlap 30): both speakers
        # appear in the 57-87 overlap, so the local labels can be mapped back; this window
        # swaps the labels on purpose
        return [
            _LocalSegment(58, 64, "S02", "第一位再說（重疊區尾巴）"),
            _LocalSegment(66, 86, "S01", "第二位再說（重疊區重複）"),
            _LocalSegment(88, 108, "S02", "第一位新內容"),
            _LocalSegment(110, 130, "S01", "第二位新內容"),
        ]

    model._transcribe_window = fake_window
    result = model.transcribe_long(wav)

    assert len(calls) == 2
    assert calls[1][0] == pytest.approx(calls[0][1] - 30.0)
    texts = [(s.speaker, s.text) for s in result]
    assert texts == [
        ("Speaker 1", "第一位"),
        ("Speaker 2", "第二位"),
        ("Speaker 1", "第一位再說"),
        ("Speaker 2", "第二位再說"),
        # Segments in the overlap follow the previous window (no duplicates); the second
        # window's S01↔S02 are mapped back by overlap
        ("Speaker 1", "第一位新內容"),
        ("Speaker 2", "第二位新內容"),
    ]
    assert [s.start_time for s in result] == sorted(s.start_time for s in result)


def test_transcribe_long_reports_each_window_to_progress_callback(monkeypatch, tmp_path):
    speech = [SpeechSegment(i * 22.0, i * 22.0 + 20.0) for i in range(6)]  # ~130s
    model, wav = _make_long_model(monkeypatch, tmp_path, speech, total_sec=135.0, window_sec=100.0)
    model._transcribe_window = lambda wav_path, start, end, cancel_event: []
    stages = []

    model.transcribe_long(wav, on_progress=stages.append)

    assert stages == ["語音辨識 第 1／2 段", "語音辨識 第 2／2 段"]


def test_transcribe_long_halves_window_on_oom_and_continues(monkeypatch, tmp_path):
    speech = [SpeechSegment(i * 22.0, i * 22.0 + 20.0) for i in range(6)]
    model, wav = _make_long_model(monkeypatch, tmp_path, speech, total_sec=135.0, window_sec=200.0)
    calls = []

    def fake_window(wav_path, start, end, cancel_event):
        calls.append(end - start)
        if end - start > 100:
            raise MossWindowTooLarge("oom")
        return [_LocalSegment(start + 1, start + 5, "S01", f"w{len(calls)}")]

    model._transcribe_window = fake_window
    result = model.transcribe_long(wav)

    assert calls[0] > 100  # the first try, with a 200-second window, hits OOM
    assert all(d <= 100 + 1e-6 for d in calls[1:])  # all later ones ≤ 100 seconds
    assert result and all(s.speaker == "Speaker 1" for s in result)
    assert any("shrinking to 100s" in w for w in model._logger.warnings)


def test_transcribe_long_gives_up_at_minimum_window(monkeypatch, tmp_path):
    speech = [SpeechSegment(0.0, 50.0)]
    model, wav = _make_long_model(monkeypatch, tmp_path, speech, total_sec=60.0, window_sec=100.0)

    def always_oom(*a, **k):
        raise MossWindowTooLarge("oom")

    model._transcribe_window = always_oom
    with pytest.raises(RuntimeError, match="minimum"):
        model.transcribe_long(wav)


def test_transcribe_long_returns_empty_without_speech(monkeypatch, tmp_path):
    model, wav = _make_long_model(monkeypatch, tmp_path, [], total_sec=60.0)
    model._transcribe_window = lambda *a, **k: pytest.fail("不該送任何視窗")
    assert model.transcribe_long(wav) == []


def test_transcribe_long_checks_cancel_between_windows(monkeypatch, tmp_path):
    speech = [SpeechSegment(i * 22.0, i * 22.0 + 20.0) for i in range(6)]
    model, wav = _make_long_model(monkeypatch, tmp_path, speech, total_sec=135.0, window_sec=100.0)
    cancel = threading.Event()
    calls = []

    def fake_window(wav_path, start, end, cancel_event):
        calls.append(start)
        cancel.set()  # the user pressed /stop after the first window finished
        return []

    model._transcribe_window = fake_window
    with pytest.raises(TranscriptionCancelled):
        model.transcribe_long(wav, cancel_event=cancel)
    assert len(calls) == 1


def test_transcribe_long_ends_the_last_window_at_the_real_file_length(monkeypatch, tmp_path):
    """Speech ending just before the end of the file: the last window stops at the file's real length."""
    speech = [SpeechSegment(0.0, 20.0), SpeechSegment(40.0, 60.2)]
    model, wav = _make_long_model(monkeypatch, tmp_path, speech, total_sec=60.5)
    calls = []

    def fake_window(wav_path, start, end, cancel_event):
        calls.append((start, end))
        return []

    model._transcribe_window = fake_window
    model.transcribe_long(wav)

    # The padding after the last speech would reach 61.2s; the file is 60.5s long
    assert calls[-1][1] == pytest.approx(60.5)


# ---------- Single window ----------

def test_transcribe_window_offsets_converts_and_filters(monkeypatch, tmp_path):
    import src.vad as vad_mod

    model = _bare_model()
    seg_file = tmp_path / "seg.wav"
    seg_file.write_bytes(b"audio")
    monkeypatch.setattr(vad_mod, "extract_segment", lambda *a, **k: str(seg_file))
    model._request = lambda path, dur, cancel: (
        "[1.0][S01]你好[2.0][3.0][S02]冰冰冰冰冰冰冰冰冰冰冰冰[4.0][5.0][S01]  [6.0]",
        False,
    )

    out = model._transcribe_window("in.wav", 100.0, 160.0, None)

    assert [(s.start, s.end, s.speaker, s.text) for s in out] == [
        (101.0, 102.0, "S01", "你好"),  # times shifted by the window start; hallucination and blank segments dropped
    ]
    assert not seg_file.exists()  # the temp file is deleted once used


def test_transcribe_window_raises_cancelled_when_sidecar_cancelled(monkeypatch, tmp_path):
    import src.vad as vad_mod

    model = _bare_model()
    seg_file = tmp_path / "seg.wav"
    seg_file.write_bytes(b"audio")
    monkeypatch.setattr(vad_mod, "extract_segment", lambda *a, **k: str(seg_file))
    model._request = lambda path, dur, cancel: ("[1.0][S01]部分[2.0]", True)

    with pytest.raises(TranscriptionCancelled):
        model._transcribe_window("in.wav", 0.0, 60.0, None)


def test_request_posts_cancel_when_event_set_during_inflight_request():
    """cancel_event set during a request → send /cancel to the sidecar (same req_id)."""
    model = _bare_model()
    model._ensure_alive = lambda cancel_event=None: False
    posts = []
    cancel = threading.Event()

    def fake_post(path, payload, timeout):
        posts.append((path, payload))
        if path == "/transcribe":
            cancel.set()  # simulates the user pressing /stop mid-inference
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and len(posts) < 2:
                time.sleep(0.05)
            return {"text": "", "cancelled": True}
        return {"ok": True}

    model._post_json = fake_post
    text, cancelled = model._request("seg.wav", 60.0, cancel)

    assert cancelled is True
    assert [p for p, _ in posts] == ["/transcribe", "/cancel"]
    assert posts[0][1]["req_id"] == posts[1][1]["req_id"]
    assert not any(t.name == "moss-cancel-watch" and t.is_alive() for t in threading.enumerate())


def test_request_without_cancel_event_does_not_spawn_watcher():
    model = _bare_model()
    model._ensure_alive = lambda cancel_event=None: False
    model._post_json = lambda path, payload, timeout: {"text": "[0.0][S01]hi[1.0]"}
    text, cancelled = model._request("seg.wav", 10.0, None)
    assert text.startswith("[0.0]") and cancelled is False
    assert not any(t.name == "moss-cancel-watch" for t in threading.enumerate())


def _model_whose_connection_breaks(cancel, stop_at):
    """
    A model whose first /transcribe loses its connection and whose second one answers;
    the cancel flag is set at stop_at ("disconnect", "start", or never). Returns
    (model, events): the /transcribe posts and what happened to the process, in order.
    """
    model = _bare_model()
    model._ensure_alive = lambda cancel_event=None: False
    events = []

    def fake_post(path, payload, timeout):
        if path != "/transcribe":
            raise ConnectionRefusedError()  # /cancel: the process it was meant for is gone
        events.append("transcribe")
        if events == ["transcribe"]:
            if stop_at == "disconnect":
                cancel.set()
            raise ConnectionResetError()
        return {"text": "[0.0][S01]hi[1.0]"}

    def fake_start():
        events.append("start")
        if stop_at == "start":
            cancel.set()

    model._post_json = fake_post
    model._terminate_proc = lambda: events.append("terminate")
    model._start_sidecar = fake_start
    return model, events


@pytest.mark.parametrize(
    "stop_at, expected",
    [("disconnect", ["transcribe", "terminate"]), ("start", ["transcribe", "terminate", "start"])],
    ids=["stop before the connection broke", "stop during the restart"],
)
def test_stop_around_a_lost_connection_does_not_send_the_window_again(stop_at, expected):
    """
    The connection of a request breaks (MOSS died, or a Ctrl-C in the terminal reached
    it too). With /stop already pressed the process is stopped, since it may be hung,
    and no new one starts; pressed during the restart, which cannot be interrupted, the
    window is not sent again after the load.
    """
    cancel = threading.Event()
    model, events = _model_whose_connection_breaks(cancel, stop_at)

    with pytest.raises(TranscriptionCancelled):
        model._request("seg.wav", 60.0, cancel)

    assert events == expected


def test_a_lost_connection_without_a_stop_restarts_and_sends_the_window_again():
    cancel = threading.Event()
    model, events = _model_whose_connection_breaks(cancel, stop_at=None)

    text, cancelled = model._request("seg.wav", 60.0, cancel)

    assert text.startswith("[0.0]") and cancelled is False
    assert events == ["transcribe", "terminate", "start", "transcribe"]


def test_http_oom_maps_to_window_too_large():
    import io
    import urllib.error

    model = _bare_model()
    err = urllib.error.HTTPError(
        "http://x", 503, "Service Unavailable", {},
        io.BytesIO(b'{"error": "CUDA OOM", "oom": true}'),
    )
    exc = model._http_error(err)
    assert isinstance(exc, MossWindowTooLarge)

    err2 = urllib.error.HTTPError(
        "http://x", 500, "Internal", {}, io.BytesIO(b'{"error": "boom"}'),
    )
    exc2 = model._http_error(err2)
    assert not isinstance(exc2, MossWindowTooLarge)
    assert "boom" in str(exc2)


# ---------- Background start ----------

def _alive_proc():
    # Can be stopped too: a background start registers close() to run at exit
    return _FakeProc()


def _bg_model(monkeypatch, events, fail=False):
    from src.sidecar_client import SidecarModel

    monkeypatch.setattr(MossModel, "_check_prerequisites", lambda self: None)

    def start(self):
        events.append("start")
        if fail:
            raise RuntimeError("boom")
        self._proc = _alive_proc()

    monkeypatch.setattr(MossModel, "_start_sidecar", start)
    model = MossModel.__new__(MossModel)
    SidecarModel.__init__(model, AppConfig(enable_vocal_separation=True), 8083)
    return model


def test_start_in_background_starts_once_and_ensure_alive_joins(monkeypatch):
    events = []
    model = _bg_model(monkeypatch, events)
    model.start_in_background()
    model.start_in_background()  # a thread already exists: no second one
    assert model._ensure_alive() is False  # alive after join, so no new start
    assert events == ["start"]
    model.start_in_background()  # already running: nothing happens
    assert events == ["start"]


def test_start_in_background_failure_falls_back_to_sync_start(monkeypatch):
    events = []
    model = _bg_model(monkeypatch, events, fail=True)
    model.start_in_background()
    model._join_background_start()
    assert model._proc is None

    def sync_start(self):
        events.append("sync")
        self._proc = _alive_proc()

    monkeypatch.setattr(MossModel, "_start_sidecar", sync_start)
    assert model._ensure_alive() is True
    assert events == ["start", "sync"]


def test_close_waits_for_background_start(monkeypatch):
    """close must wait for the background start to finish before reaping the process, or the thread spawns the sidecar after close."""
    events = []
    gate = threading.Event()

    def slow_start(self):
        gate.wait(5)
        events.append("start")
        self._proc = _alive_proc()

    monkeypatch.setattr(MossModel, "_check_prerequisites", lambda self: None)
    monkeypatch.setattr(MossModel, "_start_sidecar", slow_start)
    monkeypatch.setattr(MossModel, "_terminate_proc", lambda self: events.append("terminate"))
    from src.sidecar_client import SidecarModel

    model = MossModel.__new__(MossModel)
    SidecarModel.__init__(model, AppConfig(enable_vocal_separation=True), 8083)
    model.start_in_background()
    gate.set()
    model.close()
    # close also tries once before the start is over, which finds no process then
    assert "start" in events and events[-1] == "terminate"


def test_transcribe_long_skips_vad_when_speech_given(monkeypatch, tmp_path):
    import src.vad as vad_mod
    from src.vad import SpeechSegment

    speech = [SpeechSegment(0.0, 50.0)]
    model, wav = _make_long_model(monkeypatch, tmp_path, speech, total_sec=50.0)
    monkeypatch.setattr(
        vad_mod, "detect_speech_segments",
        lambda *a, **k: pytest.fail("已給段落就不該再跑 VAD"),
    )
    monkeypatch.setattr(model, "_transcribe_window", lambda *a, **k: [])
    assert model.transcribe_long(wav, speech=speech) == []


# ---- release_gpu ----

def test_release_gpu_posts_release_when_alive(monkeypatch):
    events = []
    model = _bg_model(monkeypatch, events)
    model._ensure_alive()
    posted = []
    monkeypatch.setattr(model, "_post_json", lambda path, payload, timeout: posted.append(path) or {"ok": True})
    monkeypatch.setattr(model, "close", lambda: events.append("close"))
    model.release_gpu()
    assert posted == ["/release"]
    assert "close" not in events


def test_release_gpu_noop_when_not_running(monkeypatch):
    events = []
    model = _bg_model(monkeypatch, events)  # not started yet
    posted = []
    monkeypatch.setattr(model, "_post_json", lambda *a, **k: posted.append(a))
    model.release_gpu()
    assert posted == [] and events == []


def test_release_gpu_falls_back_to_close_on_error(monkeypatch):
    events = []
    model = _bg_model(monkeypatch, events)
    model._ensure_alive()

    def boom(*a, **k):
        raise OSError("sidecar gone")

    monkeypatch.setattr(model, "_post_json", boom)
    monkeypatch.setattr(model, "close", lambda: events.append("close"))
    model.release_gpu()
    assert events[-1] == "close"


def test_sidecar_command_passes_decode_and_vram_margin():
    cfg = AppConfig(asr_engine="moss", moss_decode="hf", moss_vram_margin_mib=256)
    model = MossModel.__new__(MossModel)
    model._config = cfg
    cmd = model._sidecar_command()
    assert cmd[cmd.index("--decode") + 1] == "hf"
    assert cmd[cmd.index("--vram-margin-mib") + 1] == "256"


# ---------- Startup: prerequisites, the device, leaving no process behind ----------

class _FakeProc:
    """Stands in for the sidecar's Popen object: alive until it is terminated."""

    pid = 4242

    def __init__(self, cmd=None, kwargs=None):
        self.cmd, self.kwargs = cmd, kwargs
        # The environment it is started with: without env= that is this process's, now
        self.env = dict((kwargs or {}).get("env") or os.environ)
        self.events = []
        self._code = None

    def poll(self):
        return self._code

    @property
    def returncode(self):
        return self._code

    def terminate(self):
        self.events.append("terminate")
        self._code = -15

    kill = terminate

    def wait(self, timeout=None):
        self.events.append("wait")
        return self._code


_HEALTHY = {"status": "ok", "device": "cuda:0", "pid": _FakeProc.pid}


def _fake_sidecar(monkeypatch, tmp_path, health=_HEALTHY):
    """
    Swap Popen and the /health answer for fakes; the prerequisite checks stay real.

    Nothing answers on the port until a process was started. health is the answer
    after that, or an exception to raise. Returns the list of started processes.
    """
    import subprocess
    import tempfile

    started = []
    real_popen = subprocess.Popen

    def popen(cmd, **kwargs):
        if "moss_server.py" not in cmd[1]:
            return real_popen(cmd, **kwargs)  # not the sidecar: ffmpeg through subprocess.run
        started.append(_FakeProc(cmd, kwargs))
        return started[-1]

    def probe(self, timeout=3.0):
        if not started:
            return None
        if isinstance(health, BaseException):
            raise health
        return health

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(MossModel, "_probe_health", probe)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))  # where moss_sidecar.log goes
    return started


def _installed(tmp_path, monkeypatch, **overrides):
    """Settings whose MOSS and Demucs interpreters and weights exist, on a machine where nvidia-smi answers."""
    weights = tmp_path / "weights"
    weights.mkdir(parents=True)
    (weights / "config.json").write_text("{}")
    for name in ("moss_python", "diar_python"):
        (tmp_path / name).write_text("")
    monkeypatch.setattr(
        "src.gpu_status.query_nvidia_smi", lambda timeout_sec: "NVIDIA GeForce RTX 4060, 2100, 8188, 3, 45"
    )
    fields = {
        "asr_engine": "local",
        "moss_python": str(tmp_path / "moss_python"),
        "diar_python": str(tmp_path / "diar_python"),
        "moss_model_dir": str(weights),
    }
    return AppConfig(**{**fields, **overrides})


def test_local_engine_refuses_to_start_without_a_gpu(monkeypatch, tmp_path):
    import subprocess

    from src.gpu_status import NvidiaSmiNoOutput

    started = _fake_sidecar(monkeypatch, tmp_path)
    config = _installed(tmp_path, monkeypatch)
    for error in (
        FileNotFoundError("nvidia-smi"),
        NvidiaSmiNoOutput("nvidia-smi printed nothing"),
        subprocess.TimeoutExpired("nvidia-smi", 10),
    ):
        def query(timeout_sec, error=error):
            raise error

        monkeypatch.setattr("src.gpu_status.query_nvidia_smi", query)

        with pytest.raises(Exception) as excinfo:
            MossModel(config)
        assert "nvidia-smi" in str(excinfo.value)
        assert "ASR_ENGINE=local" in str(excinfo.value)
    assert started == []


def test_local_engine_refuses_to_start_without_the_moss_environment_or_weights(monkeypatch, tmp_path):
    started = _fake_sidecar(monkeypatch, tmp_path)
    empty = tmp_path / "empty-weights"  # what a download that broke off leaves behind
    empty.mkdir()
    for field, path in (
        ("moss_python", str(tmp_path / "no-such-python")),
        ("moss_model_dir", str(tmp_path / "no-such-weights")),
        ("moss_model_dir", str(empty)),
    ):
        config = _installed(tmp_path / field / os.path.basename(path), monkeypatch, **{field: path})

        with pytest.raises(FileNotFoundError) as excinfo:
            MossModel(config)
        assert path in str(excinfo.value)
        assert "scripts/setup_local_gpu.py" in str(excinfo.value)
    assert started == []


def test_local_engine_needs_the_demucs_environment_only_with_vocal_separation(monkeypatch, tmp_path):
    _fake_sidecar(monkeypatch, tmp_path)
    missing = str(tmp_path / "no-such-python")

    with pytest.raises(FileNotFoundError) as excinfo:
        MossModel(_installed(tmp_path / "on", monkeypatch, diar_python=missing, enable_vocal_separation=True))
    assert missing in str(excinfo.value)
    assert "scripts/setup_local_gpu.py" in str(excinfo.value)

    model = MossModel(_installed(tmp_path / "off", monkeypatch, diar_python=missing, enable_vocal_separation=False))
    model.close()


def test_container_engine_checks_neither_the_gpu_nor_the_demucs_environment(monkeypatch, tmp_path):
    from src.config import CONTAINER_ENGINE

    _fake_sidecar(monkeypatch, tmp_path)
    config = _installed(
        tmp_path, monkeypatch,
        asr_engine=CONTAINER_ENGINE, enable_vocal_separation=True, diar_python=str(tmp_path / "no-such-python"),
    )
    queries = []
    monkeypatch.setattr("src.gpu_status.query_nvidia_smi", lambda timeout_sec: queries.append(timeout_sec))

    MossModel(config)  # vocal separation on: checks the prerequisites and starts later

    assert queries == []


def test_a_sidecar_that_is_not_on_cuda_fails_the_start(monkeypatch, tmp_path):
    started = _fake_sidecar(
        monkeypatch, tmp_path, health={"status": "ok", "device": "cpu", "pid": _FakeProc.pid}
    )

    with pytest.raises(Exception, match="cpu"):
        MossModel(_installed(tmp_path, monkeypatch))

    [proc] = started
    assert proc.events == ["terminate", "wait"]


def test_ctrl_c_during_a_start_stops_the_sidecar(monkeypatch, tmp_path):
    started = _fake_sidecar(monkeypatch, tmp_path, health=KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt):
        MossModel(_installed(tmp_path, monkeypatch))

    [proc] = started
    assert proc.events == ["terminate", "wait"]


def test_exit_during_a_background_start_leaves_no_sidecar(tmp_path):
    """The program ends while the sidecar is still loading: the sidecar must not outlive it."""
    import subprocess

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pid_file = tmp_path / "sidecar.pid"
    # A sidecar that never answers /health: the port is one nothing listens on
    code = f"""
import sys, tempfile, time
tempfile.tempdir = {str(tmp_path)!r}
from src.config import AppConfig
from src.moss_model import MossModel

MossModel._check_prerequisites = lambda self: None
MossModel._sidecar_command = lambda self: [sys.executable, "-c", "import time; time.sleep(600)"]

def main():
    model = MossModel(AppConfig(asr_engine="moss", enable_vocal_separation=True, moss_port=1))
    model.start_in_background()
    while model._proc is None:
        time.sleep(0.01)
    open({str(pid_file)!r}, "w").write(str(model._proc.pid))

main()
"""
    # The limit only catches a hang (the startup timeout is 300 s); it is not the verdict
    proc = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    pid = int(pid_file.read_text())
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    os.kill(pid, 9)  # do not leave it behind when the test fails
    pytest.fail("the sidecar outlived the program that started it")


def test_exit_right_after_the_spawn_leaves_no_sidecar(tmp_path):
    """The program ends when the sidecar exists but the start on the background thread has not got it back from Popen yet."""
    import subprocess

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pid_file = tmp_path / "sidecar.pid"
    code = f"""
import atexit, subprocess, sys, tempfile, threading, time
tempfile.tempdir = {str(tmp_path)!r}
from src.config import AppConfig
from src.moss_model import MossModel

MossModel._check_prerequisites = lambda self: None
MossModel._sidecar_command = lambda self: [sys.executable, "-c", "import time; time.sleep(600)"]
spawned, exiting = threading.Event(), threading.Event()

class HeldPopen(subprocess.Popen):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        open({str(pid_file)!r}, "w").write(str(self.pid))
        spawned.set()
        exiting.wait()  # the process runs, the caller does not have it yet

subprocess.Popen = HeldPopen

def main():
    model = MossModel(AppConfig(asr_engine="moss", enable_vocal_separation=True, moss_port=1))
    model.start_in_background()

    def hand_over():
        exiting.set()
        while model._proc is None:
            time.sleep(0.01)

    # Runs first at exit (last registered): the exit has begun, and the start gets its process
    atexit.register(hand_over)
    spawned.wait()

main()
"""
    # The limit only catches a hang (the startup timeout is 300 s); it is not the verdict
    proc = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    pid = int(pid_file.read_text())
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    os.kill(pid, 9)  # do not leave it behind when the test fails
    pytest.fail("the sidecar outlived the program that started it")


def test_a_sidecar_stopped_before_the_health_wait_ends_the_start(monkeypatch, tmp_path):
    """close() on another thread stops the new process and clears it just before the start begins to wait for /health."""
    started = _fake_sidecar(monkeypatch, tmp_path)

    def probe(self, timeout=3.0):
        if started:
            raise AssertionError("still waiting for the health of a stopped sidecar")

    wait_healthy = MossModel._wait_healthy

    def stopped_meanwhile(self, *args):
        self._terminate_proc()  # what close() does
        wait_healthy(self, *args)

    monkeypatch.setattr(MossModel, "_probe_health", probe)
    monkeypatch.setattr(MossModel, "_wait_healthy", stopped_meanwhile)

    with pytest.raises(RuntimeError, match="exit code"):
        MossModel(_installed(tmp_path, monkeypatch))


def test_stop_while_waiting_for_the_sidecar_to_load_does_not_wait_for_it(monkeypatch):
    """The start goes on in the background and serves the next request."""
    from src.sidecar_client import SidecarModel

    events = []
    loaded = threading.Event()

    def slow_start(self):
        events.append("start")
        loaded.wait()
        self._proc = _alive_proc()

    monkeypatch.setattr(MossModel, "_check_prerequisites", lambda self: None)
    monkeypatch.setattr(MossModel, "_start_sidecar", slow_start)
    model = MossModel.__new__(MossModel)
    SidecarModel.__init__(model, AppConfig(enable_vocal_separation=True), 8083)
    model._post_json = lambda path, payload, timeout: {"text": "[0.0][S01]hi[1.0]"}

    class _Cancel(threading.Event):
        """Tells the test when the request has started to wait on the flag."""

        def __init__(self):
            super().__init__()
            self.watched = threading.Event()

        def is_set(self):
            self.watched.set()
            return super().is_set()

        def wait(self, timeout=None):
            self.watched.set()
            return super().wait(timeout)

    cancel = _Cancel()
    raised = []

    def first_request():
        try:
            model._request("seg.wav", 10.0, cancel)
        except BaseException as e:
            raised.append(e)

    model.start_in_background()
    thread = threading.Thread(target=first_request)
    thread.start()
    # The limits only catch a hang; a request that waits for the load is released below
    cancel.watched.wait(10)
    cancel.set()
    thread.join(10)
    stopped_before_the_load_ended = not thread.is_alive()
    loaded.set()
    thread.join()

    assert stopped_before_the_load_ended
    assert [type(e) for e in raised] == [TranscriptionCancelled]
    text, cancelled = model._request("seg.wav", 10.0, None)
    assert text.startswith("[0.0]") and cancelled is False
    assert events == ["start"]


def _loading_model(monkeypatch, events, loading, loaded, fail_first=False):
    """A model whose start blocks until `loaded` is set (`loading` tells that it began); the first start can fail instead."""
    from src.sidecar_client import SidecarModel

    def start(self):
        events.append("start")
        if fail_first and events == ["start"]:
            raise RuntimeError("boom")
        loading.set()
        loaded.wait()
        self._proc = _alive_proc()

    monkeypatch.setattr(MossModel, "_check_prerequisites", lambda self: None)
    monkeypatch.setattr(MossModel, "_start_sidecar", start)
    model = MossModel.__new__(MossModel)
    SidecarModel.__init__(model, AppConfig(enable_vocal_separation=True), 8083)
    return model


def _stop_while_it_loads(call, waiting, cancel, loaded):
    """
    Run call on a thread, set the cancel flag once `waiting` is set, and only then let
    the load end. Returns (what call raised, or None; whether it ended before the load).
    """
    raised = []

    def target():
        try:
            call()
            raised.append(None)
        except BaseException as e:
            raised.append(e)

    thread = threading.Thread(target=target)
    thread.start()
    # The limits only catch a hang; a call that waits for the load is released below
    waiting.wait(10)
    cancel.set()
    thread.join(10)
    ended_before_the_load = not thread.is_alive()
    loaded.set()
    thread.join()
    return raised[0], ended_before_the_load


def test_stop_while_the_next_file_waits_for_the_load_before_vocal_separation(monkeypatch, tmp_path):
    """
    The first file was stopped while MOSS loaded and the load goes on. The next file
    waits for it before vocal separation: /stop ends that wait too, and neither
    /release nor the separation follows.
    """
    import src.audio_utils as audio_mod
    from src import transcriber

    events, posted = [], []
    loading, loaded, waiting = threading.Event(), threading.Event(), threading.Event()
    model = _loading_model(monkeypatch, events, loading, loaded)
    model._post_json = lambda path, payload, timeout: posted.append(path) or {}
    release_gpu = model.release_gpu

    def watched_release_gpu(**kwargs):
        waiting.set()
        release_gpu(**kwargs)

    model.release_gpu = watched_release_gpu
    monkeypatch.setattr(transcriber, "convert_to_wav", lambda p, cancel_event=None: p)
    monkeypatch.setattr(audio_mod, "convert_to_wav_hq", lambda p, cancel_event=None: p)
    monkeypatch.setattr(audio_mod, "separate_vocals", lambda *a, **k: events.append("demucs"))
    model.start_in_background()  # what the stopped first file left running
    cancel = threading.Event()

    raised, ended_before_the_load = _stop_while_it_loads(
        lambda: transcriber.transcribe_file(
            model, str(tmp_path / "next.wav"), AppConfig(enable_vocal_separation=True), cancel_event=cancel
        ),
        waiting, cancel, loaded,
    )

    assert ended_before_the_load
    assert isinstance(raised, TranscriptionCancelled)
    assert posted == [] and events == ["start"]
    model.release_gpu()  # the load ended meanwhile: the file after that releases as usual
    assert posted == ["/release"] and events == ["start"]


@pytest.mark.parametrize("background_start_failed", [False, True])
def test_stop_while_a_request_starts_the_sidecar_itself(monkeypatch, background_start_failed):
    """
    Vocal separation failed, so nothing started MOSS in the background, or that start
    failed: the request starts it. /stop does not wait for this load either and sends
    nothing; the load goes on and serves the next request.
    """
    events, posted = [], []
    loading, loaded = threading.Event(), threading.Event()
    model = _loading_model(monkeypatch, events, loading, loaded, fail_first=background_start_failed)
    model._post_json = lambda path, payload, timeout: posted.append(path) or {"text": "[0.0][S01]hi[1.0]"}
    if background_start_failed:
        model.start_in_background()
    cancel = threading.Event()

    raised, ended_before_the_load = _stop_while_it_loads(
        lambda: model._request("seg.wav", 10.0, cancel), loading, cancel, loaded
    )

    assert ended_before_the_load
    assert isinstance(raised, TranscriptionCancelled)
    assert posted == []
    text, cancelled = model._request("seg.wav", 10.0, None)
    assert text.startswith("[0.0]") and cancelled is False
    assert events == ["start"] * (2 if background_start_failed else 1)


def test_a_start_that_fails_under_a_cancel_flag_raises_its_error(monkeypatch):
    events = []
    model = _bg_model(monkeypatch, events, fail=True)

    with pytest.raises(RuntimeError, match="boom"):
        model._request("seg.wav", 10.0, threading.Event())

    assert events == ["start"]


def test_stop_just_as_the_load_ends_is_still_a_cancel(monkeypatch):
    """The flag was set while the wait slept between two looks, and the load ended before the next one."""
    events, posted = [], []
    model = _bg_model(monkeypatch, events)
    model._post_json = lambda path, payload, timeout: posted.append(path) or {}
    model.start_in_background()
    model._start_thread.join()
    cancel = threading.Event()
    cancel.set()

    with pytest.raises(TranscriptionCancelled):
        model.release_gpu(cancel_event=cancel)

    assert posted == []
