import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Imported here, with the real modal SDK: the fake_modal fixture has no Image or App
import modal_app
from src import modal_remote
from src.asr_model import load_model
from src.config import AppConfig
from src.modal_remote import (
    RemoteAuthError,
    RemoteCallTimeout,
    RemoteConnectionError,
    RemoteNotDeployedError,
    RemoteTranscriber,
)


PENDING = object()
_MAX_TEST_POLLS = 10_000


class _RunawayPolling(BaseException):
    """Runaway polling: a failing test whose stop condition is not built yet fails at once instead of hanging.

    It inherits BaseException, so the code's `except Exception` cannot catch it.
    """


class _FakeHandle:
    def __init__(self, backend):
        self._backend = backend
        self.call_id = "fc-123"

    def poll(self):
        self._backend.poll_calls += 1
        if self._backend.poll_calls > _MAX_TEST_POLLS:
            raise _RunawayPolling(f"輪詢超過 {_MAX_TEST_POLLS} 次仍未結束")
        script = self._backend.poll_script
        item = script.pop(0) if script else PENDING
        if callable(item):  # lets a test trigger an action at a given poll (setting the cancel flag, say)
            item = item()
        if isinstance(item, BaseException):
            raise item
        if item is PENDING:
            return False, None
        return True, item

    def cancel(self):
        self._backend.cancel_calls += 1
        if self._backend.cancel_error is not None:
            raise self._backend.cancel_error


class _FakeBackend:
    """Fake backend implementing the ModalBackend interface; each behavior can be overridden in a test.

    poll_script holds PENDING / a result dict / an exception in turn; once it runs out it
    always reports not done.
    progress_script holds what read_progress returns in turn (container progress
    entries); None once it runs out.
    """

    def __init__(self):
        self.verify_error = None
        self.verify_calls = 0
        self.uploads = []  # (local_path, remote_rel_path)
        self.spawn_calls = []
        self.poll_script = []
        self.poll_calls = 0
        self.cancel_calls = 0
        self.cancel_error = None
        self.progress_script = []
        self.progress_error = None
        self.removed = []
        self.remove_error = None
        self.cleared = []
        self.listing = []  # (path, mtime)
        self.list_error = None
        self.gpu_snapshots = {}  # job_id -> {"csv", "at"}
        self.snapshot_reads = []
        self.containers = 0
        self.container_queries = 0
        self.container_error = None

    def verify_deployed(self):
        self.verify_calls += 1
        if self.verify_error is not None:
            raise self.verify_error

    def upload(self, local_path, remote_rel_path):
        self.uploads.append((local_path, remote_rel_path))

    def spawn(self, **kwargs):
        self.spawn_calls.append(kwargs)
        return _FakeHandle(self)

    def read_progress(self, job_id):
        if self.progress_error is not None:
            raise self.progress_error
        return self.progress_script.pop(0) if self.progress_script else None

    def clear_progress(self, job_id):
        self.cleared.append(job_id)

    def remove_upload(self, path):
        if self.remove_error is not None:
            raise self.remove_error
        self.removed.append(path)

    def list_uploads(self):
        if self.list_error is not None:
            raise self.list_error
        return list(self.listing)

    def read_gpu_snapshot(self, job_id):
        self.snapshot_reads.append(job_id)
        return self.gpu_snapshots.get(job_id)

    def container_count(self):
        self.container_queries += 1
        if self.container_error is not None:
            raise self.container_error
        return self.containers


class _FakeClock:
    """Monotonic clock stand-in: sleep advances by step (by the given seconds when step=None)."""

    def __init__(self, step=None):
        self.now = 1000.0
        self.step = step

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds if self.step is None else self.step


def _engine(backend, config=None, clock=None, duration=600.0, probe_duration=None, **overrides):
    clock = clock or _FakeClock()
    return RemoteTranscriber(
        config or _modal_config(),
        backend=backend,
        clock=clock,
        sleep=clock.sleep,
        probe_duration=probe_duration or (lambda path: duration),
        **overrides,
    )


def _two_segments():
    return {
        "language": "zh",
        "segments": [
            {"text": "你好", "start": 1.0, "end": 2.0, "speaker": "Speaker 1"},
            {"text": "Hi", "start": 2.5, "end": 3.0, "speaker": "Speaker 2"},
        ],
        "gpu": None,
    }


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "會議.m4a"
    path.write_bytes(b"m4a" * 100)
    return str(path)


@pytest.fixture
def modal_credentials(monkeypatch):
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test")


@pytest.fixture
def no_subprocess(monkeypatch):
    def _forbidden(*args, **kwargs):
        raise AssertionError("遠端引擎不可啟動本機子行程")

    monkeypatch.setattr(subprocess, "Popen", _forbidden)


def _modal_config(**overrides):
    config = AppConfig(asr_engine="modal")
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


# --- 2.2 Engine registration ---


def test_load_model_returns_remote_engine_without_starting_processes(
    monkeypatch, modal_credentials, no_subprocess
):
    monkeypatch.setattr(modal_remote, "ModalBackend", _FakeBackend)

    model = load_model(_modal_config())

    assert hasattr(model, "transcribe_remote")
    assert not hasattr(model, "close")


def test_remote_engine_rejects_per_segment_transcribe(modal_credentials):
    model = RemoteTranscriber(_modal_config(), backend=_FakeBackend())

    with pytest.raises(NotImplementedError):
        model.transcribe("seg.wav")


# --- 2.3 Preflight checks ---


def test_missing_credentials_names_the_token_variable(monkeypatch, tmp_path):
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))

    with pytest.raises(RuntimeError, match="MODAL_TOKEN_ID"):
        RemoteTranscriber(_modal_config(), backend=_FakeBackend())


def test_modal_toml_counts_as_credentials(monkeypatch, tmp_path):
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".modal.toml").write_text("[default]\n", encoding="utf-8")

    RemoteTranscriber(_modal_config(), backend=_FakeBackend())


@pytest.mark.parametrize(
    "error, expected",
    [
        (RemoteNotDeployedError("asr-bot not found"), "modal deploy"),
        (RemoteAuthError("token rejected"), "MODAL_TOKEN_ID"),
        (RemoteConnectionError("dns failure"), "connect"),
    ],
)
def test_deployment_check_failures_become_actionable_errors(
    modal_credentials, error, expected
):
    backend = _FakeBackend()
    backend.verify_error = error

    with pytest.raises(RuntimeError, match=expected):
        RemoteTranscriber(_modal_config(), backend=backend)


def test_ready_backend_loads_and_checks_deployment_once(modal_credentials, no_subprocess):
    backend = _FakeBackend()

    RemoteTranscriber(_modal_config(), backend=backend)

    assert backend.verify_calls == 1


# --- 4.1 Upload, job id, settings subset ---


def test_upload_keeps_extension_and_submits_paths_not_bytes(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [_two_segments()]
    config = _modal_config(vad_threshold=0.3, enable_vocal_separation=True,
                           telegram_bot_token="123:secret")

    _engine(backend, config).transcribe_remote(audio)

    (local, remote), = backend.uploads
    assert local == audio
    job_id = backend.spawn_calls[0]["job_id"]
    assert remote.startswith(job_id) and remote.endswith("/audio.m4a")
    submitted = backend.spawn_calls[0]
    assert submitted["audio_path"] == remote
    assert not any(isinstance(v, (bytes, bytearray)) for v in submitted.values())
    settings = submitted["settings"]
    assert settings["vad_threshold"] == 0.3
    assert settings["enable_vocal_separation"] is True
    assert {"telegram_bot_token", "moss_python", "diar_python"}.isdisjoint(settings)


def test_each_job_gets_its_own_id_and_path(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [_two_segments(), _two_segments()]
    engine = _engine(backend)

    engine.transcribe_remote(audio)
    engine.transcribe_remote(audio)

    first, second = backend.spawn_calls
    assert first["job_id"] != second["job_id"]
    assert first["audio_path"] != second["audio_path"]


class _SpyLogger:
    def __init__(self):
        self.records = []

    def _log(level):
        def method(self, msg, *args, **kwargs):
            self.records.append((level, str(msg)))
        return method

    debug = _log("DEBUG")
    info = _log("INFO")
    warning = _log("WARNING")
    error = _log("ERROR")

    def text(self, level=None):
        return "\n".join(m for lv, m in self.records if level is None or lv == level)


def _spied(engine):
    engine._logger = _SpyLogger()
    return engine


# --- 4.2 Polling until done ---


def test_polls_until_done_and_builds_transcript(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [PENDING, PENDING, _two_segments()]

    result = _engine(backend).transcribe_remote(audio)

    assert backend.poll_calls == 3
    assert result.text == "你好Hi"
    assert len(result.time_stamps) == 2
    assert result.formatted_text.splitlines() == [
        "[Speaker 1] [00:01 - 00:02]  你好",
        "[Speaker 2] [00:02 - 00:03]  Hi",
    ]


def test_timestamps_off_keeps_speakers(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [_two_segments()]

    result = _engine(backend, _modal_config(enable_timestamps=False)).transcribe_remote(audio)

    assert "[Speaker 1]" in result.formatted_text
    assert " - " not in result.formatted_text


def test_no_speech_gives_empty_transcript(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [{"language": "zh", "segments": [], "gpu": None}]

    result = _engine(backend).transcribe_remote(audio)

    assert result.text == "" and result.formatted_text == ""


def test_gpu_name_only_goes_to_log(modal_credentials, audio):
    with_gpu, without_gpu = _FakeBackend(), _FakeBackend()
    with_gpu.poll_script = [dict(_two_segments(), gpu="NVIDIA A10")]
    without_gpu.poll_script = [_two_segments()]
    engine = _spied(_engine(with_gpu))

    result = engine.transcribe_remote(audio)

    assert "NVIDIA A10" in engine._logger.text()
    assert result == _engine(without_gpu).transcribe_remote(audio)


# --- 4.3 Cleanup at the end ---


def test_success_removes_upload_dir_and_progress(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [_two_segments()]

    _engine(backend).transcribe_remote(audio)

    job_id = backend.spawn_calls[0]["job_id"]
    assert backend.removed == [job_id]
    assert backend.cleared == [job_id]


def test_cleanup_failure_keeps_result_and_warns(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [_two_segments()]
    backend.remove_error = ConnectionError("volume unreachable")
    engine = _spied(_engine(backend))

    result = engine.transcribe_remote(audio)

    assert result.text == "你好Hi"
    assert "volume unreachable" in engine._logger.text("WARNING")


# --- 4.4 Tolerating transient errors, cancelling before giving up ---


def test_short_disconnects_are_retried(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [ConnectionError("reset"), ConnectionError("reset"), _two_segments()]

    result = _engine(backend).transcribe_remote(audio)

    assert result.text == "你好Hi"
    assert backend.cancel_calls == 0


def test_five_consecutive_poll_failures_cancel_then_fail(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [ConnectionError("down")] * 5

    with pytest.raises(RuntimeError, match="remote"):
        _engine(backend).transcribe_remote(audio)

    assert backend.cancel_calls == 1


# --- 4.5 Remote failures and format mismatches ---


def test_remote_failure_is_not_retried(modal_credentials, audio):
    from src.modal_remote import RemoteJobFailed

    backend = _FakeBackend()
    backend.poll_script = [RemoteJobFailed("RuntimeError: CUDA out of memory")]

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        _engine(backend).transcribe_remote(audio)

    assert backend.poll_calls == 1
    assert backend.cancel_calls == 0


def test_payload_without_segments_is_an_error(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [{"language": "zh"}]

    with pytest.raises(RuntimeError, match="format"):
        _engine(backend).transcribe_remote(audio)


# --- Damaged audio: the unreadable-file error and the damage flag come back from the GPU side ---


@pytest.mark.parametrize(
    "remote_message, damaged",
    [
        ("DamagedAudioError: moov atom not found", True),
        ("ValueError: DamagedAudioError: x", False),
    ],
)
def test_unreadable_audio_is_told_apart_by_the_start_of_the_remote_message(
    fake_modal, modal_credentials, audio, remote_message, damaged
):
    """Through the real backend and poll: nothing on the way may put a prefix before the type name."""
    from src.audio_utils import DamagedAudioError

    fake_modal.get_error = RuntimeError(remote_message)
    engine = _engine(_real_backend())

    with pytest.raises(RuntimeError, match=remote_message.split(": ")[-1]) as err:
        engine.transcribe_remote(audio)

    assert isinstance(err.value, DamagedAudioError) == damaged
    names = [event[0] for event in fake_modal.events]
    assert names.count("get") == 1  # not retried
    assert "cancel" not in names
    job_id = next(event[1]["job_id"] for event in fake_modal.events if event[0] == "spawn")
    assert fake_modal.events.count(("remove_file", job_id, True)) == 1
    assert fake_modal.events.count(("dict.pop", job_id)) == 1


def _one_segment(**extra):
    return {
        "language": "zh",
        "segments": [{"text": "你好", "start": 1.0, "end": 2.0, "speaker": "Speaker 1"}],
        "gpu": None,
        **extra,
    }


def _remote_result(audio, payload):
    backend = _FakeBackend()
    backend.poll_script = [payload]
    return _engine(backend).transcribe_remote(audio)


def test_damage_flag_is_restored_and_defaults_to_false(modal_credentials, audio):
    flagged = _remote_result(audio, _one_segment(audio_damaged=True))
    silent = _remote_result(audio, {"language": "zh", "segments": [], "gpu": None, "audio_damaged": True})
    older_gpu_side = _remote_result(audio, _one_segment())

    assert flagged.audio_damaged is True and flagged.text == "你好"
    assert silent.audio_damaged is True and silent.text == ""
    assert older_gpu_side.audio_damaged is False


def test_damaged_spans_are_restored_and_marked_in_the_transcript(modal_credentials, audio):
    segments = [
        {"text": "甲", "start": 0.0, "end": 30.0, "speaker": "Speaker 1"},
        {"text": "乙", "start": 37.0, "end": 50.0, "speaker": "Speaker 1"},
    ]
    payload = {"language": "zh", "segments": segments, "gpu": None, "audio_damaged": [[31.2, 36.5]]}

    located = _remote_result(audio, payload)
    silent = _remote_result(audio, dict(payload, segments=[]))

    assert located.audio_damaged == [(31.2, 36.5)]
    assert located.formatted_text.splitlines()[1] == "[00:31 - 00:37]（這段聲音損壞，無法辨識）"
    assert silent.audio_damaged == [(31.2, 36.5)]
    assert silent.text == "" and silent.formatted_text == ""


@pytest.mark.parametrize(
    "value",
    [
        "yes", 1, [], [5.0, 8.0], [[5.0]], [[5.0, 5.0]], [[8.0, 5.0]], [[-1.0, 2.0]],
        [["5", 8.0]], [[True, 8.0]], [[1.0, 2.0], [3.0]], [[1.0, float("inf")]],
    ],
)
def test_malformed_damage_flag_is_a_format_error(modal_credentials, audio, value):
    from src.audio_utils import DamagedAudioError

    with pytest.raises(RuntimeError, match="format") as err:
        _remote_result(audio, _one_segment(audio_damaged=value))

    assert not isinstance(err.value, DamagedAudioError)


# --- 4.6 Cancelling (/stop and Ctrl-C) ---


def test_stop_during_polling_cancels_remote_job(modal_credentials, audio):
    import threading

    from src.transcriber import TranscriptionCancelled

    cancel = threading.Event()
    backend = _FakeBackend()
    backend.poll_script = [lambda: (cancel.set(), PENDING)[1]]

    with pytest.raises(TranscriptionCancelled):
        _engine(backend).transcribe_remote(audio, cancel_event=cancel)

    assert backend.cancel_calls == 1


def test_stop_before_submit_skips_spawn_and_removes_upload(modal_credentials, audio):
    import threading

    from src.transcriber import TranscriptionCancelled

    cancel = threading.Event()
    cancel.set()
    backend = _FakeBackend()

    with pytest.raises(TranscriptionCancelled):
        _engine(backend).transcribe_remote(audio, cancel_event=cancel)

    assert backend.spawn_calls == []
    assert len(backend.uploads) == 1
    job_dir = backend.uploads[0][1].split("/")[0]
    assert backend.removed == [job_dir]


def test_failed_cancel_call_still_reports_cancelled(modal_credentials, audio):
    import threading

    from src.transcriber import TranscriptionCancelled

    cancel = threading.Event()
    backend = _FakeBackend()
    backend.poll_script = [lambda: (cancel.set(), PENDING)[1]]
    backend.cancel_error = ConnectionError("cancel lost")

    with pytest.raises(TranscriptionCancelled):
        _engine(backend).transcribe_remote(audio, cancel_event=cancel)


def test_ctrl_c_cancels_remote_cleans_up_and_reraises(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [PENDING, KeyboardInterrupt()]

    with pytest.raises(KeyboardInterrupt):
        _engine(backend).transcribe_remote(audio)

    job_id = backend.spawn_calls[0]["job_id"]
    assert backend.cancel_calls == 1
    assert backend.removed == [job_id]
    assert backend.cleared == [job_id]


# --- 4.7 Progress reports ---


def _entry(stage, run="r1"):
    return {"run": run, "stage": stage}


def test_progress_reports_upload_wait_then_only_changed_stages(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [PENDING, PENDING, PENDING, _two_segments()]
    backend.progress_script = [_entry("人聲分離"), _entry("人聲分離"), _entry("語音辨識 第 1／8 段")]
    stages = []

    _engine(backend).transcribe_remote(
        audio, on_progress=lambda text, run=None: stages.append((text, run))
    )

    assert stages[0] == ("上傳中（1 KB）", None)  # 300 bytes: under 1 MB uses KB, always rounded up
    assert stages[1] == ("等待 GPU 啟動", None)
    # Container stages carry their run, so the bot can tell a rerun
    assert stages[2:] == [("人聲分離", "r1"), ("語音辨識 第 1／8 段", "r1")]


class _StoreBackend(_FakeBackend):
    """Progress read from a dict that real run_job entries are written into."""

    def __init__(self):
        super().__init__()
        self.store = {}

    def write(self, job_id, item):
        self.store[job_id] = item

    def read_progress(self, job_id):
        return self.store.get("job")


class _NullVolume:
    def reload(self):
        pass

    def commit(self):
        pass


def _container_run(monkeypatch, sink):
    """
    Run the real run_job once and return the on_progress it gave the pipeline.

    Calling it later writes entries exactly as that run would, so a test can
    interleave one run's stages with the client's polls.
    """
    from src import remote_pipeline
    from src.remote_pipeline import PipelineState, run_job
    from src.transcriber import TranscriptResult

    captured = []

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        captured.append(on_progress)
        return TranscriptResult()

    monkeypatch.setattr(remote_pipeline, "transcribe_file", fake_transcribe)
    run_job(
        "job", "job/audio.m4a", {},
        state=PipelineState(AppConfig(), lambda config: object()),
        uploads_volume=_NullVolume(),
        cache_volume=_NullVolume(),
        progress_sink=sink,
    )
    return captured[0]


def test_rerun_repeating_a_stage_is_still_reported(modal_credentials, audio, monkeypatch):
    backend = _StoreBackend()
    first = _container_run(monkeypatch, backend.write)
    rerun = _container_run(monkeypatch, backend.write)  # the container crashed; a new run starts over
    backend.poll_script = [
        lambda: first("轉檔") or PENDING,
        lambda: first("語音辨識 第 3／8 段") or PENDING,
        lambda: rerun("轉檔") or PENDING,
        _two_segments(),
    ]
    stages = []

    _engine(backend).transcribe_remote(
        audio, on_progress=lambda text, run=None: stages.append((text, run))
    )

    first_run, second_run = stages[2][1], stages[4][1]
    assert first_run and second_run and first_run != second_run
    assert stages[2:] == [
        ("轉檔", first_run),
        ("語音辨識 第 3／8 段", first_run),
        ("轉檔", second_run),
    ]


def test_rerun_reports_keep_the_step_list_in_sync(modal_credentials, audio, monkeypatch):
    from src import telegram_text as tt

    backend = _StoreBackend()
    first = _container_run(monkeypatch, backend.write)
    rerun = _container_run(monkeypatch, backend.write)
    backend.poll_script = [
        lambda: first("語音辨識 第 3／8 段") or PENDING,
        lambda: rerun("轉檔") or PENDING,
        _two_segments(),
    ]
    events = []

    _engine(backend).transcribe_remote(
        audio, on_progress=lambda text, run=None: events.append((text, len(events), run))
    )

    text = tt.render_progress("a.m4a", tt.progress_plan(True), events, None)
    assert text.splitlines()[-3:] == ["⏳ 轉檔", "▫️ 人聲分離", "▫️ 語音辨識"]
    assert "3／8" not in text
    assert tt.progress_step_label(events) == "轉檔"


def test_progress_entry_that_is_not_a_dict_is_ignored(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [PENDING, _two_segments()]
    backend.progress_script = ["轉檔"]  # an older container wrote bare strings
    stages = []

    result = _engine(backend).transcribe_remote(
        audio, on_progress=lambda text, run=None: stages.append(text)
    )

    assert "轉檔" not in stages
    assert result.text == "你好Hi"


def test_real_sink_format_reaches_reporter_through_real_backend(
    fake_modal, modal_credentials, monkeypatch
):
    from src import remote_pipeline
    from src.remote_pipeline import PipelineState, run_job
    from src.transcriber import TranscriptResult

    monkeypatch.setattr(modal_app, "progress_dict", fake_modal.dict_store)
    engine = _engine(_real_backend())
    stages = []
    reporter = modal_remote._StageReporter(
        lambda text, run=None: stages.append((text, run)), engine._logger
    )

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        for text in ("轉檔", "人聲分離"):
            on_progress(text)
            engine._report_remote_stage("job", reporter)  # the client polls in between
        return TranscriptResult()

    monkeypatch.setattr(remote_pipeline, "transcribe_file", fake_transcribe)
    run_job(
        "job", "job/audio.m4a", {},
        state=PipelineState(AppConfig(), lambda config: object()),
        uploads_volume=_NullVolume(),
        cache_volume=_NullVolume(),
        progress_sink=modal_app.store_progress,
    )

    assert [text for text, _ in stages] == ["轉檔", "人聲分離"]
    run = stages[0][1]
    assert isinstance(run, str) and run
    assert stages[1][1] == run


def test_progress_read_failures_do_not_affect_transcription(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [PENDING, _two_segments()]
    backend.progress_error = ConnectionError("dict unreachable")

    result = _engine(backend).transcribe_remote(audio, on_progress=lambda text, run=None: None)

    assert result.text == "你好Hi"


def test_failing_progress_callback_does_not_affect_transcription(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [PENDING, _two_segments()]
    backend.progress_script = [_entry("人聲分離")]

    def broken(text, run=None):
        raise RuntimeError("telegram down")

    result = _engine(backend).transcribe_remote(audio, on_progress=broken)

    assert result.text == "你好Hi"


# --- 4.8 Local deadline, logging failed cancels ---


def test_short_file_times_out_at_twenty_minutes(modal_credentials, audio):
    backend = _FakeBackend()
    clock = _FakeClock(step=601)  # 1202 seconds have passed by the third poll

    with pytest.raises(RuntimeError, match="timed out") as err:
        _engine(backend, clock=clock, duration=600.0).transcribe_remote(audio)

    assert "1200" in str(err.value)
    assert backend.cancel_calls == 1


def test_long_file_gets_half_its_duration(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [PENDING, PENDING, _two_segments()]
    clock = _FakeClock(step=1000)  # the third poll is 2000 seconds after submission; the deadline is 2079 seconds

    result = _engine(backend, clock=clock, duration=4158.0).transcribe_remote(audio)

    assert result.text == "你好Hi"
    assert backend.cancel_calls == 0


def test_unknown_duration_uses_half_the_duration_cap(modal_credentials, audio):
    backend = _FakeBackend()
    clock = _FakeClock(step=7201)
    config = _modal_config(max_audio_duration_sec=14400.0)

    with pytest.raises(RuntimeError, match="timed out") as err:
        _engine(backend, config, clock=clock, duration=None).transcribe_remote(audio)

    assert "7200" in str(err.value)


def test_probe_duration_does_not_fetch_the_url_in_a_playlist(playlist_probe_samples):
    """A DASH manifest named .mp3 has no known length and its URL is not requested; real audio is measured by content."""
    paths, requests = playlist_probe_samples

    assert modal_remote._probe_duration_sec(paths["a.mp3"]) is None
    assert requests == []
    assert modal_remote._probe_duration_sec(paths["b.mp3"]) == pytest.approx(3.0, abs=0.1)
    assert modal_remote._probe_duration_sec(paths["target.m4a"]) == pytest.approx(5.0, abs=0.1)


def test_failed_cancel_on_timeout_logs_call_id(modal_credentials, audio):
    backend = _FakeBackend()
    backend.cancel_error = ConnectionError("cancel lost")
    engine = _spied(_engine(backend, clock=_FakeClock(step=601), duration=600.0))

    with pytest.raises(RuntimeError, match="timed out"):
        engine.transcribe_remote(audio)

    assert "fc-123" in engine._logger.text("ERROR")


def test_submitted_job_logs_call_id(modal_credentials, audio):
    """A killed process cannot cancel its job; the logged call id lets the owner cancel it by hand."""
    backend = _FakeBackend()
    backend.poll_script = [_two_segments()]
    engine = _spied(_engine(backend))

    engine.transcribe_remote(audio)

    assert "fc-123" in engine._logger.text("INFO")


# --- 4.9 Sweeping leftover uploads ---

_NOW = 1_800_000_000.0
_HOUR = 3600.0


def _two_leftovers():
    return [("old-job", _NOW - 25 * _HOUR), ("new-job", _NOW - 1 * _HOUR)]


def test_cleanup_removes_only_uploads_older_than_threshold(modal_credentials):
    backend = _FakeBackend()
    engine = _engine(backend)
    backend.listing = _two_leftovers()

    engine.cleanup_stale_uploads(24.0, now=_NOW)

    assert backend.removed == ["old-job"]


def test_cleanup_with_zero_threshold_removes_everything(modal_credentials):
    backend = _FakeBackend()
    engine = _engine(backend)
    backend.listing = _two_leftovers()

    engine.cleanup_stale_uploads(0.0, now=_NOW)

    assert sorted(backend.removed) == ["new-job", "old-job"]


def test_loading_sweeps_day_old_uploads(modal_credentials):
    backend = _FakeBackend()
    backend.listing = _two_leftovers()

    _engine(backend, wall_clock=lambda: _NOW)

    assert backend.removed == ["old-job"]


def test_sweep_failure_does_not_block_loading(modal_credentials):
    backend = _FakeBackend()
    backend.list_error = ConnectionError("volume unreachable")

    _engine(backend)


# --- 4.10 Real ModalBackend (fake modal module) ---


class _FakeModalSDK:
    """A minimal subset mimicking modal 1.7.1; every call is recorded in events, in order."""

    def __init__(self):
        import types

        self.events = []
        self.get_error = None
        self.get_value = {"segments": []}
        self.hydrate_error = None
        self.dict_store = {}
        self.listing = []
        self.runners = 0

        exc = types.ModuleType("modal.exception")

        class NotFoundError(Exception):
            pass

        class AuthError(Exception):
            pass

        class FunctionTimeoutError(Exception):  # like the real one: not a subclass of the built-in TimeoutError
            pass

        class OutputExpiredError(Exception):
            pass

        exc.NotFoundError = NotFoundError
        exc.AuthError = AuthError
        exc.FunctionTimeoutError = FunctionTimeoutError
        exc.OutputExpiredError = OutputExpiredError
        self.exception = exc

        sdk = self

        class _Call:
            object_id = "fc-real"

            def get(self, timeout=None):
                sdk.events.append(("get", timeout))
                if sdk.get_error is not None:
                    raise sdk.get_error
                return sdk.get_value

            def cancel(self, terminate_containers=False):
                sdk.events.append(("cancel", terminate_containers))

        class _Function:
            def hydrate(self):
                sdk.events.append(("hydrate",))
                if sdk.hydrate_error is not None:
                    raise sdk.hydrate_error
                return self

            def spawn(self, **kwargs):
                sdk.events.append(("spawn", kwargs))
                return _Call()

            def get_current_stats(self):
                return types.SimpleNamespace(num_total_runners=sdk.runners)

        class Function:
            @staticmethod
            def from_name(app_name, name, **kwargs):
                sdk.events.append(("function.from_name", app_name, name))
                return _Function()

        class _Batch:
            def __enter__(self):
                sdk.events.append(("batch.enter",))
                return self

            def __exit__(self, *exc_info):
                sdk.events.append(("batch.exit",))
                return False

            def put_file(self, local_path, remote_path):
                sdk.events.append(("put_file", local_path, remote_path))

        class _Entry:
            def __init__(self, path, mtime):
                self.path, self.mtime = path, mtime

        class _Volume:
            def batch_upload(self, force=False):
                return _Batch()

            def remove_file(self, path, recursive=False):
                sdk.events.append(("remove_file", path, recursive))

            def listdir(self, path, recursive=False):
                return [_Entry(p, m) for p, m in sdk.listing]

        class Volume:
            @staticmethod
            def from_name(name, create_if_missing=False, **kwargs):
                sdk.events.append(("volume.from_name", name, create_if_missing))
                return _Volume()

        class _Dict:
            def get(self, key, default=None):
                return sdk.dict_store.get(key, default)

            def pop(self, key, default=None):
                sdk.events.append(("dict.pop", key))
                return sdk.dict_store.pop(key, default)

        class Dict:
            @staticmethod
            def from_name(name, create_if_missing=False, **kwargs):
                sdk.events.append(("dict.from_name", name, create_if_missing))
                return _Dict()

        self.Function, self.Volume, self.Dict = Function, Volume, Dict


@pytest.fixture
def fake_modal(monkeypatch):
    import types

    sdk = _FakeModalSDK()
    module = types.ModuleType("modal")
    module.Function, module.Volume, module.Dict = sdk.Function, sdk.Volume, sdk.Dict
    module.exception = sdk.exception
    monkeypatch.setitem(sys.modules, "modal", module)
    monkeypatch.setitem(sys.modules, "modal.exception", sdk.exception)
    return sdk


def _real_backend():
    from src.modal_remote import ModalBackend

    return ModalBackend()


def test_backend_spawns_only_after_upload_batch_closes(fake_modal):
    backend = _real_backend()

    backend.upload("/tmp/a.m4a", "job/audio.m4a")
    backend.spawn(job_id="job", audio_path="job/audio.m4a", settings={})

    names = [e[0] for e in fake_modal.events]
    assert names.index("batch.exit") < names.index("spawn")
    assert ("put_file", "/tmp/a.m4a", "job/audio.m4a") in fake_modal.events


def test_backend_builtin_timeout_means_still_running(fake_modal):
    handle = _real_backend().spawn(job_id="j", audio_path="j/a.m4a", settings={})
    fake_modal.get_error = TimeoutError()

    assert handle.poll() == (False, None)
    assert ("get", 0) in fake_modal.events


def test_backend_returns_result_when_ready(fake_modal):
    handle = _real_backend().spawn(job_id="j", audio_path="j/a.m4a", settings={})
    fake_modal.get_value = {"segments": [], "language": "zh"}

    assert handle.poll() == (True, {"segments": [], "language": "zh"})


def test_backend_function_timeout_is_remote_failure(fake_modal):
    from src.modal_remote import RemoteJobFailed

    handle = _real_backend().spawn(job_id="j", audio_path="j/a.m4a", settings={})
    fake_modal.get_error = fake_modal.exception.FunctionTimeoutError("7200s")

    with pytest.raises(RemoteJobFailed, match="Remote timeout"):
        handle.poll()


def test_backend_expired_output_is_remote_failure(fake_modal):
    from src.modal_remote import RemoteJobFailed

    handle = _real_backend().spawn(job_id="j", audio_path="j/a.m4a", settings={})
    fake_modal.get_error = fake_modal.exception.OutputExpiredError("gone")

    with pytest.raises(RemoteJobFailed):
        handle.poll()


def test_backend_reraised_pipeline_error_is_remote_failure(fake_modal):
    from src.modal_remote import RemoteJobFailed

    handle = _real_backend().spawn(job_id="j", audio_path="j/a.m4a", settings={})
    fake_modal.get_error = RuntimeError("TimeoutError: sidecar 逾時")

    with pytest.raises(RemoteJobFailed, match="sidecar 逾時"):
        handle.poll()


def test_backend_connection_errors_pass_through_for_retry(fake_modal):
    handle = _real_backend().spawn(job_id="j", audio_path="j/a.m4a", settings={})
    error = ConnectionError("reset")
    fake_modal.get_error = error

    with pytest.raises(ConnectionError) as raised:
        handle.poll()

    assert raised.value is error


def test_backend_cancel_terminates_containers_and_exposes_call_id(fake_modal):
    handle = _real_backend().spawn(job_id="j", audio_path="j/a.m4a", settings={})

    handle.cancel()

    assert ("cancel", True) in fake_modal.events
    assert handle.call_id == "fc-real"


@pytest.mark.parametrize(
    "error_name, expected",
    [
        ("NotFoundError", RemoteNotDeployedError),
        ("AuthError", RemoteAuthError),
        (None, RemoteConnectionError),
    ],
)
def test_backend_verify_hydrates_and_classifies_failures(fake_modal, error_name, expected):
    backend = _real_backend()
    fake_modal.hydrate_error = (
        getattr(fake_modal.exception, error_name)("x") if error_name else OSError("dns")
    )

    with pytest.raises(expected):
        backend.verify_deployed()

    assert ("hydrate",) in fake_modal.events


def test_backend_verify_succeeds_when_hydrate_works(fake_modal):
    _real_backend().verify_deployed()

    assert ("hydrate",) in fake_modal.events


def test_backend_progress_uses_named_dict_and_reads_the_whole_entry(fake_modal):
    from src.remote_contract import PROGRESS_DICT_NAME

    backend = _real_backend()
    fake_modal.dict_store["job"] = {"run": "r1", "stage": "人聲分離"}

    assert backend.read_progress("job") == {"run": "r1", "stage": "人聲分離"}
    assert backend.read_progress("other") is None
    assert ("dict.from_name", PROGRESS_DICT_NAME, True) in fake_modal.events

    backend.clear_progress("job")
    assert "job" not in fake_modal.dict_store


def test_backend_gpu_snapshot_uses_separate_key_and_is_cleared_with_progress(fake_modal):
    backend = _real_backend()
    fake_modal.dict_store["abc:gpu"] = {"csv": "NVIDIA L40S, 2048, 46068, 37, 41", "at": 1.0}

    assert backend.read_gpu_snapshot("abc") == fake_modal.dict_store["abc:gpu"]
    backend.clear_progress("abc")

    pops = [e[1] for e in fake_modal.events if e[0] == "dict.pop"]
    assert pops == ["abc", "abc:gpu"]


def test_backend_container_count_comes_from_current_stats(fake_modal):
    fake_modal.runners = 2

    assert _real_backend().container_count() == 2


def test_backend_removes_upload_recursively_and_lists_entries(fake_modal):
    backend = _real_backend()
    fake_modal.listing = [("abc", 123.0)]

    backend.remove_upload("abc")

    assert ("remove_file", "abc", True) in fake_modal.events
    assert backend.list_uploads() == [("abc", 123.0)]


# --- Review round 1: length check, Ctrl-C, order, result format ---


def test_stop_while_probing_duration_does_not_submit(modal_credentials, audio):
    import threading

    from src.transcriber import TranscriptionCancelled

    cancel = threading.Event()
    backend = _FakeBackend()

    def probe_and_stop(path):
        cancel.set()  # ffprobe can run up to 30 seconds, during which the user presses /stop
        return 600.0

    engine = _engine(backend, probe_duration=probe_and_stop)

    with pytest.raises(TranscriptionCancelled):
        engine.transcribe_remote(audio, cancel_event=cancel)

    assert backend.spawn_calls == []
    assert len(backend.removed) == 1


def test_ctrl_c_during_upload_cleans_up_without_cancel_call(modal_credentials, audio):
    backend = _FakeBackend()

    def interrupted_upload(local_path, remote_rel_path):
        backend.uploads.append((local_path, remote_rel_path))
        raise KeyboardInterrupt()

    backend.upload = interrupted_upload

    with pytest.raises(KeyboardInterrupt):
        _engine(backend).transcribe_remote(audio)

    job_dir = backend.uploads[0][1].split("/")[0]
    assert backend.spawn_calls == []
    assert backend.cancel_calls == 0
    assert backend.removed == [job_dir]


def test_upload_finishes_before_the_job_is_submitted(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [_two_segments()]
    events = []
    original_upload, original_spawn = backend.upload, backend.spawn
    backend.upload = lambda *a: (original_upload(*a), events.append("upload done"))[0]
    backend.spawn = lambda **kw: (events.append("spawn"), original_spawn(**kw))[1]

    _engine(backend).transcribe_remote(audio)

    assert events == ["upload done", "spawn"]


@pytest.mark.parametrize(
    "payload",
    [
        {"language": "zh", "segments": {}},
        {"language": "zh", "segments": ""},
        {"language": "zh", "segments": [{"text": 123, "start": 0.0, "end": 1.0, "speaker": "Speaker 1"}]},
        {"language": "zh", "segments": [{"text": "你好", "start": "0", "end": 1.0, "speaker": "Speaker 1"}]},
    ],
)
def test_malformed_segments_are_a_format_error_not_silence(modal_credentials, audio, payload):
    backend = _FakeBackend()
    backend.poll_script = [payload]

    with pytest.raises(RuntimeError, match="format"):
        _engine(backend).transcribe_remote(audio)


# --- Review round 1: limits when a Modal SDK call hangs (user's decision: 30 seconds per call, 10 seconds to read progress) ---


def _watchdog(fn, seconds=10):
    """Run fn on a background thread; if it has not finished after seconds, treat it as stuck. Returns (result, exception)."""
    import threading

    box = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 — the test must see every way it can end
            box["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        pytest.fail(f"呼叫卡住超過 {seconds} 秒")
    return box.get("value"), box.get("error")


@pytest.fixture
def stuck():
    """A gate that never opens by itself; it opens when the test ends so stuck fake calls can finish."""
    import threading

    gate = threading.Event()
    yield gate
    gate.set()


def _bounded_engine(backend, **kwargs):
    return _engine(backend, sdk_timeout_sec=0.05, progress_timeout_sec=0.05, **kwargs)


def test_stuck_progress_read_does_not_block_the_deadline(modal_credentials, audio, stuck):
    backend = _FakeBackend()
    backend.read_progress = lambda job_id: stuck.wait()
    engine = _bounded_engine(backend, clock=_FakeClock(step=601), duration=600.0)

    _, error = _watchdog(lambda: engine.transcribe_remote(audio))

    assert isinstance(error, RuntimeError) and "timed out" in str(error)
    assert backend.cancel_calls == 1


def test_stuck_poll_counts_as_a_failure_and_eventually_cancels(modal_credentials, audio, stuck):
    backend = _FakeBackend()
    engine = _bounded_engine(backend)
    original_spawn = backend.spawn

    def spawn_with_stuck_poll(**kwargs):
        handle = original_spawn(**kwargs)
        handle.poll = lambda: stuck.wait()
        return handle

    backend.spawn = spawn_with_stuck_poll

    _, error = _watchdog(lambda: engine.transcribe_remote(audio))

    assert isinstance(error, RuntimeError) and "remote" in str(error)
    assert backend.cancel_calls == 1


def test_stuck_cancel_call_still_reports_cancelled(modal_credentials, audio, stuck):
    import threading

    from src.transcriber import TranscriptionCancelled

    cancel = threading.Event()
    backend = _FakeBackend()
    backend.poll_script = [lambda: (cancel.set(), PENDING)[1]]
    engine = _bounded_engine(backend)
    original_spawn = backend.spawn

    def spawn_with_stuck_cancel(**kwargs):
        handle = original_spawn(**kwargs)
        handle.cancel = lambda: stuck.wait()
        return handle

    backend.spawn = spawn_with_stuck_cancel

    _, error = _watchdog(lambda: engine.transcribe_remote(audio, cancel_event=cancel))

    assert isinstance(error, TranscriptionCancelled)


def test_stuck_cleanup_still_returns_the_transcript(modal_credentials, audio, stuck):
    backend = _FakeBackend()
    backend.poll_script = [_two_segments()]
    backend.remove_upload = lambda path: stuck.wait()
    engine = _bounded_engine(backend)

    result, error = _watchdog(lambda: engine.transcribe_remote(audio))

    assert error is None and result.text == "你好Hi"


def test_ctrl_c_while_submitting_cancels_the_job_once_it_is_accepted(modal_credentials, audio):
    import _thread
    import time

    backend = _FakeBackend()
    original_spawn = backend.spawn

    def spawn_interrupted_mid_flight(**kwargs):
        handle = original_spawn(**kwargs)  # the cloud has accepted the job
        _thread.interrupt_main()  # the user presses Ctrl-C during submission
        time.sleep(0.3)  # before the handle is returned
        return handle

    backend.spawn = spawn_interrupted_mid_flight

    with pytest.raises(KeyboardInterrupt):
        _engine(backend).transcribe_remote(audio)

    assert len(backend.spawn_calls) == 1
    assert backend.cancel_calls == 1


def test_stuck_deployment_check_is_reported_as_a_connection_problem(modal_credentials, stuck):
    backend = _FakeBackend()
    backend.verify_deployed = lambda: stuck.wait()

    _, error = _watchdog(lambda: _bounded_engine(backend))

    assert isinstance(error, RuntimeError) and "connect" in str(error)


# --- Review round 2: a handle arriving late after the submit timeout ---


def test_submit_timeout_cancels_the_job_when_its_handle_arrives_late(modal_credentials, audio, stuck):
    import time

    backend = _FakeBackend()
    original_spawn = backend.spawn

    def slow_spawn(**kwargs):
        handle = original_spawn(**kwargs)  # the cloud has accepted it
        stuck.wait()  # the handle is stuck on the way back
        return handle

    backend.spawn = slow_spawn
    engine = _bounded_engine(backend)

    _, error = _watchdog(lambda: engine.transcribe_remote(audio))

    assert isinstance(error, RuntimeError) and "connect" in str(error)
    assert backend.cancel_calls == 0  # the host has given up and the handle is not back yet
    stuck.set()  # the handle arrives late
    deadline = time.monotonic() + 5
    while backend.cancel_calls == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert backend.cancel_calls == 1


# --- Review round 3: Ctrl-C pressed twice during submission ---


def test_second_ctrl_c_while_waiting_for_submission_still_cancels_late_handle(modal_credentials, audio, stuck):
    import os
    import signal
    import threading
    import time

    backend = _FakeBackend()
    original_spawn = backend.spawn

    def slow_spawn(**kwargs):
        handle = original_spawn(**kwargs)  # the cloud has accepted it; the handle is stuck on the way back
        stuck.wait()
        return handle

    backend.spawn = slow_spawn

    def press_ctrl_c_twice():
        time.sleep(0.3)
        os.kill(os.getpid(), signal.SIGINT)  # first: the main thread is waiting for the submission
        time.sleep(0.3)
        os.kill(os.getpid(), signal.SIGINT)  # second: the main thread is in the recovery wait
        time.sleep(0.3)
        stuck.set()  # the handle arrives late

    threading.Thread(target=press_ctrl_c_twice, daemon=True).start()

    with pytest.raises(KeyboardInterrupt):
        _engine(backend).transcribe_remote(audio)

    deadline = time.monotonic() + 5
    while backend.cancel_calls == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert backend.cancel_calls == 1


# --- Batch 8: GPU status in /status ---


def test_gpu_status_counts_upload_and_cleanup_as_in_progress(modal_credentials, audio):
    backend = _FakeBackend()
    backend.poll_script = [_two_segments()]
    engine = _engine(backend)
    seen = []
    upload, remove = backend.upload, backend.remove_upload

    def upload_and_query(*args):
        seen.append(engine.remote_gpu_status(engine.active_job_id))
        upload(*args)

    def remove_and_query(path):
        seen.append(engine.remote_gpu_status(engine.active_job_id))
        remove(path)

    backend.upload, backend.remove_upload = upload_and_query, remove_and_query
    engine.transcribe_remote(audio)

    assert [st.kind for st in seen] == ["starting", "starting"]
    assert backend.container_queries == 0


def test_gpu_status_after_job_reports_containers_without_reading_snapshot(
    modal_credentials, audio
):
    backend = _FakeBackend()
    backend.poll_script = [_two_segments()]
    backend.containers = 1
    engine = _engine(backend)
    engine.transcribe_remote(audio)
    backend.snapshot_reads.clear()

    status = engine.remote_gpu_status(engine.active_job_id)

    assert (status.kind, status.containers) == ("idle", 1)
    assert backend.snapshot_reads == []


def test_gpu_status_without_any_job_reports_no_containers(modal_credentials):
    status = _engine(_FakeBackend()).remote_gpu_status(None)

    assert (status.kind, status.containers) == ("idle", 0)


def test_gpu_status_snapshot_age_uses_wall_clock_not_monotonic(modal_credentials, audio):
    backend = _FakeBackend()
    clock = _FakeClock()
    clock.now = 100.0
    engine = _engine(backend, clock=clock, wall_clock=lambda: 1_700_000_012)
    seen = []

    def spawn_then_query(**kwargs):
        backend.gpu_snapshots[kwargs["job_id"]] = {
            "csv": "NVIDIA L40S, 2048, 46068, 37, 41",
            "at": 1_700_000_000,
        }
        seen.append(engine.remote_gpu_status(engine.active_job_id))
        return _FakeHandle(backend)

    backend.spawn = spawn_then_query
    backend.poll_script = [_two_segments()]
    engine.transcribe_remote(audio)

    assert seen[0].kind == "snapshot"
    assert seen[0].csv_row == "NVIDIA L40S, 2048, 46068, 37, 41"
    assert seen[0].age_sec == 12


def test_gpu_status_snapshot_from_the_future_counts_as_zero_seconds(modal_credentials, audio):
    backend = _FakeBackend()
    engine = _engine(backend, wall_clock=lambda: 1_700_000_000)
    seen = []

    def spawn_then_query(**kwargs):
        backend.gpu_snapshots[kwargs["job_id"]] = {"csv": "x, 1, 2, 3, 4", "at": 1_700_000_002}
        seen.append(engine.remote_gpu_status(engine.active_job_id))
        return _FakeHandle(backend)

    backend.spawn = spawn_then_query
    backend.poll_script = [_two_segments()]
    engine.transcribe_remote(audio)

    assert seen[0].age_sec == 0


def test_stuck_gpu_status_query_times_out(modal_credentials, stuck):
    backend = _FakeBackend()
    backend.container_count = lambda: stuck.wait()
    engine = _bounded_engine(backend)

    _, error = _watchdog(lambda: engine.remote_gpu_status(None))

    assert isinstance(error, RemoteCallTimeout)


def test_gpu_status_query_failure_is_raised(modal_credentials):
    backend = _FakeBackend()
    backend.container_error = ConnectionError("modal down")

    with pytest.raises(ConnectionError):
        _engine(backend).remote_gpu_status(None)


def test_upload_size_switches_to_mb_when_kb_would_reach_1024():
    from src.modal_remote import _format_size

    assert _format_size(38_000) == "38 KB"
    assert _format_size(500) == "1 KB"
    assert _format_size(1_048_575) == "1.00 MB"


def test_upload_size_uses_two_decimals_and_keeps_trailing_zero():
    from src.modal_remote import _format_size

    assert _format_size(1_572_864) == "1.50 MB"
    assert _format_size(12_939_428) == "12.34 MB"


def test_gpu_status_snapshot_carries_container_ram(modal_credentials, audio):
    backend = _FakeBackend()
    engine = _engine(backend, wall_clock=lambda: 1_700_000_000)
    seen = []

    def spawn_then_query(**kwargs):
        backend.gpu_snapshots[kwargs["job_id"]] = {"csv": "x, 1, 2, 3, 4", "at": 1_700_000_000, "ram_used_mb": 6144}
        seen.append(engine.remote_gpu_status(engine.active_job_id))
        backend.gpu_snapshots[kwargs["job_id"]] = {"csv": "x, 1, 2, 3, 4", "at": 1_700_000_000}
        seen.append(engine.remote_gpu_status(engine.active_job_id))
        return _FakeHandle(backend)

    backend.spawn = spawn_then_query
    backend.poll_script = [_two_segments()]
    engine.transcribe_remote(audio)

    assert [st.ram_used_mb for st in seen] == [6144, None]
