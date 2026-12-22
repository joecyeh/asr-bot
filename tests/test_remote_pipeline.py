import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import remote_pipeline
from src.asr_base import ASRSegment
from src.config import AppConfig
from src.remote_pipeline import PipelineState, run_job
from src.transcriber import TranscriptResult


class _FakeVolume:
    def __init__(self, events, name, commit_error=None):
        self._events, self._name = events, name
        self.commit_error = commit_error

    def reload(self):
        self._events.append(f"{self._name}.reload")

    def commit(self):
        self._events.append(f"{self._name}.commit")
        if self.commit_error is not None:
            raise self.commit_error


class _FakeModel:
    def __init__(self, config):
        self._config = config


class _Harness:
    """One container's state: shared settings, a counting model loader, fake Volumes and fake progress entries."""

    def __init__(self):
        self.events = []
        self.loads = 0
        self.progress = []
        self.state = PipelineState(AppConfig(), self._load_model)
        self.uploads = _FakeVolume(self.events, "uploads")
        self.cache = _FakeVolume(self.events, "cache")

    def _load_model(self, config):
        self.loads += 1
        return _FakeModel(config)

    def run(self, settings=None, gpu_name=None, job_id="job1", gpu_sampler_factory=None):
        return run_job(
            job_id,
            f"{job_id}/audio.m4a",
            settings or {},
            state=self.state,
            uploads_volume=self.uploads,
            cache_volume=self.cache,
            progress_sink=lambda jid, item: self.progress.append((jid, item)),
            gpu_name=gpu_name,
            gpu_sampler_factory=gpu_sampler_factory,
        )


def _two_segment_result():
    return TranscriptResult(
        text="你好Hi",
        language="zh",
        time_stamps=[
            ASRSegment(text="你好", start_time=1, end_time=2, speaker="Speaker 1"),
            ASRSegment(text="Hi", start_time=2.5, end_time=3.0, speaker="Speaker 2"),
        ],
    )


def _fake_transcribe(result, record=None):
    def fake(model, path, config, cancel_event=None, on_progress=None):
        if record is not None:
            record(model, path, config, on_progress)
        if isinstance(result, BaseException):
            raise result
        return result

    return fake


# --- 6.1 Returned JSON contract ---


def test_job_returns_json_only_payload_with_gpu_name(monkeypatch):
    monkeypatch.setattr(remote_pipeline, "transcribe_file", _fake_transcribe(_two_segment_result()))
    harness = _Harness()

    payload = harness.run(gpu_name="NVIDIA L40S")

    json.dumps(payload)
    assert isinstance(payload["language"], str)
    assert payload["gpu"] == "NVIDIA L40S"
    assert len(payload["segments"]) == 2
    for item in payload["segments"]:
        assert set(item) == {"text", "start", "end", "speaker"}
        assert isinstance(item["start"], float) and isinstance(item["end"], float)


def test_job_without_gpu_name_reports_none(monkeypatch):
    monkeypatch.setattr(remote_pipeline, "transcribe_file", _fake_transcribe(_two_segment_result()))

    assert _Harness().run()["gpu"] is None


class _SpyLogger:
    def __init__(self):
        self.records = []

    def info(self, msg, *a, **k):
        self.records.append(("INFO", str(msg)))

    def warning(self, msg, *a, **k):
        self.records.append(("WARNING", str(msg)))

    def warnings(self):
        return [m for level, m in self.records if level == "WARNING"]


# --- 6.2 Settings applied to the values the model actually reads ---


def test_job_settings_reach_the_values_the_model_reads(monkeypatch):
    seen = []

    def record(model, path, config, on_progress):
        seen.append(model._config.vad_threshold)

    monkeypatch.setattr(
        remote_pipeline, "transcribe_file", _fake_transcribe(_two_segment_result(), record)
    )

    _Harness().run(settings={"vad_threshold": 0.3})

    assert seen == [0.3]


def test_settings_outside_the_pipeline_list_are_ignored_with_warning(monkeypatch):
    monkeypatch.setattr(remote_pipeline, "transcribe_file", _fake_transcribe(_two_segment_result()))
    harness = _Harness()
    spy = _SpyLogger()
    monkeypatch.setattr(remote_pipeline, "_logger", lambda: spy)
    token_before = harness.state.config.telegram_bot_token

    harness.run(settings={"telegram_bot_token": "123:leak", "vad_threshold": 0.3})

    assert harness.state.config.telegram_bot_token == token_before
    assert harness.state.config.vad_threshold == 0.3
    assert any("telegram_bot_token" in w for w in spy.warnings())


# --- 6.3 Pipeline exceptions become a built-in RuntimeError ---


def test_pipeline_timeout_becomes_plain_runtime_error(monkeypatch):
    monkeypatch.setattr(
        remote_pipeline, "transcribe_file", _fake_transcribe(TimeoutError("sidecar 逾時"))
    )

    with pytest.raises(RuntimeError) as raised:
        _Harness().run()

    assert type(raised.value) is RuntimeError
    assert "TimeoutError" in str(raised.value) and "sidecar 逾時" in str(raised.value)


def test_unreadable_audio_error_keeps_its_type_name_and_reason(monkeypatch):
    """The client tells unreadable audio from other failures by this prefix."""
    from src.audio_utils import DamagedAudioError

    error = DamagedAudioError("ffmpeg could not read the audio: moov atom not found")
    monkeypatch.setattr(remote_pipeline, "transcribe_file", _fake_transcribe(error))

    with pytest.raises(RuntimeError) as raised:
        _Harness().run()

    assert type(raised.value) is RuntimeError
    assert str(raised.value) == "DamagedAudioError: ffmpeg could not read the audio: moov atom not found"


@pytest.mark.parametrize(
    "result, expected",
    [
        (TranscriptResult(audio_damaged=True), True),
        (TranscriptResult(), False),
        (TranscriptResult(audio_damaged=[(12.3, 14.7), (30.5, 33.0)]), [[12.3, 14.7], [30.5, 33.0]]),
    ],
)
def test_job_returns_the_damage_flag_or_spans_under_one_key(monkeypatch, result, expected):
    monkeypatch.setattr(remote_pipeline, "transcribe_file", _fake_transcribe(result))

    payload = _Harness().run()

    assert payload["audio_damaged"] == expected
    assert set(payload) == {"language", "segments", "gpu", "audio_damaged"}
    json.dumps(payload)


# --- 6.4 Reload before reading, commit at the end, a failed commit never masks the result ---


def test_uploads_reload_before_transcription_and_cache_commit_after(monkeypatch):
    harness = _Harness()

    def record(model, path, config, on_progress):
        harness.events.append("transcribe")
        assert path == "/uploads/job1/audio.m4a"  # the uploads Volume's mount point + the relative path

    monkeypatch.setattr(
        remote_pipeline, "transcribe_file", _fake_transcribe(_two_segment_result(), record)
    )

    harness.run()

    assert harness.events == ["uploads.reload", "transcribe", "cache.commit"]


def test_cache_commit_failure_keeps_the_transcript(monkeypatch):
    monkeypatch.setattr(remote_pipeline, "transcribe_file", _fake_transcribe(_two_segment_result()))
    harness = _Harness()
    harness.cache.commit_error = ConnectionError("volume busy")
    spy = _SpyLogger()
    monkeypatch.setattr(remote_pipeline, "_logger", lambda: spy)

    payload = harness.run()

    assert len(payload["segments"]) == 2
    assert any("volume busy" in w for w in spy.warnings())


def test_cache_commit_failure_does_not_hide_the_pipeline_error(monkeypatch):
    monkeypatch.setattr(remote_pipeline, "transcribe_file", _fake_transcribe(ValueError("壞檔")))
    harness = _Harness()
    harness.cache.commit_error = ConnectionError("volume busy")

    with pytest.raises(RuntimeError) as raised:
        harness.run()

    assert "ValueError" in str(raised.value) and "壞檔" in str(raised.value)


# --- 6.5 Stages written to the progress entry ---


def test_pipeline_stages_are_written_to_the_progress_entry(monkeypatch):
    def record(model, path, config, on_progress):
        on_progress("人聲分離")
        on_progress("語音辨識 第 1／8 段")

    monkeypatch.setattr(
        remote_pipeline, "transcribe_file", _fake_transcribe(_two_segment_result(), record)
    )
    harness = _Harness()

    harness.run(job_id="job7")

    assert all(isinstance(item, dict) for _, item in harness.progress)
    run = harness.progress[0][1]["run"]
    assert isinstance(run, str) and run
    assert harness.progress == [
        ("job7", {"run": run, "stage": "人聲分離"}),
        ("job7", {"run": run, "stage": "語音辨識 第 1／8 段"}),
    ]


def test_each_run_of_a_job_gets_its_own_run_id(monkeypatch):
    def record(model, path, config, on_progress):
        on_progress("轉檔")

    monkeypatch.setattr(
        remote_pipeline, "transcribe_file", _fake_transcribe(_two_segment_result(), record)
    )
    harness = _Harness()

    harness.run(job_id="job7")
    harness.run(job_id="job7")  # the container crashed and the job ran again

    first, second = (item["run"] for _, item in harness.progress)
    assert first != second


# --- 6.6 No-speech normalization ---


def test_no_speech_becomes_empty_segments_and_an_empty_transcript(monkeypatch):
    from src.remote_contract import segments_from_json
    from src.transcriber import result_from_segments

    monkeypatch.setattr(remote_pipeline, "transcribe_file", _fake_transcribe(TranscriptResult()))

    payload = _Harness().run()

    assert payload["segments"] == []
    restored = result_from_segments(segments_from_json(payload["segments"]), AppConfig())
    assert restored.text == "" and restored.formatted_text == ""


# --- 6.7 Model reused across jobs ---


def test_two_jobs_in_one_container_load_the_model_once(monkeypatch):
    monkeypatch.setattr(remote_pipeline, "transcribe_file", _fake_transcribe(_two_segment_result()))
    harness = _Harness()

    harness.run(job_id="a")
    harness.run(job_id="b")

    assert harness.loads == 1


def test_container_loads_with_moss_constant():
    from src.config import CONTAINER_ENGINE

    engines = []
    state = PipelineState(
        AppConfig(asr_engine=CONTAINER_ENGINE),
        lambda config: engines.append(config.asr_engine) or object(),
    )

    state.get_model()

    assert engines == ["moss"]


# --- Batch 8: GPU snapshots in the container ---


def _sampler(sink, query=lambda: "NVIDIA L40S, 2048, 46068, 37, 41", read_ram=lambda: None, **kwargs):
    from src.remote_pipeline import GpuSnapshotSampler

    return GpuSnapshotSampler(
        "abc", sink, query=query, wall_clock=lambda: 1_700_000_000, read_ram=read_ram, **kwargs
    )


def test_gpu_sample_writes_its_own_key_with_raw_csv_and_wall_time():
    writes = []

    _sampler(lambda key, payload: writes.append((key, payload))).sample_once()

    assert writes == [("abc:gpu", {"csv": "NVIDIA L40S, 2048, 46068, 37, 41", "at": 1_700_000_000})]


def test_gpu_sample_is_logged(monkeypatch):
    spy = _SpyLogger()
    monkeypatch.setattr(remote_pipeline, "_logger", lambda: spy)

    _sampler(lambda key, payload: None, read_ram=lambda: 6144).sample_once()

    assert any(
        "NVIDIA L40S, 2048, 46068, 37, 41" in message and "6144" in message
        for _, message in spy.records
    )


def test_gpu_sample_write_failure_only_warns(monkeypatch):
    spy = _SpyLogger()
    monkeypatch.setattr(remote_pipeline, "_logger", lambda: spy)

    def broken_sink(key, payload):
        raise ConnectionError("dict down")

    _sampler(broken_sink).sample_once()

    assert any("dict down" in w for w in spy.warnings())


def test_gpu_sample_query_failure_writes_nothing():
    writes = []

    def broken_query():
        raise FileNotFoundError("nvidia-smi")

    _sampler(lambda key, payload: writes.append(key), query=broken_query).sample_once()

    assert writes == []


class _StepWait:
    """Stand-in for the sampling loop's wait: reports each wait until the test releases it."""

    def __init__(self):
        import queue

        self.entered = queue.Queue()
        self.release = queue.Queue()

    def __call__(self, timeout):
        self.entered.put(timeout)
        self.release.get(timeout=5)

    def step(self):
        self.release.put(None)
        self.entered.get(timeout=5)


def test_gpu_sampler_samples_each_interval_and_stops_without_waiting():
    writes = []
    wait = _StepWait()
    sampler = _sampler(lambda key, payload: writes.append(key), wait=wait)

    sampler.start()
    wait.entered.get(timeout=5)  # samples once at start, then enters the wait
    wait.step()
    wait.step()
    assert len(writes) == 3

    sampler.stop()  # the loop is still stuck in the wait: stop must return at once
    assert sampler._thread.is_alive()  # had stop waited for the thread, the thread would have timed out and ended by now
    wait.release.put(None)
    sampler._thread.join(5)
    assert not sampler._thread.is_alive()
    assert len(writes) == 3


def test_gpu_sampler_spans_the_whole_job_even_when_it_fails(monkeypatch):
    class _Sampler:
        def __init__(self):
            self.started = self.stopped = False

        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True

    for outcome in (_two_segment_result(), ValueError("壞檔")):
        sampler = _Sampler()
        seen = []
        monkeypatch.setattr(
            remote_pipeline,
            "transcribe_file",
            _fake_transcribe(outcome, lambda *a: seen.append(sampler.started)),
        )

        try:
            _Harness().run(gpu_sampler_factory=lambda job_id: sampler)
        except RuntimeError:
            pass

        assert seen == [True]
        assert sampler.stopped


def test_gpu_sample_includes_container_ram_used():
    writes = []

    _sampler(lambda key, payload: writes.append(payload), read_ram=lambda: 6144).sample_once()

    assert writes[0]["ram_used_mb"] == 6144


def test_gpu_sample_still_written_when_ram_read_fails():
    writes = []

    def broken_ram():
        raise OSError("no meminfo")

    _sampler(lambda key, payload: writes.append(payload), read_ram=broken_ram).sample_once()

    assert len(writes) == 1 and "ram_used_mb" not in writes[0]
