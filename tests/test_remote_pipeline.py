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
    """一個容器的狀態：共用設定、計數的模型載入、假 Volume 與假進度項。"""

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

    def run(self, settings=None, gpu_name=None, job_id="job1"):
        return run_job(
            job_id,
            f"{job_id}/audio.m4a",
            settings or {},
            state=self.state,
            uploads_volume=self.uploads,
            cache_volume=self.cache,
            progress_sink=lambda jid, text: self.progress.append((jid, text)),
            gpu_name=gpu_name,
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


# --- 6.1 回傳 JSON 契約 ---


def test_job_returns_json_only_payload_with_gpu_name(monkeypatch):
    monkeypatch.setattr(remote_pipeline, "transcribe_file", _fake_transcribe(_two_segment_result()))
    harness = _Harness()

    payload = harness.run(gpu_name="NVIDIA L40S")

    json.dumps(payload)
    assert isinstance(payload["language"], str)
    assert payload["gpu"] == "NVIDIA L40S"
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


# --- 6.2 設定套用到模型實際讀到的值 ---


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


# --- 6.3 管線例外轉成內建 RuntimeError ---


def test_pipeline_timeout_becomes_plain_runtime_error(monkeypatch):
    monkeypatch.setattr(
        remote_pipeline, "transcribe_file", _fake_transcribe(TimeoutError("sidecar 逾時"))
    )

    with pytest.raises(RuntimeError) as raised:
        _Harness().run()

    assert type(raised.value) is RuntimeError
    assert "TimeoutError" in str(raised.value) and "sidecar 逾時" in str(raised.value)


# --- 6.4 讀檔前 reload、結束 commit、commit 失敗不蓋結果 ---


def test_uploads_reload_before_transcription_and_cache_commit_after(monkeypatch):
    harness = _Harness()

    def record(model, path, config, on_progress):
        harness.events.append("transcribe")
        assert path == "/uploads/job1/audio.m4a"  # 上傳 Volume 的掛載點 + 相對路徑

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


# --- 6.5 階段寫入進度項 ---


def test_pipeline_stages_are_written_to_the_progress_entry(monkeypatch):
    def record(model, path, config, on_progress):
        on_progress("人聲分離")
        on_progress("MOSS 視窗 1/2")

    monkeypatch.setattr(
        remote_pipeline, "transcribe_file", _fake_transcribe(_two_segment_result(), record)
    )
    harness = _Harness()

    harness.run(job_id="job7")

    assert harness.progress == [("job7", "人聲分離"), ("job7", "MOSS 視窗 1/2")]


# --- 6.6 無語音正規化 ---


def test_no_speech_becomes_empty_segments_and_an_empty_transcript(monkeypatch):
    from src.remote_contract import segments_from_json
    from src.transcriber import result_from_segments

    monkeypatch.setattr(remote_pipeline, "transcribe_file", _fake_transcribe(TranscriptResult()))

    payload = _Harness().run()

    assert payload["segments"] == []
    restored = result_from_segments(segments_from_json(payload["segments"]), AppConfig())
    assert restored.text == "" and restored.formatted_text == ""


# --- 6.7 模型跨工作重用 ---


def test_two_jobs_in_one_container_load_the_model_once(monkeypatch):
    monkeypatch.setattr(remote_pipeline, "transcribe_file", _fake_transcribe(_two_segment_result()))
    harness = _Harness()

    harness.run(job_id="a")
    harness.run(job_id="b")

    assert harness.loads == 1
