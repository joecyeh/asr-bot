import argparse
import glob
import logging
import os
import sys
import tempfile
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as main_mod
from src.audio_utils import NoAudioTrackError
from src.config import AppConfig
from src.transcriber import TranscriptResult


def test_cleanup_stale_cli_tmp_scoped_to_app_dir(tmp_path):
    """Cleanup touches only the App's own subdirectory: stale files deleted, new files kept, empty directory removed."""
    app_dir = tmp_path / main_mod._CLI_TMP_DIRNAME
    app_dir.mkdir()
    stale = app_dir / "transcript_dead"
    stale.write_text("x")
    os.utime(stale, (time.time() - 90000, time.time() - 90000))  # 25 hours ago

    main_mod._cleanup_stale_cli_tmp(str(tmp_path))

    assert not stale.exists()
    assert not app_dir.exists()  # once emptied, the subdirectory is removed too


def test_cleanup_keeps_fresh_and_never_touches_user_files(tmp_path):
    """Files with the same prefix in the user's output directory (outside the App subdirectory) are never deleted."""
    user_file = tmp_path / ".transcript_tmp_notes"  # the user's own file, stale
    user_file.write_text("我的筆記")
    os.utime(user_file, (time.time() - 90000, time.time() - 90000))

    app_dir = tmp_path / main_mod._CLI_TMP_DIRNAME
    app_dir.mkdir()
    fresh = app_dir / "transcript_live"
    fresh.write_text("x")

    main_mod._cleanup_stale_cli_tmp(str(tmp_path))

    assert user_file.exists()   # a similar name is still off limits: ownership is bounded by the App subdirectory
    assert fresh.exists()
    assert app_dir.exists()     # a live file remains, so the directory stays


def _setup_cli(monkeypatch, tmp_path, input_name, transcribe=None, extract=None):
    """Fake the remote side of run_cli; returns (calls, args) for one run on tmp_path/<input_name>."""
    src_file = tmp_path / input_name
    src_file.write_bytes(b"media")
    calls = {"order": [], "transcribed": [], "extract": []}

    def fake_extract(src, output_dir=None):
        calls["order"].append("extract")
        calls["extract"].append((src, output_dir))
        out = os.path.join(output_dir, os.path.basename(src))
        with open(out, "wb") as f:
            f.write(b"track")
        return out

    def fake_transcribe(model, path, config):
        calls["transcribed"].append(path)
        calls["track_exists"] = os.path.exists(path)
        return TranscriptResult(text="好")

    monkeypatch.setattr(main_mod, "load_config", lambda: AppConfig())
    monkeypatch.setattr(main_mod, "cleanup_stale_temp_files", lambda *a, **kw: None)
    monkeypatch.setattr(main_mod, "load_model", lambda config: calls["order"].append("load_model"))
    monkeypatch.setattr(main_mod, "transcribe_file", transcribe or fake_transcribe)
    monkeypatch.setattr(main_mod, "extract_audio_track", extract or fake_extract)
    monkeypatch.setattr(main_mod, "write_console_text", lambda text: None)
    return calls, argparse.Namespace(input=str(src_file), output=None)


def test_run_cli_extracts_video_before_loading_model_and_removes_the_track(monkeypatch, tmp_path):
    calls, args = _setup_cli(monkeypatch, tmp_path, "clip.mov")
    main_mod.run_cli(args)
    [(src, output_dir)] = calls["extract"]
    assert src == args.input
    assert os.path.basename(output_dir).startswith("asrcli_")
    assert calls["transcribed"] == [os.path.join(output_dir, "clip.mov")]
    assert calls["track_exists"]
    assert calls["order"] == ["extract", "load_model"]
    assert not os.path.exists(os.path.join(output_dir, "clip.mov"))
    assert not os.path.exists(output_dir)
    assert os.path.exists(args.input)


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_run_cli_removes_the_track_when_transcription_fails_or_is_interrupted(monkeypatch, tmp_path, error):
    def failing_transcribe(model, path, config):
        raise error()

    calls, args = _setup_cli(monkeypatch, tmp_path, "clip.mov", transcribe=failing_transcribe)
    with pytest.raises(error):
        main_mod.run_cli(args)
    [(_, output_dir)] = calls["extract"]
    assert not os.path.exists(os.path.join(output_dir, "clip.mov"))
    assert not os.path.exists(output_dir)


@pytest.fixture
def cli_log(caplog):
    """The cli logger does not propagate, so hand it caplog's handler directly."""
    logger = logging.getLogger("cli")
    logger.addHandler(caplog.handler)
    yield caplog
    logger.removeHandler(caplog.handler)


def _cli_dirs():
    return set(glob.glob(os.path.join(tempfile.gettempdir(), "asrcli_*")))


def test_run_cli_exits_1_without_contacting_the_remote_when_the_video_has_no_audio(monkeypatch, tmp_path, cli_log):
    def no_audio(src, output_dir=None):
        raise NoAudioTrackError("no audio stream")

    calls, args = _setup_cli(monkeypatch, tmp_path, "clip.mov", extract=no_audio)
    before = _cli_dirs()
    with pytest.raises(SystemExit) as exc:
        main_mod.run_cli(args)
    assert exc.value.code == 1
    assert any(r.levelno == logging.ERROR and "clip.mov" in r.getMessage() for r in cli_log.records)
    assert "load_model" not in calls["order"]
    assert _cli_dirs() == before


def test_run_cli_does_not_extract_audio_inputs(monkeypatch, tmp_path):
    def must_not_extract(src, output_dir=None):
        raise AssertionError("audio input must not be extracted")

    calls, args = _setup_cli(monkeypatch, tmp_path, "meeting.m4a", extract=must_not_extract)
    main_mod.run_cli(args)
    assert calls["transcribed"] == [args.input]
