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
    """
    The cli logger does not propagate, so hand it caplog's handler directly.

    Propagation is switched off here too: when no earlier test has set the logger up, it
    still propagates and caplog would get every record twice.
    """
    logger = logging.getLogger("cli")
    saved = logger.propagate
    logger.addHandler(caplog.handler)
    logger.propagate = False
    yield caplog
    logger.removeHandler(caplog.handler)
    logger.propagate = saved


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


def _damage_warnings(cli_log):
    return [
        r.getMessage() for r in cli_log.records
        if r.levelno == logging.WARNING and "damaged" in r.getMessage()
    ]


def test_run_cli_writes_the_transcript_and_warns_once_about_located_damage(monkeypatch, tmp_path, cli_log):
    marked = "你好\n[00:31 - 00:37]（這段聲音損壞，無法辨識）"

    def damaged_transcribe(model, path, config):
        return TranscriptResult(text="你好", formatted_text=marked, audio_damaged=[(31.2, 36.5)])

    _, args = _setup_cli(monkeypatch, tmp_path, "a.m4a", transcribe=damaged_transcribe)
    args.output = str(tmp_path / "out.txt")

    main_mod.run_cli(args)

    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == marked + "\n"
    assert len(_damage_warnings(cli_log)) == 1


def test_run_cli_warns_once_when_extraction_and_transcription_both_report_damage(monkeypatch, tmp_path, cli_log):
    from src.audio_utils import _MediaPath

    def damaged_extract(src, output_dir=None):
        out = os.path.join(output_dir, os.path.basename(src))
        with open(out, "wb") as f:
            f.write(b"track")
        return _MediaPath(out, "File ended prematurely")

    def damaged_transcribe(model, path, config):
        return TranscriptResult(text="你好", audio_damaged=True)

    _, args = _setup_cli(
        monkeypatch, tmp_path, "clip.mkv", transcribe=damaged_transcribe, extract=damaged_extract,
    )
    printed = []
    monkeypatch.setattr(main_mod, "write_console_text", printed.append)

    main_mod.run_cli(args)

    assert printed == ["你好"]
    [warning] = _damage_warnings(cli_log)
    assert "File ended prematurely" in warning


def test_run_cli_does_not_extract_audio_inputs(monkeypatch, tmp_path):
    def must_not_extract(src, output_dir=None):
        raise AssertionError("audio input must not be extracted")

    calls, args = _setup_cli(monkeypatch, tmp_path, "meeting.m4a", extract=must_not_extract)
    main_mod.run_cli(args)
    assert calls["transcribed"] == [args.input]


@pytest.mark.parametrize("mode", ["bot", "cli"])
def test_sigterm_while_moss_loads_leaves_no_sidecar(tmp_path, mode):
    """`kill` (SIGTERM) on the bot or the CLI before MOSS is ready: Python's default action would end it with no cleanup at all."""
    import signal
    import subprocess

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pid_file = tmp_path / "sidecar.pid"
    audio = tmp_path / "talk.wav"
    audio.write_bytes(b"")
    argv = ["--bot"] if mode == "bot" else ["--input", str(audio)]
    # The real entry point with a sidecar that only sleeps: the port is one nothing
    # listens on, so MOSS never gets ready
    code = f"""
import os, sys, tempfile
tempfile.tempdir = {str(tmp_path)!r}
import main
from src.config import AppConfig
from src.moss_model import MossModel

MossModel._check_prerequisites = lambda self: None
MossModel._sidecar_command = lambda self: [sys.executable, "-c", "import time; time.sleep(600)"]
probe = MossModel._probe_health

def probing(self, timeout=3.0):
    if self._proc is not None:  # the sidecar is spawned and the start waits for its health
        with open({str(pid_file) + ".part"!r}, "w") as f:
            f.write(str(self._proc.pid))
        os.replace({str(pid_file) + ".part"!r}, {str(pid_file)!r})
    return probe(self, timeout)

MossModel._probe_health = probing
main.load_config = lambda: AppConfig(asr_engine="local", telegram_bot_token="123456:stand-in", moss_port=1)
sys.argv = ["main.py", *{argv!r}]
main.main()
"""
    program = subprocess.Popen([sys.executable, "-c", code], cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        # The limits only catch a hang
        deadline = time.monotonic() + 120
        while not pid_file.exists() and program.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert pid_file.exists(), program.communicate(timeout=10)[1] if program.poll() is not None else "MOSS was never started"
        sidecar = int(pid_file.read_text())
        program.send_signal(signal.SIGTERM)  # to the program only, as `kill <pid>` does
        program.communicate(timeout=120)
    finally:
        if program.poll() is None:
            program.kill()
            program.communicate()
    try:
        os.kill(sidecar, 0)
    except ProcessLookupError:
        return
    os.kill(sidecar, 9)  # do not leave it behind when the test fails
    pytest.fail("the sidecar outlived the program that started it")
