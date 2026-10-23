"""Behavior contract tests for audio conversion (regression guard for the ffmpeg streaming rewrite)."""
import os
import subprocess
import sys
import wave

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.audio_utils import cleanup_temp_files, convert_to_wav, convert_to_wav_hq


@pytest.fixture
def tone_m4a(tmp_path):
    """A 2-second 440Hz stereo m4a test file."""
    p = tmp_path / "tone.m4a"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
            "-t", "2", "-ac", "2", "-c:a", "aac", str(p),
        ],
        check=True,
    )
    return str(p)


def _wav_props(path):
    with wave.open(path, "rb") as w:
        return {
            "channels": w.getnchannels(),
            "rate": w.getframerate(),
            "duration": w.getnframes() / w.getframerate(),
        }


def test_convert_to_wav_16k_mono(tone_m4a):
    out = convert_to_wav(tone_m4a)
    try:
        props = _wav_props(out)
        assert props["channels"] == 1
        assert props["rate"] == 16000
        assert abs(props["duration"] - 2.0) < 0.2
    finally:
        cleanup_temp_files(out)


def test_convert_to_wav_hq_44k_stereo(tone_m4a):
    out = convert_to_wav_hq(tone_m4a)
    try:
        props = _wav_props(out)
        assert props["channels"] == 2
        assert props["rate"] == 44100
        assert abs(props["duration"] - 2.0) < 0.2
    finally:
        cleanup_temp_files(out)


def test_convert_to_wav_passthrough_for_wav(tmp_path):
    """Input already wav → return the original path, with no temp file."""
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 1600)
    assert convert_to_wav(str(p)) == str(p)


def test_convert_to_wav_raises_on_garbage(tmp_path):
    """A broken file must raise, never produce an empty wav that looks like success."""
    p = tmp_path / "junk.m4a"
    p.write_bytes(b"not audio at all")
    with pytest.raises(Exception):
        convert_to_wav(str(p))


def test_ffmpeg_convert_has_timeout(monkeypatch, tmp_path):
    """The conversion subprocess must have a timeout, so a hung ffmpeg never holds the transcription lock forever."""
    import src.audio_utils as au

    captured = {}

    class _P:
        returncode = 0
        stderr = ""

    def fake_run(cmd, **kw):
        captured.update(kw)
        return _P()

    monkeypatch.setattr(au.subprocess, "run", fake_run)
    au._ffmpeg_convert("in.m4a", str(tmp_path / "out.wav"), channels=1, rate=16000)
    assert captured.get("timeout") and captured["timeout"] > 0


def test_convert_cleans_partial_output_on_keyboard_interrupt(monkeypatch, tmp_path):
    """Ctrl-C (KeyboardInterrupt) must also clean up the partly written wav and the empty temp directory."""
    import src.audio_utils as au

    created = {}
    real_mkdtemp = au.tempfile.mkdtemp

    def spy_mkdtemp(**kw):
        d = real_mkdtemp(**kw)
        created["dir"] = d
        return d

    def fake_convert(inp, outp, channels, rate):
        with open(outp, "w") as f:
            f.write("partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(au.tempfile, "mkdtemp", spy_mkdtemp)
    monkeypatch.setattr(au, "_ffmpeg_convert", fake_convert)

    src_file = tmp_path / "a.m4a"
    src_file.write_bytes(b"x")
    with pytest.raises(KeyboardInterrupt):
        au.convert_to_wav(str(src_file))
    assert not os.path.exists(created["dir"])  # both the partial output and the empty directory are removed
