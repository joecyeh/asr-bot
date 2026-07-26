"""音訊轉檔的行為契約測試(ffmpeg 串流改寫的回歸防護)。"""
import os
import subprocess
import sys
import wave

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.audio_utils import cleanup_temp_files, convert_to_wav, convert_to_wav_hq


@pytest.fixture
def tone_m4a(tmp_path):
    """2 秒 440Hz 立體聲 m4a 測試音檔。"""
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
    """輸入已是 wav → 直接回傳原路徑,不產生暫存檔。"""
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 1600)
    assert convert_to_wav(str(p)) == str(p)


def test_convert_to_wav_raises_on_garbage(tmp_path):
    """壞檔要拋例外,不得產出看似成功的空 wav。"""
    p = tmp_path / "junk.m4a"
    p.write_bytes(b"not audio at all")
    with pytest.raises(Exception):
        convert_to_wav(str(p))
