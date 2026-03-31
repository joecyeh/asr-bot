"""GUI 相關單元測試。"""

import os
import sys
import types

import torch
import gui
from src.config import create_gui_config


def test_gui_config_uses_breeze_engine():
    config = create_gui_config()
    assert config.asr_engine == "breeze"


def test_gui_config_uses_cpu():
    config = create_gui_config()
    assert config.device == "cpu"


def test_gui_config_disables_speaker_labels():
    config = create_gui_config()
    assert config.enable_speaker_labels is False


def test_gui_config_enables_vad():
    config = create_gui_config()
    assert config.enable_vad is True


def test_gui_config_uses_float32_on_cpu():
    config = create_gui_config()
    assert config.dtype == torch.float32


def test_gui_config_has_breeze_model_path():
    config = create_gui_config()
    assert hasattr(config, "breeze_model_path")
    assert config.breeze_model_path == ""


def test_prepend_to_path_adds_directory_once(monkeypatch, tmp_path):
    ffmpeg_dir = tmp_path / "ffmpeg"
    ffmpeg_dir.mkdir()
    original_entries = [str(tmp_path / "existing-a"), str(tmp_path / "existing-b")]
    monkeypatch.setenv("PATH", os.pathsep.join(original_entries))

    gui.prepend_to_path(str(ffmpeg_dir))
    gui.prepend_to_path(str(ffmpeg_dir))

    assert os.environ["PATH"].split(os.pathsep) == [str(ffmpeg_dir), *original_entries]


def test_setup_ffmpeg_prepends_path_and_sets_converter(monkeypatch, tmp_path):
    ffmpeg_dir = tmp_path / "ffmpeg"
    ffmpeg_dir.mkdir()
    ffmpeg_exe = ffmpeg_dir / "ffmpeg.exe"
    ffmpeg_exe.write_text("", encoding="utf-8")
    (ffmpeg_dir / "ffprobe.exe").write_text("", encoding="utf-8")

    fake_pydub = types.ModuleType("pydub")

    class FakeAudioSegment:
        converter = None
        ffprobe = "unchanged"

    fake_pydub.AudioSegment = FakeAudioSegment

    monkeypatch.setattr(gui, "find_resource_dir", lambda *parts: str(ffmpeg_dir))
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    monkeypatch.setitem(sys.modules, "pydub", fake_pydub)

    gui.setup_ffmpeg()

    assert os.environ["PATH"].split(os.pathsep)[0] == str(ffmpeg_dir)
    assert FakeAudioSegment.converter == str(ffmpeg_exe)
    assert FakeAudioSegment.ffprobe == "unchanged"
