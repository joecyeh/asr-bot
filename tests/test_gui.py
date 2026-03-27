"""GUI 相關單元測試。"""

import torch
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
