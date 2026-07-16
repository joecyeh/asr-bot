import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import AppConfig, load_config


def test_appconfig_vad_defaults():
    config = AppConfig()
    assert config.vad_threshold == 0.5
    assert config.vad_min_speech_duration_ms == 250


def test_load_config_reads_vad_threshold(monkeypatch):
    monkeypatch.setenv("VAD_THRESHOLD", "0.3")
    config = load_config()
    assert config.vad_threshold == 0.3


def test_load_config_reads_vad_min_speech_duration(monkeypatch):
    monkeypatch.setenv("VAD_MIN_SPEECH_DURATION_MS", "300")
    config = load_config()
    assert config.vad_min_speech_duration_ms == 300
