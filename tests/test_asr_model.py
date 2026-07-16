import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.asr_model import load_model
from src.config import AppConfig, SUPPORTED_ENGINES


def _config_with_engine(engine: str) -> AppConfig:
    config = AppConfig()
    config.asr_engine = engine
    return config


def _install_fake_engine_module(monkeypatch, module_name: str, func_name: str):
    """注入假的引擎模組，攔截 load_model 的延遲 import（不實際載模型）。"""
    sentinel = object()
    calls = {}

    def fake_load(config):
        calls["config"] = config
        return sentinel

    fake_module = types.ModuleType(module_name)
    setattr(fake_module, func_name, fake_load)
    monkeypatch.setitem(sys.modules, module_name, fake_module)
    return sentinel, calls


def test_supported_engines_contains_all_three():
    assert set(SUPPORTED_ENGINES) == {"breeze", "qwen", "sensevoice"}


def test_load_model_dispatches_sensevoice(monkeypatch):
    sentinel, calls = _install_fake_engine_module(
        monkeypatch, "src.sensevoice_model", "load_sensevoice_model"
    )
    config = _config_with_engine("sensevoice")
    assert load_model(config) is sentinel
    assert calls["config"] is config


def test_load_model_dispatches_sensevoice_case_insensitive(monkeypatch):
    sentinel, _ = _install_fake_engine_module(
        monkeypatch, "src.sensevoice_model", "load_sensevoice_model"
    )
    assert load_model(_config_with_engine("SenseVoice")) is sentinel


def test_load_model_dispatches_breeze(monkeypatch):
    sentinel, _ = _install_fake_engine_module(
        monkeypatch, "src.breeze_model", "load_breeze_model"
    )
    assert load_model(_config_with_engine("breeze")) is sentinel


def test_load_model_dispatches_qwen(monkeypatch):
    sentinel, _ = _install_fake_engine_module(
        monkeypatch, "src.qwen_model", "load_qwen_model"
    )
    assert load_model(_config_with_engine("qwen")) is sentinel


def test_load_model_rejects_unknown_engine():
    with pytest.raises(ValueError, match="whisper"):
        load_model(_config_with_engine("whisper"))
