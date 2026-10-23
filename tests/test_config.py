import os
import sys

import pytest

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


def test_load_config_rejects_out_of_range_threshold(monkeypatch):
    monkeypatch.setenv("VAD_THRESHOLD", "1.5")
    with pytest.raises(ValueError, match="VAD_THRESHOLD"):
        load_config()


def test_load_config_rejects_non_numeric_value(monkeypatch):
    monkeypatch.setenv("VAD_THRESHOLD", "abc")
    with pytest.raises(ValueError, match="VAD_THRESHOLD"):
        load_config()


def test_load_config_parses_allowed_user_ids(monkeypatch):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USER_IDS", "123, 456,")
    config = load_config()
    assert config.telegram_allowed_user_ids == frozenset({123, 456})


def test_load_config_normalizes_api_base_url(monkeypatch):
    monkeypatch.setenv("TELEGRAM_API_BASE_URL", "http://localhost:8081/ ")
    config = load_config()
    assert config.telegram_api_base_url == "http://localhost:8081"


def test_load_config_reads_moss_settings(monkeypatch):
    monkeypatch.setenv("MOSS_ATTN", "Flash_Attention_2")
    config = load_config()
    assert config.moss_port == 8083
    assert config.moss_window_sec == 600.0
    assert config.moss_attn == "flash_attention_2"  # 正規化為小寫
    monkeypatch.delenv("MOSS_ATTN")
    assert load_config().moss_attn == "sdpa"  # 預設 sdpa（實測比 FA2 快）
    assert load_config().moss_decode == "fast"  # 預設 fast：E08–E11 驗證後切換；hf 為位元固定的保守路徑
    assert load_config().moss_vram_margin_mib == 512
    monkeypatch.setenv("MOSS_VRAM_MARGIN_MIB", "0")
    assert load_config().moss_vram_margin_mib == 0
    monkeypatch.setenv("MOSS_VRAM_MARGIN_MIB", "-1")
    with pytest.raises(ValueError):
        load_config()
    monkeypatch.delenv("MOSS_VRAM_MARGIN_MIB")
    monkeypatch.setenv("MOSS_DECODE", " Fast ")
    assert load_config().moss_decode == "fast"


def test_load_config_accepts_modal_engine(monkeypatch):
    monkeypatch.setenv("ASR_ENGINE", "modal")
    config = load_config()
    assert config.asr_engine == "modal"


@pytest.mark.parametrize("engine", ["firered", "breeze", "moss"])
def test_load_config_rejects_removed_local_engines(monkeypatch, engine):
    monkeypatch.setenv("ASR_ENGINE", engine)
    with pytest.raises(ValueError) as excinfo:
        load_config()
    message = str(excinfo.value)
    assert "modal" in message
    assert "本機不跑模型" in message
    assert "multi-engine-final" in message


def test_engine_defaults_to_modal(monkeypatch):
    import src.config as config_mod

    # The main checkout's .env may set ASR_ENGINE; keep load_dotenv out of it
    monkeypatch.setattr(config_mod, "load_dotenv", lambda: None)
    monkeypatch.delenv("ASR_ENGINE")
    assert load_config().asr_engine == "modal"
    assert AppConfig().asr_engine == "modal"


def test_container_engine_constant():
    from src.config import CONTAINER_ENGINE

    assert CONTAINER_ENGINE == "moss"


def test_load_config_rejects_bad_moss_settings(monkeypatch):
    monkeypatch.setenv("MOSS_WINDOW_SEC", "30")
    with pytest.raises(ValueError, match="MOSS_WINDOW_SEC"):
        load_config()
    monkeypatch.setenv("MOSS_WINDOW_SEC", "1200")
    monkeypatch.setenv("MOSS_ATTN", "eager")
    with pytest.raises(ValueError, match="MOSS_ATTN"):
        load_config()
    monkeypatch.setenv("MOSS_ATTN", "sdpa")
    monkeypatch.setenv("MOSS_DECODE", "vllm")
    with pytest.raises(ValueError, match="MOSS_DECODE"):
        load_config()


def test_load_config_rejects_removed_engines(monkeypatch):
    monkeypatch.setenv("ASR_ENGINE", "qwen")
    with pytest.raises(ValueError, match="ASR_ENGINE"):
        load_config()


def test_load_config_rejects_unknown_engine(monkeypatch):
    monkeypatch.setenv("ASR_ENGINE", "whisper")
    with pytest.raises(ValueError, match="ASR_ENGINE"):
        load_config()


def test_appconfig_uses_float32_on_cpu(monkeypatch):
    import torch

    import src.config as config_mod

    monkeypatch.setattr(config_mod.torch.cuda, "is_available", lambda: False)
    config = AppConfig()
    assert config.device == "cpu"
    assert config.dtype == torch.float32


def test_appconfig_max_audio_duration_default():
    assert AppConfig().max_audio_duration_sec == 14400.0


def test_load_config_reads_max_audio_duration(monkeypatch):
    monkeypatch.setenv("MAX_AUDIO_DURATION_SEC", "7200")
    assert load_config().max_audio_duration_sec == 7200.0


def test_load_config_rejects_non_positive_max_duration(monkeypatch):
    for bad in ("0", "-100", "abc"):
        monkeypatch.setenv("MAX_AUDIO_DURATION_SEC", bad)
        with pytest.raises(ValueError, match="MAX_AUDIO_DURATION_SEC"):
            load_config()


def test_firered_idle_timeout_defaults_to_twenty_minutes():
    assert AppConfig().firered_idle_timeout_sec == 1200.0


def test_load_config_reads_firered_idle_timeout(monkeypatch):
    monkeypatch.setenv("FIRERED_IDLE_TIMEOUT_SEC", "600")
    assert load_config().firered_idle_timeout_sec == 600.0


def test_load_config_allows_disabling_firered_idle_timeout(monkeypatch):
    monkeypatch.setenv("FIRERED_IDLE_TIMEOUT_SEC", "0")
    assert load_config().firered_idle_timeout_sec == 0.0


def test_load_config_rejects_invalid_firered_idle_timeout(monkeypatch):
    for bad in ("-1", "nan", "abc"):
        monkeypatch.setenv("FIRERED_IDLE_TIMEOUT_SEC", bad)
        with pytest.raises(ValueError, match="FIRERED_IDLE_TIMEOUT_SEC"):
            load_config()


def test_load_model_builds_moss_engine_for_container_engine(monkeypatch):
    from src.asr_model import load_model
    from src.config import CONTAINER_ENGINE

    fake_engine = object()
    received = []
    monkeypatch.setattr(
        "src.moss_model.load_moss_model",
        lambda config: received.append(config) or fake_engine,
    )
    config = AppConfig(asr_engine=CONTAINER_ENGINE)

    assert load_model(config) is fake_engine
    assert received == [config]


@pytest.mark.parametrize("engine", ["breeze", "firered"])
def test_load_model_rejects_removed_engine(engine):
    from src.asr_model import load_model

    with pytest.raises(ValueError):
        load_model(AppConfig(asr_engine=engine))
