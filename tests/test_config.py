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
    assert config.moss_attn == "flash_attention_2"  # normalized to lower case
    monkeypatch.delenv("MOSS_ATTN")
    assert load_config().moss_attn == "sdpa"  # sdpa by default (faster than FA2 in measurements)
    assert load_config().moss_decode == "fast"  # fast by default: switched after E08–E11 verified it; hf is the bit-exact conservative path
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


def test_load_config_accepts_local_engine(monkeypatch):
    monkeypatch.setenv("ASR_ENGINE", "local")
    assert load_config().asr_engine == "local"


@pytest.mark.parametrize("value, engine", [("LOCAL", "local"), ("Modal", "modal")])
def test_load_config_lowercases_the_engine(monkeypatch, value, engine):
    """Everything after load_config compares against the lower-case names."""
    monkeypatch.setenv("ASR_ENGINE", value)
    assert load_config().asr_engine == engine


@pytest.mark.parametrize("engine", ["firered", "breeze", "moss", "", "lokal"])
def test_load_config_rejects_removed_empty_and_misspelt_engines(monkeypatch, engine):
    """An empty or misspelt value is an error too, never read as the default."""
    monkeypatch.setenv("ASR_ENGINE", engine)
    with pytest.raises(ValueError) as excinfo:
        load_config()
    message = str(excinfo.value)
    assert "modal" in message
    assert "local" in message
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


# ---------- The two engines never stand in for each other ----------

class _MustNotBuildRemote:
    """Stands in for RemoteTranscriber: building it is the failure."""

    def __init__(self, *args, **kwargs):
        raise AssertionError("the remote engine must not be built")


def test_local_engine_transcribes_on_this_machine_without_modal(monkeypatch, tmp_path):
    import subprocess
    import wave

    from src.asr_base import ASRSegment
    from src.asr_model import load_model
    from src.transcriber import transcribe_file

    # Swapped before load_model first imports the class (it imports inside the function)
    monkeypatch.setattr("src.modal_remote.RemoteTranscriber", _MustNotBuildRemote)
    monkeypatch.setitem(sys.modules, "modal", None)  # any `import modal` now fails

    class _Moss:
        def transcribe_long(self, wav_path, cancel_event=None, speech=None, on_progress=None):
            with wave.open(wav_path, "rb") as w:
                self.got = (wav_path, w.getframerate(), w.getnchannels())
            return [ASRSegment(text="你好", start_time=0.0, end_time=1.0, speaker="Speaker 1")]

    moss = _Moss()
    received = []
    monkeypatch.setattr(
        "src.moss_model.load_moss_model", lambda config: received.append(config) or moss
    )
    audio = tmp_path / "talk.m4a"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440",
         "-t", "3", "-c:a", "aac", str(audio)],
        check=True,
    )
    config = AppConfig(asr_engine="local")

    engine = load_model(config)
    result = transcribe_file(engine, str(audio), config)

    assert len(received) == 1 and received[0] is config  # the very object, not a copy
    assert result.text == "你好"
    path, rate, channels = moss.got
    assert path != str(audio) and (rate, channels) == (16000, 1)


def test_a_failed_local_load_does_not_reach_for_modal(monkeypatch):
    from src.asr_model import load_model

    monkeypatch.setattr("src.modal_remote.RemoteTranscriber", _MustNotBuildRemote)
    error = FileNotFoundError("no MOSS environment")

    def fail(config):
        raise error

    monkeypatch.setattr("src.moss_model.load_moss_model", fail)

    with pytest.raises(FileNotFoundError) as excinfo:
        load_model(AppConfig(asr_engine="local"))
    assert excinfo.value is error


def test_a_failed_remote_load_does_not_start_a_local_model(monkeypatch):
    from src.asr_model import load_model

    class _Broken:
        def __init__(self, config):
            raise RuntimeError("not deployed")

    monkeypatch.setattr("src.modal_remote.RemoteTranscriber", _Broken)
    loaded = []
    monkeypatch.setattr("src.moss_model.load_moss_model", lambda config: loaded.append(config))

    with pytest.raises(RuntimeError, match="not deployed"):
        load_model(AppConfig(asr_engine="modal"))
    assert loaded == []
