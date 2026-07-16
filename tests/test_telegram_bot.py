import asyncio
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.telegram_bot as tb
from src.config import AppConfig


def test_resolve_local_file_path_translates_container_prefix(monkeypatch, tmp_path):
    shared = tmp_path / "tgapi"
    (shared / "token" / "documents").mkdir(parents=True)
    f = shared / "token" / "documents" / "file_1.m4a"
    f.write_bytes(b"audio")

    config = AppConfig()
    config.telegram_local_dir = str(shared)
    monkeypatch.setattr(tb, "_config", config)

    got = tb._resolve_local_file_path(
        "/var/lib/telegram-bot-api/token/documents/file_1.m4a"
    )
    assert got == str(f)

    # PTB get_file() 會把主機上不存在的絕對路徑包成完整 URL，也要能解析
    wrapped = (
        "http://localhost:8081/file/bottoken:AAA"
        "//var/lib/telegram-bot-api/token/documents/file_1.m4a"
    )
    assert tb._resolve_local_file_path(wrapped) == str(f)


def test_resolve_local_file_path_raises_when_mapping_broken(monkeypatch, tmp_path):
    """local mode 下映射到的檔案不存在 = 設定錯誤，應明確報錯而非 fallback。"""
    import pytest

    config = AppConfig()
    config.telegram_local_dir = str(tmp_path)
    monkeypatch.setattr(tb, "_config", config)

    with pytest.raises(FileNotFoundError):
        tb._resolve_local_file_path("/var/lib/telegram-bot-api/token/documents/nope.m4a")


def test_resolve_local_file_path_ignores_non_container_paths(monkeypatch, tmp_path):
    config = AppConfig()
    config.telegram_local_dir = str(tmp_path)
    monkeypatch.setattr(tb, "_config", config)

    assert tb._resolve_local_file_path("documents/relative.m4a") is None
    assert tb._resolve_local_file_path("/var/lib/telegram-bot-api-evil/x.m4a") is None
    assert tb._resolve_local_file_path("/etc/passwd") is None
    assert tb._resolve_local_file_path(None) is None


def test_resolve_local_file_path_none_without_local_dir(monkeypatch):
    config = AppConfig()
    monkeypatch.setattr(tb, "_config", config)
    assert tb._resolve_local_file_path("/var/lib/telegram-bot-api/x/y.m4a") is None


def test_cleanup_stale_temp_files(monkeypatch, tmp_path):
    import time

    monkeypatch.setattr(tb.tempfile, "gettempdir", lambda: str(tmp_path))

    stale = tmp_path / "tg_audio_old.m4a"
    stale.write_bytes(b"x")
    os.utime(stale, (time.time() - 90000, time.time() - 90000))  # 25hr ago
    fresh = tmp_path / "transcript_new.txt"
    fresh.write_bytes(b"y")
    other = tmp_path / "unrelated.bin"
    other.write_bytes(b"z")

    tb._cleanup_stale_temp_files(max_age_hours=24.0)

    assert not stale.exists()
    assert fresh.exists()
    assert other.exists()


# =====================================================
# /model 指令
# =====================================================

class _FakeSentMessage:
    """reply_text 回傳的訊息物件，記錄後續 edit_text 內容。"""

    def __init__(self):
        self.edits = []

    async def edit_text(self, text):
        self.edits.append(text)
        return self


class _FakeMessage:
    def __init__(self):
        self.replies = []
        self.reply_markups = []
        self.sent = []

    async def reply_text(self, text, reply_markup=None):
        self.replies.append(text)
        self.reply_markups.append(reply_markup)
        sent = _FakeSentMessage()
        self.sent.append(sent)
        return sent


class _FakeCallbackQuery:
    def __init__(self, data):
        self.data = data
        self.answers = []
        self.edits = []

    async def answer(self, text=None, show_alert=False):
        self.answers.append((text, show_alert))

    async def edit_message_text(self, text, **kwargs):
        self.edits.append(text)
        return self


def _fake_update(user_id=42):
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id, full_name="Test User"),
        message=_FakeMessage(),
        callback_query=None,
    )


def _fake_callback_update(data, user_id=42):
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id, full_name="Test User"),
        message=None,
        callback_query=_FakeCallbackQuery(data),
    )


def _fake_context(args=None):
    return SimpleNamespace(args=args or [])


def test_cmd_model_rejects_unauthorized_user(monkeypatch):
    config = AppConfig()
    config.asr_engine = "breeze"
    config.telegram_allowed_user_ids = frozenset({1})
    old_model = object()
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", old_model)

    update = _fake_update(user_id=999)
    asyncio.run(tb.cmd_model(update, _fake_context(["sensevoice"])))

    assert "🚫" in update.message.replies[0]
    assert config.asr_engine == "breeze"  # 未切換
    assert tb._model is old_model  # 模型未被卸載


def test_cmd_model_without_args_shows_keyboard(monkeypatch):
    config = AppConfig()
    config.asr_engine = "breeze"
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", object())

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context([])))

    reply = update.message.replies[0]
    assert "目前模型：breeze" in reply

    markup = update.message.reply_markups[0]
    assert markup is not None
    callback_data = [
        btn.callback_data for row in markup.inline_keyboard for btn in row
    ]
    assert callback_data == ["model:breeze", "model:qwen", "model:sensevoice"]


def test_cmd_model_rejects_unknown_model(monkeypatch):
    config = AppConfig()
    config.asr_engine = "breeze"
    old_model = object()
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", old_model)

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context(["whisper"])))

    assert "未知的模型" in update.message.replies[0]
    assert config.asr_engine == "breeze"
    assert tb._model is old_model


def test_cmd_model_noop_when_already_active(monkeypatch):
    config = AppConfig()
    config.asr_engine = "breeze"
    old_model = object()
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", old_model)

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context(["breeze"])))

    assert "已是" in update.message.replies[0]
    assert tb._model is old_model


def test_cmd_model_switches_model(monkeypatch):
    config = AppConfig()
    config.asr_engine = "breeze"
    new_model = object()
    load_calls = []

    def fake_load_model(cfg):
        load_calls.append(cfg.asr_engine)
        return new_model

    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", object())
    monkeypatch.setattr(tb, "load_model", fake_load_model)

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context(["sensevoice"])))

    assert load_calls == ["sensevoice"]
    assert config.asr_engine == "sensevoice"
    assert tb._model is new_model
    assert any("✅" in e for e in update.message.sent[0].edits)


def test_cmd_model_rolls_back_on_load_failure(monkeypatch):
    config = AppConfig()
    config.asr_engine = "breeze"
    rollback_model = object()
    load_calls = []

    def fake_load_model(cfg):
        load_calls.append(cfg.asr_engine)
        if cfg.asr_engine == "sensevoice":
            raise RuntimeError("模擬載入失敗")
        return rollback_model

    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", object())
    monkeypatch.setattr(tb, "load_model", fake_load_model)

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context(["sensevoice"])))

    assert load_calls == ["sensevoice", "breeze"]
    assert config.asr_engine == "breeze"  # 已還原
    assert tb._model is rollback_model
    edits = update.message.sent[0].edits
    assert any("❌" in e and "回退" in e for e in edits)


# =====================================================
# /model inline keyboard callback
# =====================================================

def test_model_callback_rejects_unauthorized_user(monkeypatch):
    config = AppConfig()
    config.asr_engine = "breeze"
    config.telegram_allowed_user_ids = frozenset({1})
    old_model = object()
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", old_model)

    update = _fake_callback_update("model:sensevoice", user_id=999)
    asyncio.run(tb.handle_model_callback(update, _fake_context()))

    text, show_alert = update.callback_query.answers[0]
    assert "🚫" in text
    assert show_alert is True
    assert config.asr_engine == "breeze"
    assert tb._model is old_model
    assert update.callback_query.edits == []  # 未進入切換流程


def test_model_callback_switches_model(monkeypatch):
    config = AppConfig()
    config.asr_engine = "breeze"
    new_model = object()

    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", object())
    monkeypatch.setattr(tb, "load_model", lambda cfg: new_model)

    update = _fake_callback_update("model:sensevoice")
    asyncio.run(tb.handle_model_callback(update, _fake_context()))

    assert config.asr_engine == "sensevoice"
    assert tb._model is new_model
    edits = update.callback_query.edits
    assert any("⏳" in e for e in edits)  # 先顯示切換中
    assert any("✅" in e for e in edits)  # 完成後更新結果


def test_model_callback_rejects_unknown_model(monkeypatch):
    config = AppConfig()
    config.asr_engine = "breeze"
    old_model = object()
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", old_model)

    update = _fake_callback_update("model:whisper")
    asyncio.run(tb.handle_model_callback(update, _fake_context()))

    assert any("未知的模型" in e for e in update.callback_query.edits)
    assert config.asr_engine == "breeze"
    assert tb._model is old_model


def test_model_callback_noop_when_already_active(monkeypatch):
    config = AppConfig()
    config.asr_engine = "breeze"
    old_model = object()
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", old_model)

    update = _fake_callback_update("model:breeze")
    asyncio.run(tb.handle_model_callback(update, _fake_context()))

    assert any("已是" in e for e in update.callback_query.edits)
    assert tb._model is old_model


# =====================================================
# 轉錄統計（音檔時長 / 處理耗時）
# =====================================================

def test_format_stats_line_with_both_values():
    line = tb._format_stats_line(452.0, 56.4)
    assert line == "🎧 音檔時長：07:32｜⏱️ 處理耗時：56 秒\n"


def test_format_stats_line_formats_hours():
    line = tb._format_stats_line(3725.0, 90.0)
    assert line == "🎧 音檔時長：01:02:05｜⏱️ 處理耗時：90 秒\n"


def test_format_stats_line_without_duration():
    assert tb._format_stats_line(None, 10.6) == "⏱️ 處理耗時：11 秒\n"


def test_format_stats_line_empty_when_nothing():
    assert tb._format_stats_line(None, None) == ""


def test_probe_duration_parses_ffprobe_output(monkeypatch):
    def fake_run(*args, **kwargs):
        return SimpleNamespace(stdout="12.345\n", returncode=0)

    monkeypatch.setattr(tb.subprocess, "run", fake_run)
    assert tb._probe_duration_sec("dummy.wav") == 12.345


def test_probe_duration_returns_none_on_error(monkeypatch):
    def fake_run(*args, **kwargs):
        raise FileNotFoundError("no ffprobe")

    monkeypatch.setattr(tb.subprocess, "run", fake_run)
    assert tb._probe_duration_sec("dummy.wav") is None


def test_probe_duration_returns_none_on_garbage_output(monkeypatch):
    def fake_run(*args, **kwargs):
        return SimpleNamespace(stdout="", returncode=1)

    monkeypatch.setattr(tb.subprocess, "run", fake_run)
    assert tb._probe_duration_sec("dummy.wav") is None


def test_gpu_status_text_parses_nvidia_smi(monkeypatch):
    class FakeProc:
        returncode = 0
        stdout = "NVIDIA GeForce RTX 4060, 3700, 8188, 42, 55\n"

    monkeypatch.setattr(tb.subprocess, "run", lambda *a, **k: FakeProc())
    text = tb._gpu_status_text()
    assert "RTX 4060" in text
    assert "3.6 / 8.0 GB" in text
    assert "42%" in text
    assert "55°C" in text


def test_gpu_status_text_handles_missing_nvidia_smi(monkeypatch):
    def raise_fnf(*a, **k):
        raise FileNotFoundError

    monkeypatch.setattr(tb.subprocess, "run", raise_fnf)
    assert "找不到 nvidia-smi" in tb._gpu_status_text()
