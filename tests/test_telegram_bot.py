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

    import src.audio_utils as au

    monkeypatch.setattr(au.tempfile, "gettempdir", lambda: str(tmp_path))

    stale = tmp_path / "tg_audio_old.m4a"
    stale.write_bytes(b"x")
    os.utime(stale, (time.time() - 90000, time.time() - 90000))  # 25hr ago
    fresh = tmp_path / "transcript_new.txt"
    fresh.write_bytes(b"y")
    other = tmp_path / "unrelated.bin"
    other.write_bytes(b"z")

    au.cleanup_stale_temp_files(max_age_hours=24.0)

    assert not stale.exists()
    assert fresh.exists()  # 週期清理不動未超齡檔案（可能正在處理中）
    assert other.exists()


def test_cleanup_stale_temp_files_startup_removes_fresh(monkeypatch, tmp_path):
    """啟動清理（0 小時門檻）：殘檔再新也清——單一實例下必為上一輪殘留。"""
    import src.audio_utils as au

    monkeypatch.setattr(au.tempfile, "gettempdir", lambda: str(tmp_path))

    fresh_file = tmp_path / "vocmix_fresh.wav"
    fresh_file.write_bytes(b"x")
    fresh_dir = tmp_path / "asr_hq_fresh"
    fresh_dir.mkdir()
    (fresh_dir / "audio.wav").write_bytes(b"y")
    other = tmp_path / "unrelated.bin"
    other.write_bytes(b"z")

    au.cleanup_stale_temp_files(max_age_hours=0.0)

    assert not fresh_file.exists()
    assert not fresh_dir.exists()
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


def _fake_update(user_id=42):
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id, full_name="Test User"),
        message=_FakeMessage(),
        callback_query=None,
    )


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


def test_duration_limit_message_rejects_overlong():
    """5 小時檔要被擋,訊息含實際時長與上限。"""
    from src.config import AppConfig
    import src.telegram_bot as tb

    msg = tb._duration_limit_message(5 * 3600.0, AppConfig())
    assert msg is not None
    assert "5.0 小時" in msg
    assert "4.0 小時" in msg


def test_duration_limit_message_passes_normal_and_unknown():
    """1 小時放行;探測不到時長(None)也放行。"""
    from src.config import AppConfig
    import src.telegram_bot as tb

    config = AppConfig()
    assert tb._duration_limit_message(3600.0, config) is None
    assert tb._duration_limit_message(None, config) is None
    assert tb._duration_limit_message(14400.0, config) is None  # 剛好等於上限


def test_duration_limit_message_respects_config(monkeypatch):
    from src.config import AppConfig
    import src.telegram_bot as tb

    config = AppConfig(max_audio_duration_sec=60.0)
    assert tb._duration_limit_message(61.0, config) is not None
    assert tb._duration_limit_message(59.0, config) is None


def test_handlers_ignore_updates_without_message_or_user():
    """channel_post 等非私訊 update(message/effective_user 為 None)不得炸例外。"""
    import src.telegram_bot as tb

    class _Upd:
        message = None
        effective_user = None

    for handler in (tb.handle_voice, tb.handle_audio, tb.handle_document):
        asyncio.run(handler(_Upd(), None))  # 不得拋 AttributeError


def test_process_audio_reports_error_when_processing_msg_fails(monkeypatch):
    """「處理中」提示發送失敗(限流/網路抖動)時不得靜默,要回報錯誤訊息。"""
    import src.telegram_bot as tb
    from src.config import AppConfig

    monkeypatch.setattr(tb, "_model", object())
    monkeypatch.setattr(tb, "_config", AppConfig())

    class _Msg:
        def __init__(self):
            self.replies = []

        async def reply_text(self, text, **kw):
            if not self.replies:
                self.replies.append("<failed>")
                raise RuntimeError("flood control")
            self.replies.append(text)

    class _User:
        id = 1

    class _Upd:
        message = _Msg()
        effective_user = _User()

    upd = _Upd()
    asyncio.run(tb._process_audio(upd, None, "fid"))  # 不得往外拋
    assert any("❌" in r for r in upd.message.replies)


def test_create_bot_registers_global_error_handler(monkeypatch):
    """create_bot 必須註冊全域 error handler,漏網例外才會進自家日誌。"""
    import src.telegram_bot as tb
    from src.config import AppConfig

    monkeypatch.setattr(tb, "cleanup_stale_temp_files", lambda **k: None)
    app = tb.create_bot(model=object(), config=AppConfig(telegram_bot_token="123:abc"))
    assert len(app.error_handlers) >= 1
