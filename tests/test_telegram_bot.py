import os
import sys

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
