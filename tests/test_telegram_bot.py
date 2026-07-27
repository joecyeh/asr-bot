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
    assert line == "🎧 音檔時長：07:32｜⏱️ 總處理耗時：56 秒\n"


def test_format_stats_line_formats_hours():
    line = tb._format_stats_line(3725.0, 90.0)
    assert line == "🎧 音檔時長：01:02:05｜⏱️ 總處理耗時：90 秒\n"


def test_format_stats_line_without_duration():
    assert tb._format_stats_line(None, 10.6) == "⏱️ 總處理耗時：11 秒\n"


def test_format_stats_line_empty_when_nothing():
    assert tb._format_stats_line(None, None) == ""


def test_transcription_slot_reports_queue_position_and_runs_fifo(monkeypatch):
    """三件同時抵達時要顯示正確前件數，並依序取得轉錄席位。"""

    class _StatusMessage:
        def __init__(self):
            self.edits = []
            self.edited = asyncio.Event()

        async def edit_text(self, text):
            self.edits.append(text)
            self.edited.set()

    async def scenario():
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcribe_waiter_count", 0)

        messages = [_StatusMessage() for _ in range(3)]
        entered = [asyncio.Event() for _ in range(3)]
        release = [asyncio.Event() for _ in range(3)]

        async def run_one(index):
            async with tb._transcription_slot(messages[index]):
                entered[index].set()
                await release[index].wait()

        tasks = [asyncio.create_task(run_one(0))]
        await entered[0].wait()

        tasks.append(asyncio.create_task(run_one(1)))
        await messages[1].edited.wait()
        tasks.append(asyncio.create_task(run_one(2)))
        await messages[2].edited.wait()

        assert messages[0].edits == ["🎙️ 正在轉錄音訊，請稍候..."]
        assert "前面還有 1 件" in messages[1].edits[0]
        assert "前面還有 2 件" in messages[2].edits[0]

        release[0].set()
        await entered[1].wait()
        assert messages[1].edits[-1] == "🎙️ 正在轉錄音訊，請稍候..."

        release[1].set()
        await entered[2].wait()
        assert messages[2].edits[-1] == "🎙️ 正在轉錄音訊，請稍候..."

        release[2].set()
        await asyncio.gather(*tasks)
        assert tb._transcribe_waiter_count == 0
        assert not tb._transcribe_lock.locked()

    asyncio.run(scenario())


def test_transcription_slot_notice_failure_still_processes_audio(monkeypatch):
    """排隊提示送失敗是非核心 UI 錯誤，不得丟棄已下載的音檔。"""

    class _StatusMessage:
        def __init__(self, fail=False):
            self.fail = fail
            self.attempted = asyncio.Event()

        async def edit_text(self, text):
            self.attempted.set()
            if self.fail:
                raise RuntimeError("telegram unavailable")

    async def scenario():
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcribe_waiter_count", 0)

        failed_msg = _StatusMessage(fail=True)
        entered = asyncio.Event()

        async def queued_job():
            async with tb._transcription_slot(failed_msg):
                entered.set()

        async with tb._transcription_slot(_StatusMessage()):
            task = asyncio.create_task(queued_job())
            await failed_msg.attempted.wait()
            assert tb._transcribe_waiter_count == 1
            assert tb._transcribe_lock.locked()

        await task
        assert entered.is_set()
        assert tb._transcribe_waiter_count == 0
        assert not tb._transcribe_lock.locked()

    asyncio.run(scenario())


def test_transcription_slot_does_not_double_count_acquired_slow_notice(monkeypatch):
    """等待者已拿到鎖但排隊提示仍在傳送時，不得同時算成持鎖者和等待者。"""

    class _StatusMessage:
        def __init__(self, block_first=False):
            self.block_first = block_first
            self.edits = []
            self.first_edit_started = asyncio.Event()
            self.allow_first_edit = asyncio.Event()

        async def edit_text(self, text):
            self.edits.append(text)
            self.first_edit_started.set()
            if self.block_first and len(self.edits) == 1:
                await self.allow_first_edit.wait()

    async def scenario():
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcribe_waiter_count", 0)

        # 模擬目前正在轉錄的 A。
        await tb._transcribe_lock.acquire()

        b_msg = _StatusMessage(block_first=True)
        b_entered = asyncio.Event()
        b_release = asyncio.Event()

        async def run_b():
            async with tb._transcription_slot(b_msg):
                b_entered.set()
                await b_release.wait()

        b_task = asyncio.create_task(run_b())
        await b_msg.first_edit_started.wait()
        assert tb._transcribe_waiter_count == 1

        # A 完成；B 的 acquire task 先拿到鎖，但它的 Telegram 排隊提示仍卡住。
        tb._transcribe_lock.release()
        while tb._transcribe_waiter_count:
            await asyncio.sleep(0)
        assert tb._transcribe_lock.locked()

        c_msg = _StatusMessage()
        c_entered = asyncio.Event()

        async def run_c():
            async with tb._transcription_slot(c_msg):
                c_entered.set()

        c_task = asyncio.create_task(run_c())
        await c_msg.first_edit_started.wait()
        assert "前面還有 1 件" in c_msg.edits[0]

        b_msg.allow_first_edit.set()
        await b_entered.wait()
        b_release.set()
        await asyncio.gather(b_task, c_task)
        assert c_entered.is_set()
        assert tb._transcribe_waiter_count == 0
        assert not tb._transcribe_lock.locked()

    asyncio.run(scenario())


def test_transcription_slot_cancelled_after_acquire_releases_lock(monkeypatch):
    """背景 waiter 已拿到鎖但狀態更新仍卡住時，取消 handler 也必須釋放鎖。"""

    class _BlockingMessage:
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def edit_text(self, text):
            self.started.set()
            await self.release.wait()

    async def scenario():
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcribe_waiter_count", 0)

        await tb._transcribe_lock.acquire()  # 模擬 A 正在轉錄
        message = _BlockingMessage()

        async def queued_job():
            async with tb._transcription_slot(message):
                raise AssertionError("取消後不得進入轉錄")

        task = asyncio.create_task(queued_job())
        await message.started.wait()
        tb._transcribe_lock.release()  # 背景 acquire task 取得鎖
        while tb._transcribe_waiter_count:
            await asyncio.sleep(0)
        assert tb._transcribe_lock.locked()

        task.cancel()
        import pytest

        with pytest.raises(asyncio.CancelledError):
            await task
        assert tb._transcribe_waiter_count == 0
        assert not tb._transcribe_lock.locked()

    asyncio.run(scenario())


def test_process_audio_total_elapsed_includes_download_and_queue(monkeypatch):
    """完成訊息的總耗時要從下載前起算，且涵蓋等待轉錄鎖的時間。"""
    from src.transcriber import TranscriptResult

    class _File:
        file_path = None

        async def download_to_drive(self, path):
            with open(path, "wb") as f:
                f.write(b"audio")

    class _Bot:
        async def get_file(self, file_id):
            return _File()

    class _Message:
        def __init__(self):
            self.sent = _FakeSentMessage()
            self.documents = []

        async def reply_text(self, text, **kwargs):
            return self.sent

        async def reply_document(self, document, filename, caption):
            document.read()
            self.documents.append(filename)

    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    async def scenario():
        clock = [100.0]
        monkeypatch.setattr(tb, "monotonic", lambda: clock[0])
        monkeypatch.setattr(tb, "_model", object())
        monkeypatch.setattr(tb, "_config", AppConfig())
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcribe_waiter_count", 0)
        monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)
        monkeypatch.setattr(tb, "_probe_duration_sec", lambda path: 12.0)
        monkeypatch.setattr(
            tb,
            "transcribe_file",
            lambda *args: (
                clock.__setitem__(0, 225.4)
                or TranscriptResult(text="逐字稿", language="zh")
            ),
        )

        original_download = _File.download_to_drive

        async def download_then_advance(self, path):
            await original_download(self, path)
            clock[0] = 150.0

        monkeypatch.setattr(_File, "download_to_drive", download_then_advance)

        update = SimpleNamespace(
            message=_Message(),
            effective_user=SimpleNamespace(id=42),
        )
        context = SimpleNamespace(bot=_Bot())
        await tb._transcribe_lock.acquire()  # 模擬前面已有一件正在轉錄
        process_task = asyncio.create_task(
            tb._process_audio(
                update,
                context,
                file_id="file-id",
                file_name="meeting.m4a",
                file_size=5,
            )
        )
        while not update.message.sent.edits:
            await asyncio.sleep(0)

        assert "前面還有 1 件" in update.message.sent.edits[0]
        clock[0] = 200.0  # 排隊等待 50 秒後才輪到
        tb._transcribe_lock.release()
        await process_task

        assert update.message.documents == ["meeting_逐字稿.txt"]
        assert update.message.sent.edits[1] == "🎙️ 正在轉錄音訊，請稍候..."
        assert "⏱️ 總處理耗時：125 秒" in update.message.sent.edits[-1]

    asyncio.run(scenario())


def test_cancelled_handler_keeps_gpu_slot_until_worker_finishes(monkeypatch):
    """to_thread 無法被取消；handler 即使重複取消也要等 worker 結束才交棒。"""
    from src.transcriber import TranscriptResult

    class _StatusMessage:
        async def edit_text(self, text):
            pass

    async def scenario():
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcribe_waiter_count", 0)
        monkeypatch.setattr(tb, "_model", object())
        monkeypatch.setattr(tb, "_config", AppConfig())

        worker_started = asyncio.Event()
        release_worker = asyncio.Event()
        worker_finished = asyncio.Event()
        second_entered = asyncio.Event()
        order = []

        async def blocking_to_thread(func, *args, **kwargs):
            worker_started.set()
            await release_worker.wait()
            order.append("worker-finished")
            worker_finished.set()
            return TranscriptResult(text="done")

        monkeypatch.setattr(tb.asyncio, "to_thread", blocking_to_thread)

        async def first_job():
            async with tb._transcription_slot(_StatusMessage()):
                await tb._run_transcription_worker("first.m4a")

        async def second_job():
            async with tb._transcription_slot(_StatusMessage()):
                order.append("second-entered")
                second_entered.set()

        first = asyncio.create_task(first_job())
        await worker_started.wait()
        first.cancel()
        await asyncio.sleep(0)
        first.cancel()  # 模擬 shutdown 的重複 cancellation

        second = asyncio.create_task(second_job())
        await asyncio.sleep(0)
        assert not first.done()
        assert not second_entered.is_set()
        assert tb._transcribe_lock.locked()

        release_worker.set()
        import pytest

        with pytest.raises(asyncio.CancelledError):
            await first
        await second

        assert worker_finished.is_set()
        assert order == ["worker-finished", "second-entered"]
        assert tb._transcribe_waiter_count == 0
        assert not tb._transcribe_lock.locked()

    asyncio.run(scenario())


def test_transcription_worker_error_propagates_without_leaking_task(monkeypatch):
    """未取消時 worker 的原始錯誤要正常傳出，不能被 shield 吞掉。"""
    import pytest

    async def failing_to_thread(func, *args, **kwargs):
        raise RuntimeError("model failed")

    async def scenario():
        monkeypatch.setattr(tb.asyncio, "to_thread", failing_to_thread)
        with pytest.raises(RuntimeError, match="model failed"):
            await tb._run_transcription_worker("broken.m4a")

    asyncio.run(scenario())


def test_cancelled_handler_logs_late_worker_error(monkeypatch):
    """handler 取消後 worker 才失敗時，仍要留下模型錯誤供診斷。"""
    import pytest

    class _Logger:
        def __init__(self):
            self.errors = []

        def error(self, message, **kwargs):
            self.errors.append((message, kwargs))

    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()
        logger = _Logger()

        async def late_failure(func, *args, **kwargs):
            started.set()
            await release.wait()
            raise RuntimeError("late model failure")

        monkeypatch.setattr(tb.asyncio, "to_thread", late_failure)
        monkeypatch.setattr(tb, "_get_logger", lambda: logger)

        task = asyncio.create_task(tb._run_transcription_worker("broken.m4a"))
        await started.wait()
        task.cancel()
        release.set()

        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(logger.errors) == 1
        assert "背景轉錄仍以錯誤結束" in logger.errors[0][0]
        assert logger.errors[0][1]["exc_info"] is True

    asyncio.run(scenario())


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
