import asyncio
import errno
import logging
import re
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.telegram_bot as tb
import src.telegram_text as tt
from src.audio_utils import NoAudioTrackError
from src.config import AppConfig


@pytest.fixture(autouse=True)
def _isolate_shutdown_flag(monkeypatch):
    """Shutdown tests set the global "shutting down" flag; reset it before each test and restore it after, so tests do not depend on order."""
    monkeypatch.setattr(tb, "_shutting_down", False)


@pytest.fixture(autouse=True)
def _no_invalid_html_sent():
    """At the end of each test, check that no invalid Telegram HTML was sent (including paths where product code swallows the exception)."""
    _html_violations.clear()
    _shown.clear()
    yield
    assert not _html_violations, _html_violations


@pytest.fixture(autouse=True)
def _isolate_language_file(monkeypatch, tmp_path_factory):
    """
    Point the language file at an empty temp folder and start with nobody having chosen:
    pressing a language button or calling create_bot would otherwise read and write the
    real user_languages.json in the project root.
    """
    path = tmp_path_factory.mktemp("language") / "user_languages.json"
    monkeypatch.setattr(tb, "_LANGUAGE_FILE", str(path))
    monkeypatch.setattr(tb, "_user_languages", {})


# A distinctive fake bot token: the shared directory's folder name is the token, so
# leak checks grep the logs for it
_TOKEN = "123456:TESTTOKENxyz"


@pytest.fixture
def bot_log(caplog):
    """Project loggers do not propagate, so hand caplog's handler to the bot, audio and pipeline loggers.

    Propagation is switched off here too: when no earlier test has set the loggers up, they
    still propagate and caplog would get every record twice.
    """
    loggers = [
        logging.getLogger(name) for name in ("src.telegram_bot", "src.audio_utils", "src.transcriber")
    ]
    saved = [logger.propagate for logger in loggers]
    for logger in loggers:
        logger.addHandler(caplog.handler)
        logger.propagate = False
    yield caplog
    for logger, propagate in zip(loggers, saved):
        logger.removeHandler(caplog.handler)
        logger.propagate = propagate


def test_resolve_local_file_path_translates_container_prefix(monkeypatch, tmp_path):
    shared = tmp_path / "tgapi"
    (shared / _TOKEN / "documents").mkdir(parents=True)
    f = shared / _TOKEN / "documents" / "file_1.m4a"
    f.write_bytes(b"audio")

    config = AppConfig()
    config.telegram_local_dir = str(shared)
    monkeypatch.setattr(tb, "_config", config)

    got = tb._resolve_local_file_path(
        f"/var/lib/telegram-bot-api/{_TOKEN}/documents/file_1.m4a"
    )
    assert got == str(f)

    # PTB get_file() wraps an absolute path missing on the host into a full URL; that
    # must resolve too
    wrapped = (
        f"http://localhost:8081/file/bot{_TOKEN}"
        f"//var/lib/telegram-bot-api/{_TOKEN}/documents/file_1.m4a"
    )
    assert tb._resolve_local_file_path(wrapped) == str(f)


def test_resolve_local_file_path_raises_when_mapping_broken(monkeypatch, tmp_path):
    """In local mode, a mapped file that does not exist is a configuration error: report it clearly instead of falling back."""
    import pytest

    config = AppConfig()
    config.telegram_local_dir = str(tmp_path)
    monkeypatch.setattr(tb, "_config", config)

    with pytest.raises(FileNotFoundError):
        tb._resolve_local_file_path(f"/var/lib/telegram-bot-api/{_TOKEN}/documents/nope.m4a")


def test_resolve_local_file_path_error_does_not_leak_the_token(monkeypatch, tmp_path):
    monkeypatch.setattr(
        tb, "_config", AppConfig(telegram_bot_token=_TOKEN, telegram_local_dir=str(tmp_path))
    )
    with pytest.raises(FileNotFoundError) as exc:
        tb._resolve_local_file_path(f"/var/lib/telegram-bot-api/{_TOKEN}/documents/nope.m4a")
    assert "<token>/documents/nope.m4a" in str(exc.value)
    assert "TESTTOKENxyz" not in str(exc.value)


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
    assert tb._resolve_local_file_path(f"/var/lib/telegram-bot-api/{_TOKEN}/y.m4a") is None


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
    assert fresh.exists()  # periodic cleanup leaves files under the age limit alone (they may be in progress)
    assert other.exists()


def test_cleanup_stale_temp_files_startup_removes_fresh(monkeypatch, tmp_path):
    """Startup cleanup (0-hour threshold): leftovers go however new they are; with a single instance they must be left from the last run."""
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
# Shared Telegram fakes
# =====================================================

_HTML_ENTITY = re.compile(r"&(lt|gt|amp|quot|#\d+|#x[0-9a-fA-F]+);")


def _assert_telegram_html(text):
    """The bot sends HTML by default: only paired <b></b> is allowed; any other < > or an & that is not an entity makes Telegram reject the whole message."""
    depth = 0
    for tag in re.findall(r"</?b>", text):
        depth += 1 if tag == "<b>" else -1
        assert depth in (0, 1), text  # no nesting, no closing before opening
    assert depth == 0, text
    bare = text.replace("<b>", "").replace("</b>", "")
    assert "<" not in bare and ">" not in bare, text
    assert "&" not in _HTML_ENTITY.sub("", bare), text


# Invalid HTML received by the fake messages; paths such as progress edits swallow
# exceptions, so raising on the spot is not enough
_html_violations = []


def _check_telegram_html(text):
    try:
        _assert_telegram_html(text)
    except AssertionError:
        _html_violations.append(text)


# Everything the fakes showed a user in the current test: replies, edits, pop-ups,
# button labels, and the names and captions of the files sent
_shown = []


class _FakeSentMessage:
    """The message object returned by reply_text, recording later edit_text contents."""

    def __init__(self):
        self.edits = []

    async def edit_text(self, text):
        _check_telegram_html(text)
        _shown.append(text)
        self.edits.append(text)
        return self


class _FakeMessage:
    def __init__(self):
        self.animation = None
        self.replies = []
        self.reply_markups = []
        self.sent = []

    async def reply_text(self, text, reply_markup=None):
        _check_telegram_html(text)
        _shown.append(text)
        if reply_markup is not None:
            _shown.extend(button.text for row in reply_markup.inline_keyboard for button in row)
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
        if text is not None:
            _shown.append(text)
        self.answers.append((text, show_alert))

    async def edit_message_text(self, text, **kwargs):
        _check_telegram_html(text)
        _shown.append(text)
        self.edits.append(text)
        return self


def _fake_user(user_id=42, language_code=None):
    """language_code is what the user's Telegram app reports; None when it gives none."""
    return SimpleNamespace(id=user_id, full_name="Test User", language_code=language_code)


def _fake_update(user_id=42, language_code=None):
    return SimpleNamespace(
        effective_user=_fake_user(user_id, language_code),
        message=_FakeMessage(),
        callback_query=None,
    )


def _fake_callback_update(data, user_id=42, language_code=None):
    return SimpleNamespace(
        effective_user=_fake_user(user_id, language_code),
        message=None,
        callback_query=_FakeCallbackQuery(data),
    )


class _MenuBot:
    """
    Records each set_my_commands call as (commands, chat id of the scope, language_code).

    fail_chat: the call for that chat raises TelegramError (True: every call does).
    """

    def __init__(self, fail_chat=None):
        self.calls = []
        self._fail_chat = fail_chat

    async def set_my_commands(self, commands, scope=None, language_code=None):
        from telegram import BotCommandScopeChat
        from telegram.error import TelegramError

        assert scope is None or isinstance(scope, BotCommandScopeChat), scope
        chat_id = scope.chat_id if scope else None
        if self._fail_chat is True or (chat_id is not None and chat_id == self._fail_chat):
            raise TelegramError("Forbidden: bot was blocked by the user")
        self.calls.append(([(c.command, c.description) for c in commands], chat_id, language_code))


def _fake_context(args=None, bot=None):
    return SimpleNamespace(args=args or [], bot=bot or _MenuBot())


# =====================================================
# /stop command
# =====================================================

def test_cmd_stop_without_jobs_reports_idle(monkeypatch):
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque())

    update = _fake_update()
    asyncio.run(tb.cmd_stop(update, _fake_context([])))

    assert update.message.replies[0] == tt.NOTHING_TO_STOP["zh"]


def test_cmd_stop_shows_keyboard_with_states(monkeypatch):
    """Buttons list each file: the head as transcribing, the rest as queued, plus a stop-all button when there are several."""
    e1 = tb._QueuedTranscription(display_name="a.m4a")
    e2 = tb._QueuedTranscription(display_name="b.m4a")
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([e1, e2]))
    monkeypatch.setattr(tb, "_active_transcription_name", "a.m4a")

    update = _fake_update()
    asyncio.run(tb.cmd_stop(update, _fake_context([])))

    markup = update.message.reply_markups[0]
    labels = [btn.text for row in markup.inline_keyboard for btn in row]
    data = [btn.callback_data for row in markup.inline_keyboard for btn in row]
    assert labels[0] == "a.m4a（轉錄中）"
    assert labels[1] == "b.m4a（排隊中）"
    assert labels[2] == "全部停止"
    n = tb._STOP_MENU_NONCE
    assert data == [
        f"stop:{n}:{e1.seq}", f"stop:{n}:{e2.seq}", f"stop:{n}:all:{e2.seq}"
    ]


def test_stop_callback_cancels_single_entry(monkeypatch):
    e1 = tb._QueuedTranscription(display_name="a.m4a")
    e2 = tb._QueuedTranscription(display_name="b.m4a")
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([e1, e2]))
    monkeypatch.setattr(tb, "_active_transcription_name", None)

    update = _fake_callback_update(f"stop:{tb._STOP_MENU_NONCE}:{e2.seq}")
    asyncio.run(tb.handle_stop_callback(update, _fake_context()))

    assert e2.cancel_event.is_set()
    assert not e1.cancel_event.is_set()
    assert any("已送出停止：b.m4a" in e for e in update.callback_query.edits)


def test_cmd_stop_all_cancels_everything(monkeypatch):
    entries = [
        tb._QueuedTranscription(display_name=f"{i}.m4a") for i in range(3)
    ]
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque(entries))

    update = _fake_update()
    asyncio.run(tb.cmd_stop(update, _fake_context(["all"])))

    assert all(e.cancel_event.is_set() for e in entries)
    assert "全部 3 件" in update.message.replies[0]


def test_stop_callback_rejects_unauthorized_user(monkeypatch):
    config = AppConfig()
    config.telegram_allowed_user_ids = frozenset({1})
    entry = tb._QueuedTranscription(display_name="a.m4a")
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([entry]))

    update = _fake_callback_update(
        f"stop:{tb._STOP_MENU_NONCE}:{entry.seq}", user_id=999
    )
    asyncio.run(tb.handle_stop_callback(update, _fake_context()))

    text, show_alert = update.callback_query.answers[0]
    assert "沒有使用這個 Bot 的權限" in text
    assert show_alert is True
    assert not entry.cancel_event.is_set()


def test_stop_callback_stale_nonce_rejected(monkeypatch):
    """An old button left from before a restart (nonce mismatch): must not act, and asks for /stop again."""
    entry = tb._QueuedTranscription(display_name="a.m4a")
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([entry]))

    update = _fake_callback_update(f"stop:deadbeef:{entry.seq}")
    asyncio.run(tb.handle_stop_callback(update, _fake_context()))

    assert not entry.cancel_event.is_set()
    assert any("已過期" in e for e in update.callback_query.edits)


def test_stop_callback_all_respects_menu_generation(monkeypatch):
    """An old menu's "stop all" cancels only the jobs present when the menu was made, never ones queued later."""
    e1 = tb._QueuedTranscription(display_name="a.m4a")
    e2 = tb._QueuedTranscription(display_name="b.m4a")
    e3 = tb._QueuedTranscription(display_name="later.m4a")  # queued after the menu
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([e1, e2, e3]))

    # Simulate the menu being made when only e1 and e2 existed (max_seq = e2.seq)
    update = _fake_callback_update(f"stop:{tb._STOP_MENU_NONCE}:all:{e2.seq}")
    asyncio.run(tb.handle_stop_callback(update, _fake_context()))

    assert e1.cancel_event.is_set()
    assert e2.cancel_event.is_set()
    assert not e3.cancel_event.is_set()
    assert any("全部 2 件" in e for e in update.callback_query.edits)


def test_process_audio_cancel_after_last_poll_discards_result(
    monkeypatch, tmp_path
):
    """/stop after the client's last poll: transcription returns normally, and the
    final check before publishing must stop it, so no transcript is sent."""
    from src.transcriber import TranscriptResult

    class _File:
        file_path = None

        async def download_to_drive(self, path):
            with open(path, "wb") as f:
                f.write(b"audio")

    class _Bot:
        async def get_file(self, file_id, **kwargs):
            return _File()

    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        # The user presses /stop while the finished result is on its way back
        cancel_event.set()
        return TranscriptResult(text="不該被回傳的逐字稿", language="zh")

    async def scenario():
        monkeypatch.setattr(tb, "_model", object())
        monkeypatch.setattr(tb, "_config", AppConfig())
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_queue_notice_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)
        monkeypatch.setattr(tb, "_probe_duration_sec", lambda path: 5.0)
        monkeypatch.setattr(tb, "transcribe_file", fake_transcribe)

        update = SimpleNamespace(
            message=_FakeMessage(),
            effective_user=_fake_user(),
        )
        context = SimpleNamespace(bot=_Bot())
        await tb._process_audio(
            update, context, file_id="f", file_name="a.m4a", file_size=5
        )

        assert any("已取消" in e for e in update.message.sent[0].edits)
        # _FakeMessage has no reply_document: taking the reply path by mistake raises
        # AttributeError at once
        assert all(
            "轉錄完成" not in e for e in update.message.sent[0].edits
        )

    asyncio.run(scenario())


def test_process_audio_cancelled_during_download_skips_transcription(
    monkeypatch, tmp_path
):
    """/stop during the download: must not take the transcription slot; reports "已取消"."""

    class _File:
        file_path = None

        async def download_to_drive(self, path):
            with open(path, "wb") as f:
                f.write(b"audio")
            # Simulate the user pressing /stop during the download (the entry is already queued)
            tb._transcription_queue[0].cancel_event.set()

    class _Bot:
        async def get_file(self, file_id, **kwargs):
            return _File()

    async def scenario():
        monkeypatch.setattr(tb, "_model", object())
        monkeypatch.setattr(tb, "_config", AppConfig())
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_queue_notice_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_probe_duration_sec", lambda path: 5.0)
        monkeypatch.setattr(
            tb, "transcribe_file",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("不應轉錄")),
        )

        update = SimpleNamespace(
            message=_FakeMessage(),
            effective_user=_fake_user(),
        )
        context = SimpleNamespace(bot=_Bot())
        await tb._process_audio(
            update, context, file_id="f", file_name="a.m4a", file_size=5
        )

        assert any("已取消" in e for e in update.message.sent[0].edits)
        assert not tb._transcription_queue

    asyncio.run(scenario())


def test_display_file_name_strips_paths_controls_and_truncates():
    assert tb._display_file_name(r"C:\audio\meeting.m4a") == "meeting.m4a"
    assert tb._display_file_name("folder/a\n  b.mp3") == "a b.mp3"
    assert tb._display_file_name(None) == "voice.ogg"
    assert tb._display_file_name("x" * 121).endswith("...")
    assert len(tb._display_file_name("x" * 121)) == 120


def test_queue_notices_are_sent_in_fifo_position_order(monkeypatch):
    """When the first Telegram API reply is slow, the later 2/3 must not show up first."""

    async def scenario():
        monkeypatch.setattr(tb, "_queue_notice_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())

        entries = [
            tb._enqueue_transcription(name)[0]
            for name in ("A.m4a", "B.m4a", "C.m4a")
        ]
        calls = []
        texts = {}
        first_started = asyncio.Event()
        release_first = asyncio.Event()

        class _Message:
            def __init__(self, name):
                self.name = name

            async def reply_text(self, text):
                calls.append(self.name)
                texts[self.name] = text
                if self.name == "A":
                    first_started.set()
                    await release_first.wait()
                return SimpleNamespace(edit_text=None)

        updates = [
            SimpleNamespace(message=_Message(name))
            for name in ("A", "B", "C")
        ]

        first = asyncio.create_task(tb._send_queue_notice(updates[0], entries[0]))
        await first_started.wait()
        second = asyncio.create_task(tb._send_queue_notice(updates[1], entries[1]))
        third = asyncio.create_task(tb._send_queue_notice(updates[2], entries[2]))
        await asyncio.sleep(0)
        assert calls == ["A"]

        release_first.set()
        await asyncio.gather(first, second, third)
        assert calls == ["A", "B", "C"]
        assert texts["A"] == "<b>接收中</b>　A.m4a\n正在下載並檢查檔案…"
        assert "前面還有 1 件" in texts["B"]
        assert "前面還有 2 件" in texts["C"]

    asyncio.run(scenario())


def test_transcription_queue_uses_receive_order_not_ready_order(monkeypatch):
    """Even if B/C finish downloading before A, they must be transcribed in the A/B/C order their updates arrived."""

    class _StatusMessage:
        def __init__(self):
            self.edits = []

        async def edit_text(self, text):
            self.edits.append(text)

    async def scenario():
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_active_transcription_name", None)

        entries = []
        ahead_values = []
        for name in ("A.m4a", "B.m4a", "C.m4a"):
            entry, ahead = tb._enqueue_transcription(name)
            entries.append(entry)
            ahead_values.append(ahead)
        assert ahead_values == [0, 1, 2]
        assert entries[0].turn.is_set()
        assert not entries[1].turn.is_set()
        assert not entries[2].turn.is_set()

        order = []
        messages = [_StatusMessage() for _ in range(3)]
        entered = [asyncio.Event() for _ in range(3)]
        release = [asyncio.Event() for _ in range(3)]

        async def run_one(index):
            status = tb._TranscriptionStatus(messages[index], "ABC"[index] + ".m4a")
            async with tb._transcription_slot(status, entries[index]):
                order.append(index)
                entered[index].set()
                await release[index].wait()

        # Simulate the small B/C files downloading first and reaching the slot first.
        tasks = [
            asyncio.create_task(run_one(1)),
            asyncio.create_task(run_one(2)),
        ]
        await asyncio.sleep(0)
        assert not entered[1].is_set()
        assert not entered[2].is_set()

        tasks.append(asyncio.create_task(run_one(0)))
        await entered[0].wait()
        assert tb._active_transcription_name == "A.m4a"
        assert [e.split("\n")[0] for e in messages[0].edits] == ["<b>轉錄中</b>　A.m4a"]

        release[0].set()
        await entered[1].wait()
        assert tb._active_transcription_name == "B.m4a"
        assert [e.split("\n")[0] for e in messages[1].edits] == ["<b>轉錄中</b>　B.m4a"]

        release[1].set()
        await entered[2].wait()
        assert tb._active_transcription_name == "C.m4a"
        assert [e.split("\n")[0] for e in messages[2].edits] == ["<b>轉錄中</b>　C.m4a"]

        release[2].set()
        await asyncio.gather(*tasks)
        assert order == [0, 1, 2]
        assert not tb._transcription_queue
        assert tb._active_transcription_name is None
        assert not tb._transcribe_lock.locked()

    asyncio.run(scenario())


def test_transcription_slot_notice_failure_still_processes_audio(monkeypatch):
    """A failed transcription status edit is a non-core UI error and must not discard the downloaded audio."""

    class _StatusMessage:
        async def edit_text(self, text):
            raise RuntimeError("telegram unavailable")

    async def scenario():
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_active_transcription_name", None)
        entry, _ = tb._enqueue_transcription("meeting.m4a")

        entered = False
        async with tb._transcription_slot(
            tb._TranscriptionStatus(_StatusMessage(), "meeting.m4a"), entry
        ):
            entered = True
            assert tb._transcribe_lock.locked()

        assert entered
        assert not tb._transcription_queue
        assert tb._active_transcription_name is None
        assert not tb._transcribe_lock.locked()

    asyncio.run(scenario())


def test_failed_head_before_transcription_wakes_next_entry(monkeypatch):
    """After a queue head whose download / format check failed is removed, the next one must not get stuck forever."""
    async def scenario():
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_active_transcription_name", None)
        first, _ = tb._enqueue_transcription("bad.m4a")
        second, _ = tb._enqueue_transcription("good.m4a")
        assert not second.turn.is_set()

        tb._finish_queue_entry(first)
        assert second.turn.is_set()
        assert list(tb._transcription_queue) == [second]

    asyncio.run(scenario())


def test_transcription_slot_cancelled_while_waiting_removes_entry(monkeypatch):
    """Cancelling the handler while it waits for its FIFO turn must remove itself and not block later ones."""

    class _StatusMessage:
        async def edit_text(self, text):
            pass

    async def scenario():
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_active_transcription_name", None)
        first, _ = tb._enqueue_transcription("first.m4a")
        second, _ = tb._enqueue_transcription("second.m4a")

        async def queued_job():
            async with tb._transcription_slot(
                tb._TranscriptionStatus(_StatusMessage(), "second.m4a"), second
            ):
                raise AssertionError("取消後不得進入轉錄")

        task = asyncio.create_task(queued_job())
        await asyncio.sleep(0)
        task.cancel()
        import pytest

        with pytest.raises(asyncio.CancelledError):
            await task
        assert list(tb._transcription_queue) == [first]
        tb._finish_queue_entry(first)
        assert not tb._transcription_queue
        assert not tb._transcribe_lock.locked()

    asyncio.run(scenario())


def test_process_audio_splits_processing_time_from_queue_wait(monkeypatch):
    """Processing time counts from this file's turn; queueing counts only the wait for the transcription lock after the file is ready, not the download."""
    from src.transcriber import TranscriptResult

    class _File:
        file_path = None

        async def download_to_drive(self, path):
            with open(path, "wb") as f:
                f.write(b"audio")

    class _Bot:
        # **kwargs: production code passes PTB parameters such as read_timeout, and the
        # fake must accept them all
        async def get_file(self, file_id, **kwargs):
            # Regression guard for the large-file download timeout fix: this test must fail
            # if read_timeout is removed
            assert kwargs.get("read_timeout") == 180
            return _File()

    class _Message:
        def __init__(self):
            self.sent = _FakeSentMessage()
            self.documents = []
            self.replies = []

        async def reply_text(self, text, **kwargs):
            self.replies.append(text)
            return self.sent

        async def reply_document(self, document, filename, caption):
            _check_telegram_html(caption)
            document.read()
            self.documents.append(filename)

    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    async def scenario():
        clock = [100.0]
        monkeypatch.setattr(tb, "monotonic", lambda: clock[0])
        monkeypatch.setattr(tb, "_model", _RemoteModel())
        monkeypatch.setattr(tb, "_config", AppConfig())
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_queue_notice_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_active_transcription_name", None)
        monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)
        monkeypatch.setattr(tb, "_probe_duration_sec", lambda path: 12.0)
        monkeypatch.setattr(
            tb,
            "transcribe_file",
            lambda *args, **kwargs: (
                clock.__setitem__(0, 225.4)
                or TranscriptResult(
                    text="逐字稿",
                    language="zh",
                    formatted_text="[Speaker 1] [00:00 - 00:05]  逐字稿",
                )
            ),
        )

        original_download = _File.download_to_drive
        downloaded = asyncio.Event()

        async def download_then_advance(self, path):
            await original_download(self, path)
            clock[0] = 150.0
            downloaded.set()

        monkeypatch.setattr(_File, "download_to_drive", download_then_advance)

        update = SimpleNamespace(
            message=_Message(),
            effective_user=_fake_user(),
        )
        context = SimpleNamespace(bot=_Bot())
        first_entry, _ = tb._enqueue_transcription("first.m4a")
        await tb._transcribe_lock.acquire()  # simulates first_entry being transcribed
        process_task = asyncio.create_task(
            tb._process_audio(
                update,
                context,
                file_id="file-id",
                file_name="meeting.m4a",
                file_size=5,
            )
        )
        # Wait for the download to finish (with a real timeout: a regression such as an
        # interface mismatch would keep the download from ever happening, and this must
        # fail clearly rather than spin at 100% CPU forever)
        await asyncio.wait_for(downloaded.wait(), timeout=5)

        assert "前面還有 1 件" in update.message.replies[0]
        clock[0] = 200.0  # its turn comes after 50 seconds of queueing
        tb._transcribe_lock.release()
        tb._finish_queue_entry(first_entry)
        await process_task

        assert update.message.documents == ["meeting_逐字稿.txt"]
        assert update.message.sent.edits[0].startswith("<b>轉錄中</b>　meeting.m4a")
        # Processing time counts from its turn (200 → 225.4); queueing counts only from
        # download done to its turn (150 → 200), not the download (100 → 150)
        assert "處理時間：25 秒" in update.message.sent.edits[-1].splitlines()
        assert "排隊：50 秒" in update.message.sent.edits[-1]
        # The character count covers only the recognized text, not timestamps / speaker labels
        assert "字數：3 字" in update.message.sent.edits[-1]
        assert not tb._transcription_queue

    asyncio.run(scenario())


def test_cancelled_handler_keeps_gpu_slot_until_worker_finishes(monkeypatch):
    """to_thread cannot be cancelled; even when the handler is cancelled repeatedly, it must wait for the worker to finish before handing over."""
    from src.transcriber import TranscriptResult

    class _StatusMessage:
        async def edit_text(self, text):
            pass

    async def scenario():
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_active_transcription_name", None)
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

        first_entry, _ = tb._enqueue_transcription("first.m4a")

        async def first_job():
            async with tb._transcription_slot(
                tb._TranscriptionStatus(_StatusMessage(), "first.m4a"), first_entry
            ):
                await tb._run_transcription_worker("first.m4a")

        second_entry = None

        async def second_job():
            async with tb._transcription_slot(
                tb._TranscriptionStatus(_StatusMessage(), "second.m4a"), second_entry
            ):
                order.append("second-entered")
                second_entered.set()

        first = asyncio.create_task(first_job())
        await worker_started.wait()
        first.cancel()
        await asyncio.sleep(0)
        first.cancel()  # simulates shutdown's repeated cancellation

        second_entry, _ = tb._enqueue_transcription("second.m4a")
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
        assert not tb._transcription_queue
        assert tb._active_transcription_name is None
        assert not tb._transcribe_lock.locked()

    asyncio.run(scenario())


def test_transcription_worker_error_propagates_without_leaking_task(monkeypatch):
    """When not cancelled, the worker's original error must propagate normally, not be swallowed by the shield."""
    import pytest

    async def failing_to_thread(func, *args, **kwargs):
        raise RuntimeError("model failed")

    async def scenario():
        monkeypatch.setattr(tb.asyncio, "to_thread", failing_to_thread)
        with pytest.raises(RuntimeError, match="model failed"):
            await tb._run_transcription_worker("broken.m4a")

    asyncio.run(scenario())


def test_cancelled_handler_logs_late_worker_error(monkeypatch):
    """When the worker fails after the handler is cancelled, the model error must still be logged for diagnosis."""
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
        assert "ended with an error" in logger.errors[0][0]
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


def test_probe_duration_does_not_fetch_the_url_in_a_playlist(playlist_probe_samples):
    """A DASH manifest named .mp3 has no known length and its URL is not requested; real audio is measured by content."""
    paths, requests = playlist_probe_samples

    assert tb._probe_duration_sec(paths["a.mp3"]) is None
    assert requests == []
    assert tb._probe_duration_sec(paths["b.mp3"]) == pytest.approx(3.0, abs=0.1)
    assert tb._probe_duration_sec(paths["target.m4a"]) == pytest.approx(5.0, abs=0.1)


def test_cmd_status_shows_active_file_and_waiting_count(monkeypatch):
    """While transcribing, show the current file name and count only the other entries as waiting."""
    from src.modal_remote import RemoteGpuStatus

    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    async def scenario():
        queue = tb.deque()
        for name in ("active.m4a", "next.mp3", "last.wav"):
            queue.append(tb._QueuedTranscription(name))

        monkeypatch.setattr(tb, "_config", AppConfig())
        monkeypatch.setattr(tb, "_model", _GpuStatusModel(RemoteGpuStatus("starting")))
        monkeypatch.setattr(tb, "_transcription_queue", queue)
        monkeypatch.setattr(tb, "_active_transcription_name", "active.m4a")
        monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)

        update = _fake_update()
        await tb.cmd_status(update, None)
        text = update.message.replies[-1]
        assert "轉錄中" in text
        assert "轉錄中：active.m4a" in text
        assert "排隊：2 件" in text
        assert "GPU：啟動中" in text

    asyncio.run(scenario())


def test_cmd_status_shows_head_file_during_download(monkeypatch):
    """While the queue head is still downloading / being checked, show the preparing file's name instead of wrongly reporting idle."""
    from src.modal_remote import RemoteGpuStatus

    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    async def scenario():
        queue = tb.deque(
            [
                tb._QueuedTranscription("downloading.m4a"),
                tb._QueuedTranscription("queued.mp3"),
            ]
        )
        monkeypatch.setattr(tb, "_config", AppConfig())
        monkeypatch.setattr(tb, "_model", _GpuStatusModel(RemoteGpuStatus("starting")))
        monkeypatch.setattr(tb, "_transcription_queue", queue)
        monkeypatch.setattr(tb, "_active_transcription_name", None)
        monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)

        update = _fake_update()
        await tb.cmd_status(update, None)
        text = update.message.replies[-1]
        assert "準備中" in text
        assert "準備中：downloading.m4a" in text
        assert "排隊：1 件" in text

    asyncio.run(scenario())


def test_duration_limit_message_rejects_overlong():
    """A 5-hour file must be blocked, with the actual length and the limit in the message."""
    from src.config import AppConfig
    import src.telegram_bot as tb

    msg = tb._duration_limit_message("voice.ogg", 18120.0, AppConfig())
    assert msg == (
        "⚠️ <b>音檔太長</b>　voice.ogg\n長度 5 小時 2 分，上限 4 小時。\n"
        "請切成較短的檔案分次上傳，或在主機上用 CLI 處理。"
    )


def test_duration_limit_message_passes_normal_and_unknown():
    """1 hour passes; an unknown length (None) passes too."""
    from src.config import AppConfig
    import src.telegram_bot as tb

    config = AppConfig()
    assert tb._duration_limit_message("a", 3600.0, config) is None
    assert tb._duration_limit_message("a", None, config) is None
    assert tb._duration_limit_message("a", 14400.0, config) is None  # exactly at the limit


def test_duration_limit_message_respects_config(monkeypatch):
    from src.config import AppConfig
    import src.telegram_bot as tb

    config = AppConfig(max_audio_duration_sec=60.0)
    assert tb._duration_limit_message("a", 61.0, config) is not None
    assert tb._duration_limit_message("a", 59.0, config) is None


def test_handlers_ignore_updates_without_message_or_user():
    """Non-private-message updates such as channel_post (message/effective_user is None) must not raise."""
    import src.telegram_bot as tb

    class _Upd:
        message = None
        effective_user = None

    for handler in (tb.handle_voice, tb.handle_audio, tb.handle_document, tb.handle_video):
        asyncio.run(handler(_Upd(), None))  # must not raise AttributeError


def test_process_audio_reports_error_when_processing_msg_fails(monkeypatch):
    """When the receipt notice fails, report the error and leave no queue entry blocking later ones."""
    import src.telegram_bot as tb
    from src.config import AppConfig

    monkeypatch.setattr(tb, "_model", object())
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_queue_notice_lock", asyncio.Lock())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque())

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
        language_code = None

    class _Upd:
        message = _Msg()
        effective_user = _User()

    upd = _Upd()
    asyncio.run(tb._process_audio(upd, None, "fid"))  # must not raise
    assert any("❌" in r for r in upd.message.replies)
    assert not tb._transcription_queue


def test_create_bot_registers_global_error_handler(monkeypatch):
    """create_bot must register a global error handler so uncaught exceptions reach our own log."""
    import src.telegram_bot as tb
    from src.config import AppConfig

    monkeypatch.setattr(tb, "cleanup_stale_temp_files", lambda **k: None)
    monkeypatch.setattr(
        tb,
        "_transcription_queue",
        tb.deque([tb._QueuedTranscription("stale.m4a")]),
    )
    monkeypatch.setattr(tb, "_active_transcription_name", "stale.m4a")
    app = tb.create_bot(model=object(), config=AppConfig(telegram_bot_token="123:abc"))
    assert len(app.error_handlers) >= 1
    assert not tb._transcription_queue
    assert tb._active_transcription_name is None


# =====================================================
# Remote engine (Modal): progress display, mutually exclusive end messages, shutdown cancel, daily sweep
# =====================================================

class _DocMessage(_FakeMessage):
    """Stand-in for the user's message that can receive the transcript file."""

    def __init__(self):
        super().__init__()
        self.documents = []

    async def reply_document(self, document, filename, caption=None):
        _check_telegram_html(caption)
        _shown.extend([filename, caption])
        self.documents.append(filename)
        self.captions = getattr(self, "captions", []) + [caption]


class _RemoteModel:
    """A fake remote engine with transcribe_remote (the bot only checks this attribute to tell whether it is remote)."""

    def transcribe_remote(self, file_path, cancel_event=None, on_progress=None):
        raise AssertionError("bot 經 transcribe_file 分派，不直接呼叫")


def _local_config(tmp_path, **kwargs):
    """Self-hosted local mode with the fake token; the shared directory is tmp_path."""
    return AppConfig(
        telegram_bot_token=_TOKEN, telegram_local_dir=str(tmp_path),
        telegram_api_base_url="http://localhost:8081", **kwargs,
    )


def _fake_extract(tmp_path, seen=None):
    """A fake extract_audio_track: writes tmp_path/asr_track_x/<source name> and records the source."""

    def extract(src):
        if seen is not None:
            seen.append(src)
        out_dir = tmp_path / "asr_track_x"
        out_dir.mkdir(exist_ok=True)
        out = out_dir / os.path.basename(src)
        out.write_bytes(b"track")
        return str(out)

    return extract


def _run_audio(
    monkeypatch, model, fake_transcribe, after=None, message=None, config=None,
    file_name="a.m4a", probe=True, tmp_path=None, local_path=None, video=False, extract=None,
    download=None, user=None,
):
    """
    Run _process_audio once on a real worker thread and return the stand-in user message.

    local_path (e.g. "music/file_3.m4a", needs tmp_path): self-hosted local mode, the
    file is written to tmp_path/<token>/<local_path> and getFile returns its container path.
    video: process it as a video; extract replaces extract_audio_track (default
    _fake_extract, needs tmp_path). download replaces the HTTP download (async, gets the path).
    user: who sends the file (default _fake_user(): user 42, no language code).
    """
    if video and extract is None:
        extract = _fake_extract(tmp_path)
    container_path = None
    if local_path:
        config = config or _local_config(tmp_path)
        shared = tmp_path / _TOKEN / local_path
        shared.parent.mkdir(parents=True, exist_ok=True)
        shared.write_bytes(b"media")
        container_path = f"/var/lib/telegram-bot-api/{_TOKEN}/{local_path}"

    class _File:
        file_path = container_path

        async def download_to_drive(self, path):
            if download is not None:
                return await download(path)
            with open(path, "wb") as f:
                f.write(b"audio")

    class _Bot:
        async def get_file(self, file_id, **kwargs):
            return _File()

    async def scenario():
        monkeypatch.setattr(tb, "_model", model)
        monkeypatch.setattr(tb, "_config", config or AppConfig())
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_queue_notice_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        if probe:
            monkeypatch.setattr(tb, "_probe_duration_sec", lambda path: 5.0)
        monkeypatch.setattr(tb, "transcribe_file", fake_transcribe)
        if extract is not None:
            monkeypatch.setattr(tb, "extract_audio_track", extract)
        update = SimpleNamespace(
            message=message or _DocMessage(),
            effective_user=user or _fake_user(),
        )
        await tb._process_audio(
            update, SimpleNamespace(bot=_Bot()), file_id="f", file_name=file_name, file_size=5,
            video=video,
        )
        if after is not None:
            await after()
        return update.message

    return asyncio.run(scenario())


def _send_stage(on_progress, text, **kwargs):
    """Send a stage from the worker thread and wait for the edit the bot schedules to finish (no timing)."""
    future = on_progress(text, **kwargs)
    if future is not None:
        future.result(timeout=5)


def test_progress_callback_is_always_passed(monkeypatch):
    from src.transcriber import TranscriptResult

    received = {}

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        received["on_progress"] = on_progress
        return TranscriptResult(text="你好", formatted_text="你好", language="zh")

    message = _run_audio(monkeypatch, object(), fake_transcribe)  # no transcribe_remote

    assert received["on_progress"] is not None
    assert message.documents == ["a_逐字稿.txt"]


def test_remote_engine_shows_each_new_stage_once(monkeypatch):
    from src.transcriber import TranscriptResult

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        for stage in ("人聲分離", "人聲分離", "語音辨識 第 1／2 段"):
            _send_stage(on_progress, stage)
        return TranscriptResult(text="你好", formatted_text="你好", language="zh")

    message = _run_audio(monkeypatch, _RemoteModel(), fake_transcribe)

    edits = message.sent[0].edits
    separation = [e for e in edits if "→ 人聲分離" in e]
    window = [e for e in edits if "→ 語音辨識" in e]
    assert len(separation) == 1 and len(window) == 1
    assert separation[0].startswith("<b>轉錄中</b>　a.m4a")
    assert window[0].startswith("<b>轉錄中</b>　a.m4a")
    assert "✓ 人聲分離" in window[0] and "1／2" in window[0]


def test_progress_callback_accepts_the_clients_run_keyword(monkeypatch):
    from src.transcriber import TranscriptResult

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        # The remote client reports container stages as on_progress(text, run=...)
        _send_stage(on_progress, "人聲分離", run="r1")
        _send_stage(on_progress, "語音辨識 第 1／2 段", run="r1")
        return TranscriptResult(text="你好", formatted_text="你好", language="zh")

    message = _run_audio(monkeypatch, _RemoteModel(), fake_transcribe)

    edits = message.sent[0].edits
    assert any("→ 人聲分離" in e for e in edits)
    assert any("✓ 人聲分離" in e and "→ 語音辨識" in e for e in edits)


def test_remote_engine_shows_a_repeated_stage_again_after_a_new_run(monkeypatch):
    from src.transcriber import TranscriptResult

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        for stage, run in (("人聲分離", "r1"), ("人聲分離", "r1"), ("人聲分離", "r2")):
            _send_stage(on_progress, stage, run=run)
        return TranscriptResult(text="你好", formatted_text="你好", language="zh")

    message = _run_audio(monkeypatch, _RemoteModel(), fake_transcribe)

    # Once for r1 (its repeat is dropped) and once more for r2's first stage
    assert len([e for e in message.sent[0].edits if "→ 人聲分離" in e]) == 2


def _steps_after_polls(monkeypatch, polls):
    """
    Run (seconds, report) pairs through the real client reporter into the bot's step
    list: a string is a client-side stage, a dict a polled container progress entry.
    """
    import logging

    from src.modal_remote import _StageReporter

    clock = [0.0]
    monkeypatch.setattr(tb, "monotonic", lambda: clock[0])

    async def scenario():
        message = _FakeSentMessage()
        status = tb._TranscriptionStatus(message, "a.m4a")
        await status.begin(enable_vocal_separation=True)
        on_progress = tb._remote_progress_callback(status)
        futures = []
        report = _StageReporter(
            lambda *args, **kwargs: futures.append(on_progress(*args, **kwargs)),
            logging.getLogger("test"),
        )
        for at, polled in polls:
            clock[0] = at
            if isinstance(polled, str):
                report(polled)
            else:
                report(polled["stage"], run=polled["run"])
            for future in filter(None, futures):
                await asyncio.wrap_future(future)
            futures.clear()
        return message.edits[-1].splitlines()

    return asyncio.run(scenario())


def _item(run, stage):
    return {"run": run, "stage": stage}


def test_rerun_after_a_crash_during_conversion_times_the_new_conversion(monkeypatch):
    # The rerun's first stage is the same text as the last one the bot saw
    lines = _steps_after_polls(monkeypatch, [
        (0, _item("r1", "轉檔")),
        (100, _item("r2", "轉檔")),
        (130, _item("r2", "人聲分離")),
        (140, _item("r2", "語音辨識 第 1／9 段")),
    ])
    assert "✓ 轉檔　0:30" in lines
    assert "✓ 人聲分離　0:10" in lines


def test_rerun_whose_conversion_was_missed_drops_the_old_times(monkeypatch):
    # Crashed during 人聲分離; the polls missed the rerun's short 轉檔
    lines = _steps_after_polls(monkeypatch, [
        (0, _item("r1", "轉檔")),
        (12, _item("r1", "人聲分離")),
        (130, _item("r2", "人聲分離")),
        (140, _item("r2", "語音辨識 第 1／9 段")),
    ])
    assert "✓ 轉檔" in lines  # nothing from the first run's 轉檔
    assert "✓ 人聲分離　0:10" in lines


def test_rerun_after_the_first_run_missed_conversion(monkeypatch):
    lines = _steps_after_polls(monkeypatch, [
        (0, "上傳中（5.00 MB）"),
        (1, "等待 GPU 啟動"),
        (12, _item("r1", "人聲分離")),
        (40, _item("r1", "語音辨識 第 1／9 段")),
        (100, _item("r2", "轉檔")),
        (130, _item("r2", "人聲分離")),
        (140, _item("r2", "語音辨識")),
    ])
    assert lines[-5:] == [
        "✓ 上傳 5.00 MB　0:01", "✓ 啟動 GPU　0:11", "✓ 轉檔　0:30", "✓ 人聲分離　0:10",
        "→ 語音辨識",
    ]


class _GatedMessage:
    """Processing-message stand-in: edits containing gated_text finish only after the gate opens."""

    def __init__(self, gate, gated_text):
        self.gate, self.gated_text = gate, gated_text
        self.edits = []

    async def edit_text(self, text):
        if self.gated_text in text:
            await self.gate.wait()
        self.edits.append(text)
        return self


def test_end_message_waits_for_in_flight_stage_edit_and_blocks_later_ones():
    async def scenario():
        gate = asyncio.Event()
        message = _GatedMessage(gate, "→ 人聲分離")
        status = tb._TranscriptionStatus(message, "a.m4a")
        await status.begin(enable_vocal_separation=True)

        in_flight = asyncio.create_task(status.stage("人聲分離"))
        await asyncio.sleep(0)  # the stage edit has the lock and is stuck at the gate
        ending = asyncio.create_task(status.finish("✅ 轉錄完成"))
        await asyncio.sleep(0)
        gate.set()
        await asyncio.gather(in_flight, ending)
        await status.stage("語音辨識 第 2／2 段")  # a stage that arrives after the end

        assert message.edits[-1] == "✅ 轉錄完成"
        assert not any("2／2" in e for e in message.edits)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "ending, expected",
    [
        ("result", "<b>轉錄完成</b>"),
        ("cancelled", "<b>已取消</b>"),
        ("error", "<b>轉錄失敗</b>"),
        ("empty", "<b>沒有偵測到語音</b>"),
    ],
)
def test_late_stage_never_overwrites_any_end_message(monkeypatch, ending, expected):
    from src.transcriber import TranscriptionCancelled, TranscriptResult

    captured = {}

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        captured["on_progress"] = on_progress
        _send_stage(on_progress, "人聲分離")
        if ending == "cancelled":
            raise TranscriptionCancelled("stop")
        if ending == "error":
            raise RuntimeError("遠端轉錄失敗：boom")
        if ending == "empty":
            return TranscriptResult()
        return TranscriptResult(text="你好", formatted_text="你好", language="zh")

    async def late_stage():
        future = captured["on_progress"]("語音辨識 第 2／2 段")
        await asyncio.wrap_future(future)

    message = _run_audio(monkeypatch, _RemoteModel(), fake_transcribe, after=late_stage)

    edits = message.sent[0].edits
    assert expected in edits[-1]
    assert not any("2／2" in e for e in edits)


class _FlakyStageMessage(_FakeSentMessage):
    """Processing-message stand-in: stage edits always fail (a transient Telegram error); other edits work."""

    async def edit_text(self, text):
        if "→ 人聲分離" in text:
            raise RuntimeError("telegram 429")
        return await super().edit_text(text)


class _FlakyDocMessage(_DocMessage):
    async def reply_text(self, text, reply_markup=None):
        self.replies.append(text)
        sent = _FlakyStageMessage()
        self.sent.append(sent)
        return sent


def test_failed_stage_edit_still_delivers_transcript(monkeypatch):
    from src.transcriber import TranscriptResult

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        _send_stage(on_progress, "人聲分離")
        return TranscriptResult(text="你好", formatted_text="你好", language="zh")

    message = _run_audio(
        monkeypatch, _RemoteModel(), fake_transcribe, message=_FlakyDocMessage()
    )

    assert message.documents == ["a_逐字稿.txt"]


@pytest.mark.parametrize("engine", ["modal", "local"])
def test_engine_display_name_and_completion_tag(monkeypatch, engine):
    from src.transcriber import TranscriptResult

    assert tb._engine_display(engine) == "MOSS"

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        return TranscriptResult(text="你好", formatted_text="你好", language="zh")

    model = _RemoteModel() if engine == "modal" else object()
    message = _run_audio(
        monkeypatch, model, fake_transcribe, config=AppConfig(asr_engine=engine),
        file_name="local.m4a",
    )

    done = message.sent[0].edits[-1]
    assert "模型：MOSS" in done and "local.m4a" in done  # the user's file name stays as it is
    fixed_text = done.replace("local.m4a", "")
    assert not any(term in fixed_text for term in ("Modal", "雲端", "local"))


def test_static_texts_have_no_internal_terms():
    from src.modal_remote import RemoteGpuStatus

    def failing_query():
        raise RuntimeError("boom")

    gpu_texts = [
        tb._remote_gpu_status_text(query)
        for query in (
            lambda: RemoteGpuStatus("starting"),
            lambda: RemoteGpuStatus("idle", containers=1),
            lambda: RemoteGpuStatus("idle", containers=0),
            failing_query,
        )
    ]
    texts = [tt.START_TEXT["zh"], tt.HELP_TEXT["zh"], *(desc for _, desc in tt.BOT_COMMANDS["zh"])]
    texts += tt.progress_plan(True) + tt.progress_plan(True, "local") + gpu_texts
    texts.append(tt.no_audio_track("x.mov").replace("x.mov", ""))

    for text in texts:
        for term in ("Modal", "雲端", "視窗", "modal", "local"):
            assert term not in text, (term, text)


def test_shutdown_sets_cancel_flag_before_waiting_for_worker(monkeypatch):
    import threading

    from src.transcriber import TranscriptResult

    started = threading.Event()
    observed = {}

    def fake_transcribe(model, path, config, cancel_event=None):
        started.set()
        observed["flag_seen"] = cancel_event.wait(timeout=1)
        return TranscriptResult()

    monkeypatch.setattr(tb, "_model", object())
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "transcribe_file", fake_transcribe)
    cancel_event = threading.Event()

    async def scenario():
        task = asyncio.create_task(tb._run_transcription_worker("x.wav", cancel_event))
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert cancel_event.is_set()
    assert observed["flag_seen"] is True


class _UploadsBackend:
    """Implements only the ModalBackend interface the sweep uses."""

    def __init__(self):
        self.listing = []
        self.removed = []

    def verify_deployed(self):
        pass

    def list_uploads(self):
        return list(self.listing)

    def remove_upload(self, path):
        self.removed.append(path)


def test_daily_cleanup_also_sweeps_remote_uploads(monkeypatch):
    from src.modal_remote import RemoteTranscriber

    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test")
    now, hour = 1_800_000_000.0, 3600.0
    backend = _UploadsBackend()
    engine = RemoteTranscriber(
        AppConfig(asr_engine="modal"), backend=backend, wall_clock=lambda: now
    )
    backend.listing = [("old-job", now - 25 * hour), ("new-job", now - 1 * hour)]
    local_sweeps = []
    monkeypatch.setattr(tb, "_model", engine)
    monkeypatch.setattr(tb, "cleanup_stale_temp_files", lambda hours: local_sweeps.append(hours))

    tb._daily_cleanup_once()

    assert local_sweeps == [24.0]
    assert backend.removed == ["old-job"]


def test_daily_cleanup_survives_remote_sweep_failure(monkeypatch):
    class _Broken:
        def cleanup_stale_uploads(self, max_age_hours):
            raise RuntimeError("modal down")

    monkeypatch.setattr(tb, "_model", _Broken())
    monkeypatch.setattr(tb, "cleanup_stale_temp_files", lambda hours: None)

    tb._daily_cleanup_once()


def test_application_stop_cancels_every_job_before_waiting_for_handlers(monkeypatch):
    """PTB's stop() waits for running handlers to end on their own (no cancel); cancelling must come before that."""
    from telegram.ext import Application

    monkeypatch.setattr(tb, "cleanup_stale_temp_files", lambda **k: None)
    app = tb.create_bot(model=object(), config=AppConfig(telegram_bot_token="123:abc"))
    running = tb._QueuedTranscription(display_name="running.m4a")
    waiting = tb._QueuedTranscription(display_name="waiting.m4a")
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([running, waiting]))
    seen = {}

    async def framework_stop(self):
        seen["flags_when_waiting"] = (running.cancel_event.is_set(), waiting.cancel_event.is_set())

    monkeypatch.setattr(Application, "stop", framework_stop)

    asyncio.run(app.stop())

    assert seen["flags_when_waiting"] == (True, True)


def test_audio_arriving_after_shutdown_began_is_cancelled(monkeypatch):
    """During shutdown the framework still handles messages already in update_queue; those new jobs must be marked cancelled at once."""
    from telegram.ext import Application

    monkeypatch.setattr(tb, "cleanup_stale_temp_files", lambda **k: None)
    app = tb.create_bot(model=object(), config=AppConfig(telegram_bot_token="123:abc"))
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
    seen = {}

    async def framework_stop(self):
        entry, _ = tb._enqueue_transcription("late.m4a")  # audio dispatched in the middle of shutdown
        seen["late_cancelled"] = entry.cancel_event.is_set()

    monkeypatch.setattr(Application, "stop", framework_stop)

    asyncio.run(app.stop())

    assert seen["late_cancelled"] is True


# --- Batch 8: remote GPU line in /status ---


class _GpuStatusModel:
    """A fake remote model with remote_gpu_status; returns a fixed status or raises the given exception."""

    active_job_id = None

    def __init__(self, status=None, error=None):
        self._status, self._error = status, error

    def remote_gpu_status(self, job_id):
        if self._error is not None:
            raise self._error
        return self._status


def _status_reply(monkeypatch, model, engine="modal", queue=(), active=None, language_code=None):
    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(tb, "_config", AppConfig(asr_engine=engine))
    monkeypatch.setattr(tb, "_model", model)
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque(tb._QueuedTranscription(n) for n in queue))
    monkeypatch.setattr(tb, "_active_transcription_name", active)
    monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)
    update = _fake_update(language_code=language_code)
    asyncio.run(tb.cmd_status(update, None))
    return update.message.replies[-1]


def _spy_local_hardware(monkeypatch):
    """Record any read of the bot host's own GPU or RAM."""
    import src.gpu_status as gpu_status

    reads = []
    fakes = {
        "query_nvidia_smi": lambda *a, **k: reads.append("nvidia-smi") or "LOCAL, 1, 2, 3, 4",
        "read_meminfo_mb": lambda *a, **k: reads.append("meminfo") or (1, 2),
    }
    for name, fake in fakes.items():
        monkeypatch.setattr(gpu_status, name, fake)
        monkeypatch.setattr(tb, name, fake, raising=False)
    return reads


def test_cmd_status_never_reads_local_hardware(monkeypatch):
    from src.modal_remote import RemoteGpuStatus

    reads = _spy_local_hardware(monkeypatch)

    _status_reply(monkeypatch, _GpuStatusModel(RemoteGpuStatus("idle", containers=0)))

    assert reads == []


def test_cmd_status_shows_remote_gpu_snapshot_with_age(monkeypatch):
    from src.modal_remote import RemoteGpuStatus

    status = RemoteGpuStatus(
        "snapshot", csv_row="NVIDIA L40S, 2048, 46068, 37, 41", age_sec=12, ram_used_mb=6144
    )
    text = _status_reply(monkeypatch, _GpuStatusModel(status))

    assert text.splitlines()[:3] == ["<b>目前狀態</b>", "", "模型：MOSS"]
    assert "GPU：NVIDIA L40S（12 秒前更新）" in text
    assert "2.0 / 45.0 GB" in text and "37%" in text and "41°C" in text
    # The RAM also belongs to the machine running this audio (16 GB container), not the bot host
    assert text.splitlines()[-1] == "RAM：6.0 / 16.0 GB（38%）"
    assert "本機" not in text
    assert "雲端" not in text and "Modal" not in text and "視窗" not in text


def test_cmd_status_remote_snapshot_without_ram_has_no_ram_line(monkeypatch):
    from src.modal_remote import RemoteGpuStatus

    status = RemoteGpuStatus("snapshot", csv_row="NVIDIA L40S, 2048, 46068, 37, 41", age_sec=3)
    text = _status_reply(monkeypatch, _GpuStatusModel(status))

    assert "GPU：NVIDIA L40S（3 秒前更新）" in text.splitlines()
    assert "\nRAM：" not in text


@pytest.mark.parametrize(
    "kind, containers, expected",
    [
        ("starting", None, "GPU：啟動中"),
        ("idle", 1, "GPU：閒置中（滿 2 分鐘自動關機）"),
        ("idle", 0, "GPU：未開機（不計費）"),
    ],
)
def test_cmd_status_remote_gpu_fixed_texts(monkeypatch, kind, containers, expected):
    from src.modal_remote import RemoteGpuStatus

    text = _status_reply(monkeypatch, _GpuStatusModel(RemoteGpuStatus(kind, containers=containers)))

    assert expected in text.splitlines()
    assert "\nRAM：" not in text  # no computer is running this audio, so there is no RAM to show


def test_cmd_status_remote_gpu_query_failure_still_replies(monkeypatch):
    text = _status_reply(monkeypatch, _GpuStatusModel(error=ConnectionError("down")))

    assert "GPU：狀態查詢失敗（ConnectionError）" in text
    assert "\nRAM：" not in text


def test_cmd_status_preparing_with_no_other_files_has_no_step_line(monkeypatch):
    from src.modal_remote import RemoteGpuStatus

    text = _status_reply(monkeypatch, _GpuStatusModel(RemoteGpuStatus("starting")), queue=["voice.ogg"])

    assert "準備中：voice.ogg" in text and "排隊：沒有其他檔案" in text
    assert "步驟：" not in text


# --- Local engine: /status shows this machine ---

_RTX_4060 = "NVIDIA GeForce RTX 4060, 2100, 8188, 3, 45"
_RTX_3060 = "NVIDIA GeForce RTX 3060, 512, 12288, 0, 40"


def _local_hardware(monkeypatch, gpu=_RTX_4060, ram=(3072, 7168)):
    """Stand-ins for this machine's nvidia-smi query and /proc/meminfo read; an exception is raised."""
    import src.gpu_status as gpu_status

    def answer(value):
        def fake(*args, **kwargs):
            if isinstance(value, Exception):
                raise value
            return value

        return fake

    for name, value in (("query_nvidia_smi", gpu), ("read_meminfo_mb", ram)):
        monkeypatch.setattr(gpu_status, name, answer(value))
        monkeypatch.setattr(tb, name, answer(value), raising=False)


def test_cmd_status_local_idle_shows_this_machines_gpu_and_ram(monkeypatch):
    _local_hardware(monkeypatch)

    # Like the real MOSS engine, the model has neither active_job_id nor remote_gpu_status
    text = _status_reply(monkeypatch, object(), engine="local")

    assert text.splitlines() == [
        "<b>目前狀態</b>",
        "",
        "模型：MOSS",
        "閒置中",
        "",
        "GPU：NVIDIA GeForce RTX 4060",
        "VRAM：2.1 / 8.0 GB（26%）",
        "使用率：3%｜溫度：45°C",
        "RAM：3.0 / 7.0 GB（43%）",
    ]
    for term in ("秒前更新", "啟動中", "自動關機", "未開機", "不計費", "Modal", "雲端", "視窗", "local"):
        assert term not in text


def test_cmd_status_local_while_transcribing_lists_every_card(monkeypatch):
    _local_hardware(monkeypatch, gpu=f"{_RTX_4060}\n{_RTX_3060}")
    remote_queries = []

    class _Model:
        active_job_id = "job-1"

        def remote_gpu_status(self, job_id):
            remote_queries.append(job_id)

    text = _status_reply(monkeypatch, _Model(), engine="local", queue=["a.ogg"], active="a.ogg")

    lines = text.splitlines()
    assert "轉錄中：a.ogg" in lines
    gpu_block = lines[lines.index("GPU：NVIDIA GeForce RTX 4060"):]
    assert gpu_block[3] == "GPU：NVIDIA GeForce RTX 3060"
    assert gpu_block[6:] == ["RAM：3.0 / 7.0 GB（43%）"]
    assert remote_queries == []


def test_cmd_status_local_gpu_query_failure_still_replies_with_ram(monkeypatch):
    _local_hardware(monkeypatch, gpu=FileNotFoundError("nvidia-smi"))

    text = _status_reply(monkeypatch, object(), engine="local")

    assert text.splitlines()[-2:] == [
        "GPU：狀態查詢失敗（FileNotFoundError）",
        "RAM：3.0 / 7.0 GB（43%）",
    ]


def test_cmd_status_local_ram_read_failure_leaves_out_the_ram_line(monkeypatch):
    _local_hardware(monkeypatch, ram=OSError("no /proc"))

    text = _status_reply(monkeypatch, object(), engine="local")

    assert "GPU：NVIDIA GeForce RTX 4060" in text.splitlines()
    assert "\nRAM：" not in text


def test_local_engine_progress_message_has_no_upload_or_gpu_start(monkeypatch):
    from src.transcriber import TranscriptResult

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        for stage in ("轉檔", "語音辨識 第 1／3 段"):
            _send_stage(on_progress, stage)
        return TranscriptResult(text="你好", formatted_text="你好", language="zh")

    message = _run_audio(
        monkeypatch, object(), fake_transcribe,
        config=AppConfig(asr_engine="local", enable_vocal_separation=False),
    )

    edits = message.sent[0].edits
    progress = [e for e in edits if e.startswith("<b>轉錄中</b>")]
    assert len(progress) == 3  # the list laid out at the start, then one edit per stage
    assert not any("上傳" in e or "啟動 GPU" in e for e in edits)
    assert progress[-1].splitlines()[-1] == "→ 語音辨識　▱▱▱ 1／3"


def test_cmd_status_idle_has_no_queue_or_step_line(monkeypatch):
    from src.modal_remote import RemoteGpuStatus

    text = _status_reply(monkeypatch, _GpuStatusModel(RemoteGpuStatus("idle", containers=0)))

    assert "閒置中" in text
    assert "排隊" not in text and "步驟：" not in text


# --- telegram-ui-polish: layout and HTML ---


def test_create_bot_registers_no_model_handlers(monkeypatch):
    from telegram import CallbackQuery, Update, User
    from telegram.ext import CallbackQueryHandler, CommandHandler

    monkeypatch.setattr(tb, "cleanup_stale_temp_files", lambda **k: None)
    app = tb.create_bot(model=object(), config=AppConfig(telegram_bot_token="123:abc"))
    handlers = [h for group in app.handlers.values() for h in group]
    commands = set().union(*(h.commands for h in handlers if isinstance(h, CommandHandler)))
    # A button left on an old /model menu must not reach any handler
    old_button = Update(1, callback_query=CallbackQuery(
        "q", User(42, "u", False), chat_instance="c", data="model:modal"
    ))

    language_button = Update(2, callback_query=CallbackQuery(
        "q", User(42, "u", False), chat_instance="c", data="lang:en"
    ))

    assert commands == {"start", "help", "status", "stop", "language"}
    callback_handlers = [h for h in handlers if isinstance(h, CallbackQueryHandler)]
    assert not any(h.check_update(old_button) for h in callback_handlers)
    assert any(h.check_update(language_button) for h in callback_handlers)


def test_create_bot_sends_html_by_default(monkeypatch):
    # The startup sweep runs with 0 hours: without the stub it would clear the dev machine's /tmp
    monkeypatch.setattr(tb, "cleanup_stale_temp_files", lambda **k: None)
    app = tb.create_bot(model=object(), config=AppConfig(telegram_bot_token="123:abc"))
    assert app.bot.defaults.parse_mode == "HTML"


def test_completion_summary_and_caption(monkeypatch):
    from src.asr_base import ASRSegment
    from src.transcriber import TranscriptResult

    clock = [1000.0]
    monkeypatch.setattr(tb, "monotonic", lambda: clock[0])

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        clock[0] += 463
        return TranscriptResult(
            text="字" * 15826,
            formatted_text="…",
            language="zh",
            time_stamps=[
                ASRSegment(text="a", start_time=0, end_time=1, speaker="Speaker 1"),
                ASRSegment(text="b", start_time=1, end_time=2, speaker="Speaker 2"),
                ASRSegment(text="c", start_time=2, end_time=3, speaker="Speaker 1"),
            ],
        )

    monkeypatch.setattr(tb, "_probe_duration_sec", lambda path: 4158.0)
    message = _run_audio(
        monkeypatch, _RemoteModel(), fake_transcribe, config=AppConfig(asr_engine="modal"),
        probe=False,
    )

    assert message.sent[0].edits[-1] == (
        "✅ <b>轉錄完成</b>　a.m4a\n\n"
        "音檔長度：1 小時 9 分\n"
        "處理時間：7 分 43 秒\n"
        "字數：15,826 字\n"
        "語者：2 位\n"
        "模型：MOSS"
    )
    assert message.captions == ["逐字稿：a.m4a"]


def test_malicious_file_name_is_escaped_in_progress_completion_and_cancel(monkeypatch):
    from src.transcriber import TranscriptionCancelled, TranscriptResult

    evil = "a<b>&c.m4a"
    for ending in ("result", "cancelled"):
        def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
            _send_stage(on_progress, "人聲分離")
            if ending == "cancelled":
                raise TranscriptionCancelled("stop")
            return TranscriptResult(text="你好", formatted_text="你好", language="zh")

        message = _run_audio(monkeypatch, _RemoteModel(), fake_transcribe, file_name=evil)

        edits = message.sent[0].edits
        assert edits and all(evil not in e for e in edits)
        assert all("a&lt;b&gt;&amp;c.m4a" in e for e in edits[-2:])
        if ending == "result":
            assert message.captions == ["逐字稿：a&lt;b&gt;&amp;c.m4a"]


def test_stop_result_escapes_file_name(monkeypatch):
    entry = tb._QueuedTranscription(display_name="a<b>&c.m4a")
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([entry]))
    monkeypatch.setattr(tb, "_active_transcription_name", "a<b>&c.m4a")

    update = _fake_callback_update(f"stop:{tb._STOP_MENU_NONCE}:{entry.seq}")
    asyncio.run(tb.handle_stop_callback(update, _fake_context()))

    assert update.callback_query.edits[-1] == (
        "已送出停止：a&lt;b&gt;&amp;c.m4a\n轉錄中的檔案會在幾秒內停止。"
    )


def test_start_help_and_command_menu_texts(monkeypatch):
    monkeypatch.setattr(tb, "_config", AppConfig())
    start, help_ = _fake_update(), _fake_update()
    asyncio.run(tb.cmd_start(start, _fake_context()))
    asyncio.run(tb.cmd_help(help_, _fake_context()))

    assert start.message.replies == [
        "<b>嗨，我是語音轉文字機器人</b>\n\n"
        "傳語音訊息、音檔或影片給我，我會把逐字稿整理成 .txt 傳回來。\n\n"
        "<b>我會幫你</b>\n"
        "• 標註每一段的時間\n"
        "• 分出不同的說話者\n\n"
        "<b>指令</b>\n"
        "/status　目前狀態\n"
        "/stop　停止轉錄\n"
        "/help　使用說明\n"
        "/language　語言 / Language"
    ]
    assert help_.message.replies == [
        "<b>使用說明</b>\n\n"
        "<b>怎麼傳</b>\n"
        "• 按住麥克風錄音，放開就送出\n"
        "• 或用迴紋針上傳音檔或影片（m4a、mp3、wav、ogg、mov、mp4…）\n\n"
        "處理完成後，我會傳回逐字稿 .txt。\n\n"
        "<b>指令</b>\n"
        "/status\n"
        "目前檔案、排隊件數與 GPU 狀態\n\n"
        "/stop\n"
        "選擇要停止的檔案\n"
        "輸入 /stop all 全部停止\n\n"
        "/language\n"
        "切換介面語言（繁體中文、English）"
    ]
    assert tt.BOT_COMMANDS["zh"] == [
        ("start", "開始使用"),
        ("help", "使用說明"),
        ("status", "目前狀態與 GPU"),
        ("stop", "停止轉錄"),
        ("language", "語言 / Language"),
    ]


def test_cmd_status_full_layout_with_current_step(monkeypatch):
    from src.modal_remote import RemoteGpuStatus

    status_obj = tb._TranscriptionStatus(_FakeSentMessage(), "voice.ogg")

    async def scenario():
        await status_obj.begin(enable_vocal_separation=True)
        await status_obj.stage("語音辨識 第 3／8 段")

    asyncio.run(scenario())
    queue = tb.deque(tb._QueuedTranscription(display_name=n) for n in ("voice.ogg", "b", "c"))
    gpu = RemoteGpuStatus(
        "snapshot", csv_row="NVIDIA L40S, 18636, 46068, 87, 41", age_sec=12, ram_used_mb=6144
    )

    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(tb, "_config", AppConfig(asr_engine="modal"))
    monkeypatch.setattr(tb, "_model", _GpuStatusModel(gpu))
    monkeypatch.setattr(tb, "_transcription_queue", queue)
    monkeypatch.setattr(tb, "_active_transcription_name", "voice.ogg")
    monkeypatch.setattr(tb, "_active_status", status_obj)
    monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)
    update = _fake_update()
    asyncio.run(tb.cmd_status(update, None))

    assert update.message.replies[-1] == (
        "<b>目前狀態</b>\n\n"
        "模型：MOSS\n"
        "轉錄中：voice.ogg\n"
        "步驟：語音辨識 3／8\n"
        "排隊：2 件\n\n"
        "GPU：NVIDIA L40S（12 秒前更新）\n"
        "VRAM：18.2 / 45.0 GB（40%）\n"
        "使用率：87%｜溫度：41°C\n"
        "RAM：6.0 / 16.0 GB（38%）"
    )


def _status_in_slot(
    monkeypatch, stages=(), name="voice.ogg", waiting=(), language_code=None, gpu=None,
):
    """
    /status lines while `name` holds the transcription slot after reporting `stages`.

    The asker (language_code) is also the one who sent `name`; gpu is the remote GPU
    status (default: starting).
    """
    from src.modal_remote import RemoteGpuStatus

    job_lang = tb._user_lang(_fake_user(language_code=language_code))
    status_obj = tb._TranscriptionStatus(_FakeSentMessage(), name, job_lang)

    async def scenario():
        await status_obj.begin(enable_vocal_separation=True)
        for stage in stages:
            await status_obj.stage(stage)

    asyncio.run(scenario())

    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    queue = tb.deque(tb._QueuedTranscription(display_name=n) for n in (name, *waiting))
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_model", _GpuStatusModel(gpu or RemoteGpuStatus("starting")))
    monkeypatch.setattr(tb, "_transcription_queue", queue)
    monkeypatch.setattr(tb, "_active_transcription_name", name)
    monkeypatch.setattr(tb, "_active_status", status_obj)
    monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)
    update = _fake_update(language_code=language_code)
    asyncio.run(tb.cmd_status(update, None))
    return update.message.replies[-1].splitlines()


def test_cmd_status_before_any_stage_shows_preparing_step(monkeypatch):
    lines = _status_in_slot(monkeypatch)
    assert lines[2:5] == ["轉錄中：voice.ogg", "步驟：準備中", "排隊：沒有其他檔案"]


def test_cmd_status_preparing_step_in_the_slot_is_not_a_queued_file(monkeypatch):
    text = "\n".join(_status_in_slot(monkeypatch, name="a.ogg", waiting=("b.ogg",)))
    assert "轉錄中：a.ogg" in text and "步驟：準備中" in text and "排隊：1 件" in text
    assert "準備中：a.ogg" not in text


def test_cmd_status_step_line_for_each_step(monkeypatch):
    stages = ["上傳中（12.34 MB）", "等待 GPU 啟動", "轉檔", "人聲分離", "語音辨識", "語音辨識 第 3／8 段"]
    steps = ["上傳 12.34 MB", "啟動 GPU", "轉檔", "人聲分離", "語音辨識", "語音辨識 3／8"]
    for count, step in enumerate(steps, start=1):
        lines = _status_in_slot(monkeypatch, stages[:count])
        assert lines[2:4] == ["轉錄中：voice.ogg", f"步驟：{step}"]


def test_cmd_status_voice_message_upload_size(monkeypatch):
    assert _status_in_slot(monkeypatch, ["上傳中（38 KB）"])[3] == "步驟：上傳 38 KB"


def test_cmd_status_keeps_the_last_step_between_steps(monkeypatch):
    lines = _status_in_slot(monkeypatch, ["轉檔"])
    assert lines[3] == "步驟：轉檔"
    assert not any("完成" in line or "等待中" in line for line in lines)


def test_cmd_status_switch_during_gpu_query_keeps_the_queried_file(monkeypatch):
    """a.ogg finishes and b.ogg takes the slot while the GPU query for a.ogg's job is pending."""
    import threading

    from src.modal_remote import RemoteTranscriber

    entered, release = threading.Event(), threading.Event()

    class _SnapshotBackend(_UploadsBackend):
        def read_gpu_snapshot(self, job_id):
            assert job_id == "job-a"
            entered.set()
            release.wait(5)
            return {"csv": "NVIDIA L40S, 2048, 46068, 37, 41", "at": 100, "ram_used_mb": 6144}

    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test")
    engine = RemoteTranscriber(
        AppConfig(asr_engine="modal"), backend=_SnapshotBackend(), wall_clock=lambda: 112
    )
    engine._active_job_id = "job-a"
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_model", engine)
    monkeypatch.setattr(tb, "_active_transcription_name", "a.ogg")
    monkeypatch.setattr(tb, "_active_status", None)
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([tb._QueuedTranscription("a.ogg")]))
    update = _fake_update()

    async def scenario():
        task = asyncio.create_task(tb.cmd_status(update, None))
        assert await asyncio.to_thread(entered.wait, 5)
        engine._active_job_id = "job-b"
        tb._active_transcription_name = "b.ogg"
        tb._transcription_queue = tb.deque([tb._QueuedTranscription("b.ogg")])
        release.set()
        await task

    asyncio.run(scenario())

    text = update.message.replies[-1]
    assert "轉錄中：a.ogg" in text.splitlines()
    assert "b.ogg" not in text
    assert "GPU：NVIDIA L40S（12 秒前更新）" in text


def test_stop_menu_title(monkeypatch):
    e1 = tb._QueuedTranscription(display_name="a.m4a")
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([e1]))
    monkeypatch.setattr(tb, "_active_transcription_name", "a.m4a")
    update = _fake_update()
    asyncio.run(tb.cmd_stop(update, _fake_context([])))

    assert update.message.replies[0] == "<b>要停止哪一個？</b>"


def test_rejections_before_download(monkeypatch):
    config = AppConfig(telegram_api_base_url="http://local:8081")
    monkeypatch.setattr(tb, "_config", config)
    big = _fake_update()
    asyncio.run(tb._process_audio(big, SimpleNamespace(), "f", "big.m4a", 2100 * 1024 * 1024))
    lines = big.message.replies[0].splitlines()
    assert lines[0] == "⚠️ <b>檔案太大</b>（約 2100 MB）"
    assert lines[1] == "超過目前 2000 MB 的下載上限。"
    assert "CLI" in lines[-1]

    monkeypatch.setattr(tb, "_config", None)
    not_ready = _fake_update()
    asyncio.run(tb._process_audio(not_ready, SimpleNamespace(), "f", "a.m4a", 5))
    assert not_ready.message.replies == ["系統還在啟動，請稍後再試。"]


def test_unsupported_and_unknown_documents(monkeypatch):
    monkeypatch.setattr(tb, "_config", AppConfig())
    pdf = _fake_update()
    pdf.message.document = SimpleNamespace(file_name="notes.pdf", file_id="f", file_size=1)
    asyncio.run(tb.handle_document(pdf, _fake_context()))
    nameless = _fake_update()
    nameless.message.document = SimpleNamespace(file_name=None, file_id="f", file_size=1)
    asyncio.run(tb.handle_document(nameless, _fake_context()))

    assert pdf.message.replies == [
        "⚠️ <b>不支援這種檔案</b>\n請傳音檔（m4a、mp3、ogg、flac、wav、opus、aac）或影片（mov、mp4、m4v、mkv、webm…）"
    ]
    assert nameless.message.replies == ["⚠️ <b>認不出檔案類型</b>\n請上傳音檔或影片。"]


def test_unauthorized_popup_is_plain_text(monkeypatch):
    config = AppConfig()
    config.telegram_allowed_user_ids = frozenset({1})
    monkeypatch.setattr(tb, "_config", config)
    update = _fake_callback_update(f"stop:{tb._STOP_MENU_NONCE}:1", user_id=999)
    asyncio.run(tb.handle_stop_callback(update, _fake_context()))

    assert update.callback_query.answers[0] == ("你沒有使用這個 Bot 的權限。", True)


def test_stage_time_is_taken_before_waiting_for_the_previous_edit(monkeypatch):
    """When the previous Telegram edit is stuck, the next stage's time is still recorded at the moment it happened."""
    clock = [0.0]
    monkeypatch.setattr(tb, "monotonic", lambda: clock[0])

    async def scenario():
        gate = asyncio.Event()
        message = _GatedMessage(gate, "→ 上傳")
        status = tb._TranscriptionStatus(message, "a.m4a")
        await status.begin(enable_vocal_separation=False)
        first = asyncio.create_task(status.stage("上傳中（1 MB）"))
        await asyncio.sleep(0)  # the first edit has the lock and is stuck at the gate
        clock[0] = 0.2
        second = asyncio.create_task(status.stage("等待 GPU 啟動"))
        await asyncio.sleep(0)
        clock[0] = 3.0  # Telegram replies very slowly
        gate.set()
        await asyncio.gather(first, second)
        return message.edits[-1]

    assert "✓ 上傳 1 MB　0:00" in asyncio.run(scenario()).splitlines()


def test_stage_time_is_taken_when_the_progress_callback_is_called(monkeypatch):
    """A stage scheduled from the callback keeps the callback's time, not the time the loop runs it."""
    clock = [10.0]
    monkeypatch.setattr(tb, "monotonic", lambda: clock[0])

    async def scenario():
        message = _FakeSentMessage()
        status = tb._TranscriptionStatus(message, "voice.ogg")
        await status.begin(enable_vocal_separation=True)
        callback = tb._remote_progress_callback(status)
        await asyncio.wrap_future(callback("轉檔", run="r1"))
        clock[0] = 14.0
        pending = callback("人聲分離", run="r1")
        clock[0] = 30.0  # the event loop gets to the scheduled stage much later
        await asyncio.wrap_future(pending)
        return message.edits[-1]

    assert "✓ 轉檔　0:04" in asyncio.run(scenario()).splitlines()


def test_html_validator_rejects_stray_brackets():
    # The test helper itself: make sure it really rejects, or every test that goes
    # through the fake messages verifies nothing
    _assert_telegram_html("✅ <b>完成</b>　a&lt;b&gt;&amp;c")
    for bad in ("/model <名稱>", "a & b", "<i>x</i>", "✅ <b>完成", "</b>x<b>", "<b><b>x</b></b>"):
        with pytest.raises(AssertionError):
            _assert_telegram_html(bad)




def _ok_transcribe(model, path, config, cancel_event=None, on_progress=None):
    from src.transcriber import TranscriptResult

    return TranscriptResult(text="你好", formatted_text="你好", language="zh")


def test_shared_file_cleanup_warning_does_not_leak_the_token(monkeypatch, tmp_path, bot_log):
    shared = str(tmp_path / _TOKEN / "music" / "file_3.m4a")
    real_remove = os.remove

    def remove(path):
        if path == shared:
            raise OSError(errno.EBUSY, "Device or resource busy", path)  # str() carries the path
        real_remove(path)

    monkeypatch.setattr(tb.os, "remove", remove)
    _run_audio(
        monkeypatch, _RemoteModel(), _ok_transcribe, file_name="file_3.m4a",
        tmp_path=tmp_path, local_path="music/file_3.m4a",
    )
    warnings = [r.getMessage() for r in bot_log.records if r.levelno == logging.WARNING]
    assert any("<token>/" in w for w in warnings), warnings
    assert "TESTTOKENxyz" not in bot_log.text


# --- video-input: video handler and document routing ---


def test_create_bot_registers_a_video_handler(monkeypatch):
    from telegram.ext import MessageHandler, filters

    monkeypatch.setattr(tb, "cleanup_stale_temp_files", lambda **k: None)
    app = tb.create_bot(model=object(), config=AppConfig(telegram_bot_token="123:abc"))
    pairs = {
        (h.filters, h.callback)
        for group in app.handlers.values() for h in group if isinstance(h, MessageHandler)
    }
    assert (filters.VIDEO, tb.handle_video) in pairs
    assert (filters.VOICE, tb.handle_voice) in pairs
    assert (filters.AUDIO, tb.handle_audio) in pairs
    assert (filters.Document.ALL, tb.handle_document) in pairs


def _record_process_audio(monkeypatch):
    calls = []

    async def fake_process_audio(update, context, file_id, **kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(tb, "_process_audio", fake_process_audio)
    return calls


def _video_update(**video):
    update = _fake_update()
    defaults = {"file_id": "v", "file_name": None, "mime_type": None, "file_size": 1}
    update.message.video = SimpleNamespace(**{**defaults, **video})
    return update


def test_handle_video_default_names_follow_mime_type(monkeypatch):
    calls = _record_process_audio(monkeypatch)
    for mime in ("video/quicktime", "video/mp4", None):
        asyncio.run(tb.handle_video(_video_update(mime_type=mime), _fake_context()))
    assert [c["file_name"] for c in calls] == ["video.mov", "video.mp4", "video.mp4"]
    assert all(c["video"] is True for c in calls)


def test_handle_video_keeps_the_given_file_name_and_size(monkeypatch):
    calls = _record_process_audio(monkeypatch)
    update = _video_update(file_name="IMG_9269.MOV", mime_type="video/quicktime", file_size=30425164)
    asyncio.run(tb.handle_video(update, _fake_context()))
    assert calls == [{"file_name": "IMG_9269.MOV", "file_size": 30425164, "video": True}]


def test_handle_document_routes_video_extensions_to_the_video_path(monkeypatch):
    monkeypatch.setattr(tb, "_config", AppConfig())
    calls = _record_process_audio(monkeypatch)
    updates = []
    for name in ("IMG_9269.MOV", "錄音.m4a"):
        update = _fake_update()
        update.message.document = SimpleNamespace(file_name=name, file_id="f", file_size=1)
        asyncio.run(tb.handle_document(update, _fake_context()))
        updates.append(update)
    assert [c["video"] for c in calls] == [True, False]
    assert all(not u.message.replies for u in updates)


def test_animation_keeps_the_unsupported_reply(monkeypatch):
    monkeypatch.setattr(tb, "_config", AppConfig())
    calls = _record_process_audio(monkeypatch)
    update = _fake_update()
    update.message.animation = SimpleNamespace(file_name="giphy.mp4", file_id="g", file_size=1)
    update.message.document = SimpleNamespace(file_name="giphy.mp4", file_id="g", file_size=1)
    asyncio.run(tb.handle_document(update, _fake_context()))
    assert update.message.replies == [tt.UNSUPPORTED_FILE["zh"]]
    assert calls == []


def test_handle_video_rejects_oversized_before_download(monkeypatch, tmp_path):
    monkeypatch.setattr(tb, "_config", _local_config(tmp_path))

    class _Bot:
        async def get_file(self, file_id, **kwargs):
            raise AssertionError("get_file must not be called")

    update = _video_update(file_name="big.mov", file_size=2100 * 1024 * 1024)
    asyncio.run(tb.handle_video(update, SimpleNamespace(bot=_Bot())))
    assert update.message.replies[0].startswith("⚠️ <b>檔案太大</b>（約 2100 MB）")


# --- video-input: extraction in the bot ---


def _shared_video(tmp_path):
    return tmp_path / _TOKEN / "videos" / "file_7.mov"


def _run_local_video(monkeypatch, tmp_path, fake_transcribe, **kwargs):
    """A self-hosted video: getFile returns <token>/videos/file_7.mov, shown as IMG_9269.mov."""
    return _run_audio(
        monkeypatch, _RemoteModel(), fake_transcribe, file_name="IMG_9269.mov",
        tmp_path=tmp_path, local_path="videos/file_7.mov", video=True, **kwargs,
    )


def test_video_in_local_mode_is_extracted_from_the_shared_file_without_copying(monkeypatch, tmp_path):
    copies, seen, observed = [], [], {}
    monkeypatch.setattr(tb.shutil, "copyfile", lambda *a, **k: copies.append(a))

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        observed["path"] = path
        observed["shared_exists"] = _shared_video(tmp_path).exists()
        return _ok_transcribe(model, path, config)

    message = _run_local_video(
        monkeypatch, tmp_path, fake_transcribe, extract=_fake_extract(tmp_path, seen),
    )
    assert seen == [str(_shared_video(tmp_path))]
    assert copies == []
    assert observed == {"path": str(tmp_path / "asr_track_x" / "file_7.mov"), "shared_exists": True}
    assert message.documents == ["IMG_9269_逐字稿.txt"]
    assert not _shared_video(tmp_path).exists()
    assert not (tmp_path / "asr_track_x").exists()


@pytest.mark.parametrize(
    "error",
    [
        NoAudioTrackError("no audio stream"),
        subprocess.CalledProcessError(1, ["ffprobe", "x"]),
        RuntimeError("boom"),
    ],
    ids=["no-audio", "ffprobe-failed", "ffmpeg-failed"],
)
def test_local_mode_extraction_failures_leave_no_source(monkeypatch, tmp_path, error):
    def failing_extract(src):
        raise error

    _run_local_video(
        monkeypatch, tmp_path, lambda *a, **k: pytest.fail("must not transcribe"), extract=failing_extract,
    )
    assert not _shared_video(tmp_path).exists()
    assert not tb._transcription_queue


def test_video_duration_limit_uses_the_extracted_track(monkeypatch, tmp_path):
    probed = []

    def fake_probe(path):
        probed.append(path)
        return 18120.0

    monkeypatch.setattr(tb, "_probe_duration_sec", fake_probe)
    message = _run_local_video(
        monkeypatch, tmp_path, lambda *a, **k: pytest.fail("must not transcribe"), probe=False,
    )
    track = tmp_path / "asr_track_x" / "file_7.mov"
    assert probed == [str(track)]
    assert message.sent[0].edits[-1].startswith("⚠️ <b>音檔太長</b>　IMG_9269.mov")
    assert not track.exists() and not _shared_video(tmp_path).exists()


@pytest.mark.parametrize(
    "ending, expected",
    [
        ("result", "<b>轉錄完成</b>"),
        ("error", "<b>轉錄失敗</b>"),
        ("cancelled", "<b>已取消</b>"),
        ("empty", "<b>沒有偵測到語音</b>"),
    ],
)
def test_video_track_is_removed_after_every_ending(monkeypatch, tmp_path, ending, expected):
    from src.transcriber import TranscriptionCancelled, TranscriptResult

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        if ending == "error":
            raise RuntimeError("遠端轉錄失敗：boom")
        if ending == "cancelled":
            raise TranscriptionCancelled("stop")
        if ending == "empty":
            return TranscriptResult()
        return _ok_transcribe(model, path, config)

    message = _run_local_video(monkeypatch, tmp_path, fake_transcribe)
    assert expected in message.sent[0].edits[-1]
    assert not (tmp_path / "asr_track_x" / "file_7.mov").exists()
    assert not (tmp_path / "asr_track_x").exists()
    assert not _shared_video(tmp_path).exists()


def test_video_cancelled_during_download_removes_the_track(monkeypatch, tmp_path):
    def probe_then_stop(path):
        tb._transcription_queue[0].cancel_event.set()  # /stop right after the extraction
        return 5.0

    monkeypatch.setattr(tb, "_probe_duration_sec", probe_then_stop)
    message = _run_local_video(
        monkeypatch, tmp_path, lambda *a, **k: pytest.fail("must not transcribe"), probe=False,
    )
    assert message.sent[0].edits[-1] == "<b>已取消</b>　IMG_9269.mov"
    assert not (tmp_path / "asr_track_x").exists()


def test_audio_path_never_calls_extraction(monkeypatch):
    def must_not_extract(src):
        raise AssertionError("audio must not be extracted")

    message = _run_audio(monkeypatch, _RemoteModel(), _ok_transcribe, extract=must_not_extract)
    assert "<b>轉錄完成</b>" in message.sent[0].edits[-1]
    assert message.documents == ["a_逐字稿.txt"]


def test_video_over_http_is_extracted_from_the_download_which_is_removed_at_once(monkeypatch, tmp_path):
    seen, observed = [], {}

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        observed["path"] = path
        observed["download_exists"] = os.path.exists(seen[0])
        return _ok_transcribe(model, path, config)

    message = _run_audio(
        monkeypatch, _RemoteModel(), fake_transcribe, file_name="clip.mp4", tmp_path=tmp_path,
        video=True, extract=_fake_extract(tmp_path, seen),
    )
    [src] = seen
    assert os.path.basename(src).startswith("tg_audio_") and src.endswith(".mp4")
    assert observed == {
        "path": str(tmp_path / "asr_track_x" / os.path.basename(src)), "download_exists": False,
    }
    assert message.sent[0].edits[-1].startswith("✅ <b>轉錄完成</b>　clip.mp4")
    assert message.documents == ["clip_逐字稿.txt"]


def test_video_extraction_failure_cleans_the_download(monkeypatch, tmp_path):
    seen = []

    def failing_extract(src):
        seen.append(src)
        raise RuntimeError("boom")

    message = _run_audio(
        monkeypatch, _RemoteModel(), lambda *a, **k: pytest.fail("must not transcribe"),
        file_name="clip.mp4", video=True, extract=failing_extract,
    )
    assert message.sent[0].edits[-1] == tt.failed("clip.mp4")
    assert len(tt.failed("clip.mp4").splitlines()) == 3
    assert seen and not os.path.exists(seen[0])
    assert not tb._transcription_queue


def test_http_download_failure_removes_the_partial_download(monkeypatch, tmp_path):
    downloads = []

    async def partial_download(path):
        downloads.append(path)
        with open(path, "wb") as f:
            f.write(b"part")
        raise OSError("connection reset")

    def must_not_extract(src):
        raise AssertionError("must not extract after a failed download")

    message = _run_audio(
        monkeypatch, _RemoteModel(), lambda *a, **k: pytest.fail("must not transcribe"),
        file_name="clip.mp4", video=True, extract=must_not_extract, download=partial_download,
    )
    assert "<b>轉錄失敗</b>" in message.sent[0].edits[-1]
    [path] = downloads
    assert os.path.basename(path).startswith("tg_audio_") and not os.path.exists(path)


def _leaky_errors(path):
    """Errors whose text carries the shared path (and so the token), as the subprocess layer raises them."""
    return {
        "ffmpeg-stderr": RuntimeError(f"ffmpeg audio track extraction failed (exit 1): {path}: No such file or directory"),
        "timeout": subprocess.TimeoutExpired(cmd=["ffprobe", "-v", "error", "-i", path], timeout=1),
        "ffprobe-failed": subprocess.CalledProcessError(1, ["ffprobe", "-v", "error", path]),
        "oserror": OSError(errno.EACCES, "Permission denied", path),
    }


@pytest.mark.parametrize("kind", ["ffmpeg-stderr", "timeout", "ffprobe-failed", "oserror"])
def test_extraction_errors_do_not_leak_the_token(monkeypatch, tmp_path, bot_log, kind):
    def failing_extract(src):
        raise _leaky_errors(src)[kind]

    message = _run_local_video(
        monkeypatch, tmp_path, lambda *a, **k: pytest.fail("must not transcribe"), extract=failing_extract,
    )
    assert message.sent[0].edits[-1] == tt.failed("IMG_9269.mov")
    assert "<token>/videos/file_7.mov" in bot_log.text
    assert "TESTTOKENxyz" not in bot_log.text
    [error] = [r for r in bot_log.records if r.levelno == logging.ERROR]
    logged = error.exc_info[1]
    assert type(logged) is RuntimeError
    assert "<token>/videos/file_7.mov" in str(logged)
    assert logged.__cause__ is None and logged.__suppress_context__


def test_probe_failure_reason_reaches_the_log(monkeypatch, tmp_path, bot_log):
    def failing_extract(src):
        raise subprocess.CalledProcessError(
            1, ["ffprobe", src],
            stderr=f"[mov,mp4,m4a,3gp,3g2,mj2 @ 0x1] moov atom not found\n{src}: Invalid data found when processing input\n",
        )

    message = _run_local_video(
        monkeypatch, tmp_path, lambda *a, **k: pytest.fail("must not transcribe"), extract=failing_extract,
    )
    assert message.sent[0].edits[-1] == tt.failed("IMG_9269.mov")
    assert "moov atom not found" in bot_log.text
    assert "<token>/videos/file_7.mov" in bot_log.text
    assert "TESTTOKENxyz" not in bot_log.text


def test_audio_copy_error_does_not_leak_the_token(monkeypatch, tmp_path, bot_log):
    def failing_copy(src, dst):
        raise FileNotFoundError(errno.ENOENT, "No such file or directory", src)

    monkeypatch.setattr(tb.shutil, "copyfile", failing_copy)
    message = _run_audio(
        monkeypatch, _RemoteModel(), lambda *a, **k: pytest.fail("must not transcribe"),
        file_name="file_3.m4a", tmp_path=tmp_path, local_path="music/file_3.m4a",
    )
    assert message.sent[0].edits[-1] == tt.failed("file_3.m4a")
    assert "<token>/music/file_3.m4a" in bot_log.text
    assert "TESTTOKENxyz" not in bot_log.text


def test_cancelling_the_handler_during_extraction_is_not_swallowed(monkeypatch, tmp_path):
    import threading

    started, release = threading.Event(), threading.Event()

    def blocking_extract(src):
        started.set()
        release.wait(5)
        raise RuntimeError("released after the handler was cancelled")

    shared = _shared_video(tmp_path)
    shared.parent.mkdir(parents=True)
    shared.write_bytes(b"media")

    class _File:
        file_path = f"/var/lib/telegram-bot-api/{_TOKEN}/videos/file_7.mov"

    class _Bot:
        async def get_file(self, file_id, **kwargs):
            return _File()

    async def scenario():
        monkeypatch.setattr(tb, "_model", _RemoteModel())
        monkeypatch.setattr(tb, "_config", _local_config(tmp_path))
        monkeypatch.setattr(tb, "_queue_notice_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "extract_audio_track", blocking_extract)
        update = SimpleNamespace(message=_DocMessage(), effective_user=_fake_user())
        task = asyncio.create_task(tb._process_audio(
            update, SimpleNamespace(bot=_Bot()), file_id="f", file_name="IMG_9269.mov",
            file_size=5, video=True,
        ))
        try:
            await asyncio.to_thread(started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()

    asyncio.run(scenario())


def _no_audio_extract(src):
    raise NoAudioTrackError("1 audio stream(s), none decodable: apac")


def test_video_without_audio_track_gets_its_own_message_and_skips_the_slot(monkeypatch, tmp_path):
    message = _run_local_video(
        monkeypatch, tmp_path, lambda *a, **k: pytest.fail("must not transcribe"), extract=_no_audio_extract,
    )
    # The only edit is the ending: taking the slot would first draw the step list
    assert message.sent[0].edits == [
        "⚠️ <b>影片沒有可用的音軌</b>　IMG_9269.mov\n找不到能處理的聲音，請確認影片有錄到聲音。"
    ]


def test_no_audio_warning_does_not_leak_the_token(monkeypatch, tmp_path, bot_log):
    _run_local_video(
        monkeypatch, tmp_path, lambda *a, **k: pytest.fail("must not transcribe"), extract=_no_audio_extract,
    )
    assert "<token>/videos/file_7.mov" in bot_log.text
    assert "TESTTOKENxyz" not in bot_log.text


def test_no_audio_reply_edit_failure_is_swallowed(monkeypatch, tmp_path):
    from telegram.error import BadRequest

    class _DeletedStatus(_FakeSentMessage):
        async def edit_text(self, text):
            raise BadRequest("Message to edit not found")

    class _Message(_DocMessage):
        async def reply_text(self, text, reply_markup=None):
            await super().reply_text(text, reply_markup)
            self.sent[-1] = _DeletedStatus()
            return self.sent[-1]

    _run_local_video(
        monkeypatch, tmp_path, lambda *a, **k: pytest.fail("must not transcribe"),
        extract=_no_audio_extract, message=_Message(),
    )
    assert not tb._transcription_queue
    assert not _shared_video(tmp_path).exists()


def test_video_without_audio_track_lets_the_next_file_run(monkeypatch, tmp_path):
    class _File:
        file_path = None

        async def download_to_drive(self, path):
            with open(path, "wb") as f:
                f.write(b"media")

    class _Bot:
        async def get_file(self, file_id, **kwargs):
            return _File()

    # The video is still extracting when the second file arrives: the fake extraction
    # holds until the second file has its receipt notice. Without this, an extraction
    # that returns at once lets the video finish before the second file is queued.
    second_notified = threading.Event()

    class _SecondMessage(_DocMessage):
        async def reply_text(self, text, reply_markup=None):
            sent = await super().reply_text(text, reply_markup)
            second_notified.set()
            return sent

    def held_extract(src):
        # The timeout only keeps a broken test from hanging the run
        second_notified.wait(timeout=30)
        return _no_audio_extract(src)

    async def scenario():
        monkeypatch.setattr(tb, "_model", _RemoteModel())
        monkeypatch.setattr(tb, "_config", AppConfig())
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_queue_notice_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_probe_duration_sec", lambda path: 5.0)
        monkeypatch.setattr(tb, "transcribe_file", _ok_transcribe)
        monkeypatch.setattr(tb, "extract_audio_track", held_extract)
        video_update, audio_update = (
            SimpleNamespace(message=message, effective_user=_fake_user())
            for message in (_DocMessage(), _SecondMessage())
        )
        context = SimpleNamespace(bot=_Bot())
        await asyncio.gather(
            tb._process_audio(video_update, context, "v", file_name="silent.mp4", file_size=5, video=True),
            tb._process_audio(audio_update, context, "a", file_name="b.m4a", file_size=5),
        )
        assert video_update.message.sent[0].edits[-1] == tt.no_audio_track("silent.mp4")
        assert "前面還有 1 件" in audio_update.message.replies[0]
        assert "<b>轉錄完成</b>" in audio_update.message.sent[0].edits[-1]
        assert audio_update.message.documents == ["b_逐字稿.txt"]
        assert not tb._transcription_queue

    asyncio.run(scenario())


# --- video-input: sweeping this bot's media folders in the shared directory ---


def _aged(path, hours_ago):
    import time

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    t = time.time() - hours_ago * 3600
    os.utime(path, (t, t))
    return path


def _shared_tree(tmp_path):
    """Two bots' folders under the shared directory: old files everywhere, plus one new file in documents/."""
    own = tmp_path / "123:own"
    return {
        "voice": _aged(own / "voice" / "a.oga", 25),
        "music": _aged(own / "music" / "f.m4a", 25),
        "videos": _aged(own / "videos" / "b.mov", 25),
        "old_document": _aged(own / "documents" / "g.m4a", 25),
        "temp": _aged(own / "temp" / "c.part", 25),
        "binlog": _aged(own / "td.binlog", 25),
        "documents": _aged(own / "documents" / "d.m4a", 1),
        "other_bot": _aged(tmp_path / "456:other" / "videos" / "e.mov", 25),
        "server_binlog": _aged(tmp_path / "tqueue.binlog", 25),
    }


def test_cleanup_stale_shared_files_removes_only_this_bots_old_media_files(tmp_path):
    tree = _shared_tree(tmp_path)
    tb.cleanup_stale_shared_files(str(tmp_path), "123:own", 24)
    assert {k for k, p in tree.items() if not p.exists()} == {"voice", "music", "videos", "old_document"}
    for sub in ("voice", "music", "videos", "temp", "documents"):
        assert (tmp_path / "123:own" / sub).is_dir()


def test_create_bot_sweeps_the_shared_dir_at_startup_with_0_hours_only_when_configured(monkeypatch, tmp_path):
    monkeypatch.setattr(tb, "cleanup_stale_temp_files", lambda **k: None)
    monkeypatch.setattr(tb, "_config", None)  # create_bot sets it; restored after the test
    fresh = _aged(tmp_path / _TOKEN / "videos" / "new.mov", 0)
    tb.create_bot(model=object(), config=AppConfig(telegram_bot_token=_TOKEN, telegram_local_dir=str(tmp_path)))
    assert not fresh.exists()

    calls = []
    monkeypatch.setattr(tb, "cleanup_stale_shared_files", lambda *a: calls.append(a))
    tb.create_bot(model=object(), config=AppConfig(telegram_bot_token=_TOKEN, telegram_local_dir=""))
    assert calls == []


def test_daily_cleanup_sweeps_the_shared_dir_with_24_hours(monkeypatch, tmp_path):
    order = []

    class _Model:
        def cleanup_stale_uploads(self, hours):
            order.append(("remote", hours))

    monkeypatch.setattr(tb, "_model", _Model())
    monkeypatch.setattr(tb, "_config", AppConfig(telegram_bot_token=_TOKEN, telegram_local_dir=str(tmp_path)))
    monkeypatch.setattr(tb, "cleanup_stale_temp_files", lambda hours: order.append(("local", hours)))
    monkeypatch.setattr(tb, "cleanup_stale_shared_files", lambda *a: order.append(("shared", *a)))

    tb._daily_cleanup_once()

    assert order == [("local", 24.0), ("shared", str(tmp_path), _TOKEN, 24.0), ("remote", 24.0)]


def test_cleanup_stale_shared_files_tolerates_missing_dirs_and_remove_errors(monkeypatch, tmp_path, bot_log):
    monkeypatch.setattr(tb, "_config", AppConfig(telegram_bot_token=_TOKEN, telegram_local_dir=str(tmp_path)))
    tb.cleanup_stale_shared_files(str(tmp_path / "missing"), _TOKEN, 0)
    tb.cleanup_stale_shared_files(str(tmp_path), _TOKEN, 0)  # no <token> folder yet

    old = _aged(tmp_path / _TOKEN / "videos" / "old.mov", 25)

    def failing_remove(path):
        raise OSError(errno.EPERM, "Operation not permitted", path)  # str() carries the path

    monkeypatch.setattr(tb.os, "remove", failing_remove)
    tb.cleanup_stale_shared_files(str(tmp_path), _TOKEN, 0)

    assert old.exists()
    assert any(r.levelno == logging.WARNING for r in bot_log.records)
    assert "<token>/videos/" in bot_log.text
    assert "TESTTOKENxyz" not in bot_log.text


# --- check-whitelist-first: the receive handlers check the whitelist first ---


# (handler, message attribute, file name); a voice message is always handled as voice.ogg
_RECEIVE_KINDS = [
    (tb.handle_voice, "voice", "voice.ogg"),
    (tb.handle_audio, "audio", "secret-a.m4a"),
    (tb.handle_document, "document", "secret-d.m4a"),
    (tb.handle_video, "video", "secret-v.MOV"),
]


def _receive_update(attr, file_name, user_id):
    update = _fake_update(user_id)
    setattr(update.message, attr, SimpleNamespace(
        file_id="f", file_name=file_name, file_size=1, mime_type=None,
    ))
    return update


def _whitelist_only_1(monkeypatch):
    config = AppConfig()
    config.telegram_allowed_user_ids = frozenset({1})
    monkeypatch.setattr(tb, "_config", config)


def test_outsider_sending_an_unsupported_file_only_gets_unauthorized(monkeypatch):
    _whitelist_only_1(monkeypatch)
    for handler, attr, _ in _RECEIVE_KINDS:
        if attr not in ("audio", "document"):
            continue
        update = _receive_update(attr, "evil.exe", user_id=999)
        asyncio.run(handler(update, _fake_context()))
        assert update.message.replies == [tt.UNAUTHORIZED["zh"]], attr


def test_outsider_is_rejected_for_every_kind_without_logging_the_file_name(monkeypatch, bot_log):
    _whitelist_only_1(monkeypatch)
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
    for handler, attr, name in _RECEIVE_KINDS:
        bot_log.clear()
        update = _receive_update(attr, name, user_id=999)
        asyncio.run(handler(update, _fake_context()))
        assert update.message.replies == [tt.UNAUTHORIZED["zh"]], attr
        assert not tb._transcription_queue, attr
        records = [(r.levelno, r.getMessage()) for r in bot_log.records]
        assert len(records) == 1 and records[0][0] == logging.WARNING, records
        assert "999" in records[0][1], records
        assert name not in bot_log.text, attr


def test_whitelisted_user_files_reach_the_receive_flow(monkeypatch):
    _whitelist_only_1(monkeypatch)
    calls = _record_process_audio(monkeypatch)
    for handler, attr, name in _RECEIVE_KINDS:
        update = _receive_update(attr, name, user_id=1)
        asyncio.run(handler(update, _fake_context()))
        assert update.message.replies == [], attr
    assert [c["file_name"] for c in calls] == [name for _, _, name in _RECEIVE_KINDS]


# --- Damaged audio: the endings and the notice in the completion summary ---


class _ContentDocMessage(_DocMessage):
    """Also keeps the text of each transcript file sent."""

    async def reply_document(self, document, filename, caption=None):
        await super().reply_document(document, filename, caption)
        self.contents = getattr(self, "contents", []) + [document.read().decode("utf-8")]


def _unreadable_transcribe(model, path, config, cancel_event=None, on_progress=None):
    from src.audio_utils import DamagedAudioError

    raise DamagedAudioError("moov atom not found")


def test_unreadable_audio_gets_its_own_ending_and_no_transcript(monkeypatch, bot_log):
    message = _run_audio(monkeypatch, _RemoteModel(), _unreadable_transcribe)

    assert message.sent[0].edits[-1] == (
        "❌ <b>音檔有損壞</b>　a.m4a\n為了避免逐字稿缺漏，這個檔案沒有轉錄。請換一個完整的檔案再傳。"
    )
    assert message.documents == []
    assert not tb._transcription_queue
    assert "moov atom not found" in bot_log.text


@pytest.mark.parametrize("audio_damaged", [True, [(31.2, 36.5)]], ids=["unlocated", "located"])
def test_damaged_audio_without_speech_is_not_reported_as_silence(monkeypatch, audio_damaged):
    """The damaged part may be the one with the speech, so the message names the damage, without a position."""
    from src.transcriber import TranscriptResult

    message = _run_audio(
        monkeypatch, _RemoteModel(), lambda *a, **k: TranscriptResult(audio_damaged=audio_damaged),
    )

    edits = message.sent[0].edits
    assert edits[-1] == tt.damaged_audio("a.m4a")
    assert not any("沒有偵測到語音" in e for e in edits)
    assert message.documents == []
    assert not tb._transcription_queue


def _damaged_extract(tmp_path, reason="{src}: File ended prematurely"):
    """A fake extract_audio_track whose path reports damage; the reason may quote the source path."""
    from src.audio_utils import _MediaPath

    plain = _fake_extract(tmp_path)
    return lambda src: _MediaPath(plain(src), reason.format(src=src))


def test_video_damaged_at_extraction_without_speech_is_not_reported_as_silence(monkeypatch, tmp_path):
    from src.transcriber import TranscriptResult

    message = _run_audio(
        monkeypatch, _RemoteModel(), lambda *a, **k: TranscriptResult(), file_name="clip.mkv",
        tmp_path=tmp_path, video=True, extract=_damaged_extract(tmp_path),
    )

    edits = message.sent[0].edits
    assert edits[-1] == tt.damaged_audio("clip.mkv")
    assert not any("沒有偵測到語音" in e for e in edits)
    assert message.documents == []
    assert not tb._transcription_queue


def test_stopped_job_with_unreadable_audio_ends_as_cancelled(monkeypatch, bot_log):
    """A stop sent between two polls can be overtaken by the error; the user still asked to stop."""

    def stop_then_fail(model, path, config, cancel_event=None, on_progress=None):
        tb._cancel_entries("all")
        _unreadable_transcribe(model, path, config)

    message = _run_audio(monkeypatch, _RemoteModel(), stop_then_fail)

    edits = message.sent[0].edits
    assert edits[-1] == "<b>已取消</b>　a.m4a"
    assert not any("音檔有損壞" in e or "轉錄失敗" in e for e in edits)
    assert message.documents == []
    assert not tb._transcription_queue
    assert "moov atom not found" in bot_log.text


def test_unreadable_audio_ending_swallows_a_failed_edit_and_sends_nothing_else(monkeypatch):
    from telegram.error import BadRequest

    attempts = []

    class _EndEditFails(_FakeSentMessage):
        async def edit_text(self, text):
            attempts.append(text)
            if text.startswith("❌"):  # only the ending: the damaged one, or the failure one by mistake
                raise BadRequest("Message to edit not found")
            return await super().edit_text(text)

    class _Message(_DocMessage):
        async def reply_text(self, text, reply_markup=None):
            await super().reply_text(text, reply_markup)
            self.sent[-1] = _EndEditFails()
            return self.sent[-1]

    _run_audio(monkeypatch, _RemoteModel(), _unreadable_transcribe, message=_Message())

    assert attempts[-1] == tt.damaged_audio("a.m4a")
    assert not any("轉錄失敗" in text for text in attempts)
    assert not tb._transcription_queue


def test_summary_ends_with_a_notice_when_the_damage_is_not_located(monkeypatch):
    from src.transcriber import TranscriptResult

    def run(audio_damaged):
        return _run_audio(
            monkeypatch, _RemoteModel(),
            lambda *a, **k: TranscriptResult(
                text="你好", formatted_text="你好", language="zh", audio_damaged=audio_damaged
            ),
            message=_ContentDocMessage(),
        )

    damaged, intact = run(True), run(False)

    lines = damaged.sent[0].edits[-1].split("\n")
    assert lines[0] == "✅ <b>轉錄完成</b>　a.m4a"
    assert lines[-2:] == ["", "⚠️ 這個音檔可能有損壞，逐字稿可能缺一段。"]
    assert lines[1] == "" and all("：" in line for line in lines[2:-2])
    assert "損壞" not in intact.sent[0].edits[-1]
    for attribute in ("contents", "documents", "captions"):
        assert getattr(damaged, attribute) == getattr(intact, attribute)
    assert "損壞" not in damaged.contents[0]


def test_summary_names_the_damaged_spans_and_the_transcript_marks_them(monkeypatch):
    from src.asr_base import ASRSegment
    from src.transcriber import TranscriptResult

    marked = "[Speaker 1] [00:00 - 00:30]  你好\n[00:31 - 00:37]（這段聲音損壞，無法辨識）"
    result = TranscriptResult(
        text="你好",
        formatted_text=marked,
        language="zh",
        time_stamps=[ASRSegment(text="你好", start_time=0.0, end_time=30.0, speaker="Speaker 1")],
        audio_damaged=[(31.2, 36.5)],
    )

    message = _run_audio(
        monkeypatch, _RemoteModel(), lambda *a, **k: result, message=_ContentDocMessage(),
    )

    summary = message.sent[0].edits[-1]
    assert summary.split("\n")[-2:] == [
        "", "⚠️ 這個音檔有損壞，00:31～00:37 的聲音讀不到，逐字稿可能缺這一段。",
    ]
    assert "可能有損壞" not in summary
    assert "字數：2 字" in summary and "語者：1 位" in summary
    assert message.contents == [marked + "\n"]
    assert message.documents == ["a_逐字稿.txt"]


@pytest.mark.parametrize(
    "audio_damaged, notice",
    [
        (True, "⚠️ 這個音檔可能有損壞，逐字稿可能缺一段。"),
        ([(31.2, 36.5)], "⚠️ 這個音檔有損壞，00:31～00:37 的聲音讀不到，逐字稿可能缺這一段。"),
    ],
    ids=["unlocated", "located"],
)
def test_video_damaged_at_extraction_and_transcription_is_noticed_once(
    monkeypatch, tmp_path, bot_log, audio_damaged, notice
):
    from src.transcriber import TranscriptResult

    message = _run_audio(
        monkeypatch, _RemoteModel(),
        lambda *a, **k: TranscriptResult(
            text="你好", formatted_text="你好", language="zh", audio_damaged=audio_damaged
        ),
        file_name="clip.mkv", tmp_path=tmp_path, local_path="videos/file_7.mkv", video=True,
        extract=_damaged_extract(tmp_path),
    )

    summary = message.sent[0].edits[-1]
    assert summary.startswith("✅ <b>轉錄完成</b>　clip.mkv")
    assert summary.split("\n")[-1] == notice and summary.count("損壞") == 1
    warnings = [r.getMessage() for r in bot_log.records if r.levelno == logging.WARNING]
    assert any(
        "File ended prematurely" in w and "<token>/videos/file_7.mkv" in w for w in warnings
    ), warnings
    assert "TESTTOKENxyz" not in bot_log.text


# --- The local engine: the conversion runs in this process, on this machine's ffmpeg ---


def _m4a(path, seconds):
    """A real 440Hz stereo m4a of the given length (moov at the end)."""
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
            "-t", str(seconds), "-ac", "2", "-c:a", "aac", str(path),
        ],
        check=True,
    )
    return path.read_bytes()


def _run_local_audio(monkeypatch, sample: bytes, segments):
    """
    Send the bytes as a.m4a through the bot with ASR_ENGINE=local: the engine load_model
    gives, the real transcribe_file and the real ffmpeg. Only MOSS is a stand-in, which
    returns the given segments.
    """
    from src.asr_model import load_model
    from src.transcriber import transcribe_file

    class _Moss:
        def transcribe_long(self, wav_path, cancel_event=None, speech=None, on_progress=None):
            return segments

    monkeypatch.setattr("src.moss_model.load_moss_model", lambda config: _Moss())
    config = AppConfig(asr_engine="local", enable_vocal_separation=False, enable_timestamps=True)

    async def download(path):
        with open(path, "wb") as f:
            f.write(sample)

    return _run_audio(
        monkeypatch, load_model(config), transcribe_file, config=config,
        message=_ContentDocMessage(), download=download,
    )


def _speech(text, start, end):
    from src.asr_base import ASRSegment

    return ASRSegment(text=text, start_time=start, end_time=end, speaker="Speaker 1")


def test_local_engine_names_the_damaged_span_in_the_summary_the_transcript_and_the_log(
    monkeypatch, tmp_path, bot_log
):
    """A quarter of a 12-second m4a zeroed: located on this machine and reported as the remote engine reports it."""
    data = bytearray(_m4a(tmp_path / "talk.m4a", 12))
    first, last = int(len(data) * 0.40), int(len(data) * 0.65)
    data[first:last] = bytes(last - first)

    message = _run_local_audio(monkeypatch, bytes(data), [_speech("甲", 0.0, 3.0), _speech("乙", 9.0, 11.0)])

    summary = message.sent[0].edits[-1]
    assert summary.startswith("✅ <b>轉錄完成</b>　a.m4a")
    notice = re.fullmatch(
        r"⚠️ 這個音檔有損壞，(\d\d:\d\d)～(\d\d:\d\d) 的聲音讀不到，逐字稿可能缺這一段。", summary.split("\n")[-1]
    )
    assert notice, summary
    start, end = notice.groups()
    assert message.contents == [
        "[Speaker 1] [00:00 - 00:03]  甲\n"
        f"[{start} - {end}]（這段聲音損壞，無法辨識）\n"
        "[Speaker 1] [00:09 - 00:11]  乙\n"
    ]
    warnings = [r.getMessage() for r in bot_log.records if r.levelno == logging.WARNING]
    assert any("16k conversion" in w for w in warnings), warnings
    assert any(f"{start}-{end}" in w for w in warnings), warnings


def test_local_engine_ends_unreadable_audio_as_damaged_and_sends_no_transcript(monkeypatch, tmp_path, bot_log):
    """An m4a cut to seven tenths has lost its moov: nothing is transcribed, and the ending says why."""
    data = _m4a(tmp_path / "talk.m4a", 2)

    message = _run_local_audio(monkeypatch, data[: int(len(data) * 0.7)], [_speech("甲", 0.0, 1.0)])

    assert message.sent[0].edits[-1] == tt.damaged_audio("a.m4a")
    assert message.documents == []
    assert not tb._transcription_queue
    assert "moov atom not found" in bot_log.text


def test_local_engine_reports_damage_without_speech_as_damaged_audio(monkeypatch, tmp_path):
    data = bytearray(_m4a(tmp_path / "talk.m4a", 2))
    first, last = int(len(data) * 0.45), int(len(data) * 0.55)
    data[first:last] = bytes(last - first)

    message = _run_local_audio(monkeypatch, bytes(data), [])

    edits = message.sent[0].edits
    assert edits[-1] == tt.damaged_audio("a.m4a")
    assert not any("沒有偵測到語音" in e for e in edits)
    assert message.documents == []


# --- Interface language: how it is decided, /language, where the choice is kept ---


def _help_title(user_id=42, language_code=None):
    """The first line of the /help reply to this user."""
    update = _fake_update(user_id, language_code)
    asyncio.run(tb.cmd_help(update, _fake_context()))
    return update.message.replies[0].splitlines()[0]


def _press_language(lang, user_id=42, language_code=None, bot=None):
    """Press a language button; returns the callback query stand-in."""
    update = _fake_callback_update(f"lang:{lang}", user_id, language_code)
    asyncio.run(tb.handle_language_callback(update, _fake_context(bot=bot)))
    return update.callback_query


def _create_bot(monkeypatch):
    """create_bot without the startup sweep of the dev machine's /tmp; the globals it sets are restored."""
    monkeypatch.setattr(tb, "cleanup_stale_temp_files", lambda **k: None)
    monkeypatch.setattr(tb, "_config", None)
    monkeypatch.setattr(tb, "_model", None)
    return tb.create_bot(model=object(), config=AppConfig(telegram_bot_token="123:abc"))


def _levels(log):
    return [record.levelno for record in log.records]


_HELP_ZH, _HELP_EN = "<b>使用說明</b>", "<b>How to use</b>"
_LANGUAGE_SET_EN = (
    "Interface language set to English.\n"
    "Files you have already sent keep their earlier language."
)


def test_language_follows_the_telegram_language_code_until_one_is_chosen():
    for code in ("zh-hant", "zh-hans", "ZH", "zh", "", None):
        assert _help_title(language_code=code) == _HELP_ZH, code
    for code in ("en", "en-US", "ja"):
        assert _help_title(language_code=code) == _HELP_EN, code


def test_chosen_language_wins_over_the_telegram_language_code():
    _press_language("en", user_id=42)
    _press_language("zh", user_id=7)

    assert _help_title(42, "zh-hant") == _HELP_EN
    assert _help_title(7, "en") == _HELP_ZH


def test_language_of_a_user_who_never_chose_follows_the_app_and_is_not_stored():
    assert _help_title(42, "en") == _HELP_EN
    assert _help_title(42, "zh-hant") == _HELP_ZH
    assert not os.path.exists(tb._LANGUAGE_FILE)


def test_language_menu_is_the_same_in_both_languages():
    for code in (None, "en"):
        update = _fake_update(language_code=code)
        asyncio.run(tb.cmd_language(update, _fake_context()))

        assert update.message.replies == ["<b>語言 / Language</b>"]
        (row,) = update.message.reply_markups[0].inline_keyboard
        assert [button.text for button in row] == ["繁體中文", "English"]
        assert [button.callback_data for button in row] == ["lang:zh", "lang:en"]


def test_outsider_asking_for_the_language_menu_only_gets_unauthorized(monkeypatch):
    _whitelist_only_1(monkeypatch)
    update = _fake_update(999, "en")
    asyncio.run(tb.cmd_language(update, _fake_context()))

    assert update.message.replies == ["You do not have permission to use this bot."]
    assert update.message.reply_markups == [None]


def test_language_button_switches_to_english():
    query = _press_language("en", language_code="zh-hant")

    assert query.edits == [_LANGUAGE_SET_EN]
    assert _help_title(language_code="zh-hant") == _HELP_EN


def test_language_button_switches_to_traditional_chinese():
    query = _press_language("zh", language_code="en")

    assert query.edits == ["介面語言已改為繁體中文。\n已經送出的檔案會沿用原本的語言。"]
    assert _help_title(language_code="en") == _HELP_ZH


def test_language_button_on_someone_elses_menu_changes_only_the_presser():
    bot = _MenuBot()
    menu = _fake_update(user_id=1)
    asyncio.run(tb.cmd_language(menu, _fake_context(bot=bot)))
    _press_language("en", user_id=2, bot=bot)

    assert _help_title(2) == _HELP_EN
    assert _help_title(1) == _HELP_ZH
    with open(tb._LANGUAGE_FILE, encoding="utf-8") as f:
        assert f.read() == '{"2": "en"}'
    assert [chat_id for _, chat_id, _ in bot.calls] == [2]


def test_outsider_pressing_a_language_button_changes_nothing(monkeypatch):
    _whitelist_only_1(monkeypatch)
    bot = _MenuBot()
    query = _press_language("en", user_id=999, bot=bot)

    assert query.answers == [("你沒有使用這個 Bot 的權限。", True)]
    assert query.edits == []
    assert not os.path.exists(tb._LANGUAGE_FILE)
    assert bot.calls == []
    again = _fake_update(999)
    asyncio.run(tb.cmd_language(again, _fake_context()))
    assert again.message.replies == ["你沒有使用這個 Bot 的權限。"]


def test_language_choices_are_written_to_the_file():
    import json

    _press_language("en", user_id=42)
    _press_language("zh", user_id=7)

    with open(tb._LANGUAGE_FILE, encoding="utf-8") as f:
        assert json.load(f) == {"42": "en", "7": "zh"}
    assert os.listdir(os.path.dirname(tb._LANGUAGE_FILE)) == ["user_languages.json"]


def test_language_choices_are_read_back_at_startup(monkeypatch):
    with open(tb._LANGUAGE_FILE, "w", encoding="utf-8") as f:
        f.write('{"42": "en"}')

    _create_bot(monkeypatch)

    assert _help_title(42) == _HELP_EN
    assert _help_title(7) == _HELP_ZH


def test_language_file_is_in_the_project_root_whatever_the_working_directory(tmp_path):
    # The path is set on import, so the bot is imported from another directory
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    path = subprocess.run(
        [sys.executable, "-c", "import src.telegram_bot as tb; print(tb._LANGUAGE_FILE)"],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": project_root},
        capture_output=True, text=True, check=True,
    ).stdout.strip()

    assert path == os.path.join(project_root, "user_languages.json")
    assert os.path.isfile(os.path.join(project_root, "main.py"))


def _failing_replace(src, dst):
    raise OSError(errno.EROFS, "Read-only file system")


def test_language_that_cannot_be_saved_stays_as_it_was(monkeypatch, bot_log):
    with open(tb._LANGUAGE_FILE, "wb") as f:
        f.write(b'{"7": "en"}')
    monkeypatch.setattr(tb.os, "replace", _failing_replace)
    bot = _MenuBot()

    query = _press_language("en", language_code="zh-hant", bot=bot)

    assert query.edits == ["⚠️ <b>語言設定沒有儲存</b>\n請稍後再試一次。"]
    assert _help_title(language_code="zh-hant") == _HELP_ZH
    with open(tb._LANGUAGE_FILE, "rb") as f:
        assert f.read() == b'{"7": "en"}'
    assert _levels(bot_log).count(logging.ERROR) == 1
    assert bot.calls == []


def test_language_save_failure_is_reported_in_english_to_an_english_user(monkeypatch):
    monkeypatch.setattr(tb.os, "replace", _failing_replace)

    query = _press_language("zh", language_code="en")

    assert query.edits == ["⚠️ <b>Language setting was not saved</b>\nPlease try again later."]
    assert _help_title(language_code="en") == _HELP_EN


def test_missing_language_file_is_not_a_warning_and_is_not_created(monkeypatch, bot_log):
    _create_bot(monkeypatch)

    assert logging.WARNING not in _levels(bot_log)
    assert not os.path.exists(tb._LANGUAGE_FILE)


@pytest.mark.parametrize(
    "content", ["{not json", "[]", '{"42": "fr"}', '{"abc": "en"}', None],
    ids=["not-json", "not-an-object", "unknown-language", "non-numeric-id", "a-folder"],
)
def test_broken_language_file_is_ignored_whole_and_does_not_stop_startup(monkeypatch, bot_log, content):
    if content is None:
        os.mkdir(tb._LANGUAGE_FILE)
    else:
        with open(tb._LANGUAGE_FILE, "w", encoding="utf-8") as f:
            f.write(content)

    _create_bot(monkeypatch)

    assert _help_title(42) == _HELP_ZH
    assert _levels(bot_log).count(logging.WARNING) == 1
    if content is not None:
        with open(tb._LANGUAGE_FILE, encoding="utf-8") as f:
            assert f.read() == content


def test_first_choice_after_a_broken_language_file_replaces_it(monkeypatch):
    import json

    with open(tb._LANGUAGE_FILE, "w", encoding="utf-8") as f:
        f.write("{not json")
    _create_bot(monkeypatch)

    query = _press_language("en")

    assert query.edits == [_LANGUAGE_SET_EN]
    with open(tb._LANGUAGE_FILE, encoding="utf-8") as f:
        assert json.load(f) == {"42": "en"}


# --- Command menus: two defaults, and one of their own for whoever chose a language ---


def _run_startup_registration(monkeypatch, bot):
    """create_bot, then run what it registers at startup against the given bot."""
    app = _create_bot(monkeypatch)

    async def scenario():
        application = SimpleNamespace(bot=bot, bot_data={})
        await app.post_init(application)
        application.bot_data["cleanup_task"].cancel()

    asyncio.run(scenario())


def _write_language_file(content):
    with open(tb._LANGUAGE_FILE, "w", encoding="utf-8") as f:
        f.write(content)


def test_startup_registers_the_two_default_command_menus(monkeypatch):
    bot = _MenuBot()
    _run_startup_registration(monkeypatch, bot)

    assert sorted(bot.calls, key=lambda call: call[2] or "") == [
        (tt.BOT_COMMANDS["en"], None, None),
        (tt.BOT_COMMANDS["zh"], None, "zh"),
    ]


def test_language_button_registers_the_pressers_own_command_menu():
    bot = _MenuBot()
    _press_language("en", bot=bot)
    _press_language("zh", bot=bot)

    assert bot.calls == [(tt.BOT_COMMANDS["en"], 42, None), (tt.BOT_COMMANDS["zh"], 42, None)]


def test_language_is_set_even_when_the_command_menu_cannot_be_registered(bot_log):
    import json

    query = _press_language("en", language_code="zh-hant", bot=_MenuBot(fail_chat=True))

    assert query.edits == [_LANGUAGE_SET_EN]
    assert _help_title(language_code="zh-hant") == _HELP_EN
    with open(tb._LANGUAGE_FILE, encoding="utf-8") as f:
        assert json.load(f) == {"42": "en"}
    assert _levels(bot_log).count(logging.WARNING) == 1


def test_startup_registers_a_command_menu_for_everyone_who_chose(monkeypatch):
    _write_language_file('{"42": "en", "7": "zh"}')
    bot = _MenuBot()
    _run_startup_registration(monkeypatch, bot)

    assert len(bot.calls) == 4
    assert bot.calls[:2] == [(tt.BOT_COMMANDS["en"], None, None), (tt.BOT_COMMANDS["zh"], None, "zh")]
    assert sorted(bot.calls[2:], key=lambda call: call[1]) == [
        (tt.BOT_COMMANDS["zh"], 7, None), (tt.BOT_COMMANDS["en"], 42, None),
    ]


def test_startup_goes_on_when_one_users_command_menu_cannot_be_registered(monkeypatch, bot_log):
    _write_language_file('{"42": "en", "7": "zh"}')
    bot = _MenuBot(fail_chat=42)
    _run_startup_registration(monkeypatch, bot)

    assert bot.calls == [
        (tt.BOT_COMMANDS["en"], None, None),
        (tt.BOT_COMMANDS["zh"], None, "zh"),
        (tt.BOT_COMMANDS["zh"], 7, None),
    ]
    assert _levels(bot_log).count(logging.WARNING) == 1


# --- A job keeps the language it was received in; everything else follows the asker ---


class _LoopDocMessage(_DocMessage):
    """Also remembers the event loop, so the fake transcription's worker thread can run a handler on it."""

    async def reply_text(self, text, reply_markup=None):
        self.loop = asyncio.get_running_loop()
        return await super().reply_text(text, reply_markup)


def _on_loop(message, coroutine):
    """Run a handler on the bot's event loop from the worker thread and wait for it."""
    return asyncio.run_coroutine_threadsafe(coroutine, message.loop).result(timeout=5)


def _hello(**fields):
    from src.transcriber import TranscriptResult

    return TranscriptResult(text="你好", formatted_text="你好", language="zh", **fields)


def _english():
    return _fake_user(language_code="en")


def test_job_keeps_its_language_when_the_sender_switches_midway(monkeypatch):
    from src.modal_remote import RemoteGpuStatus

    message = _LoopDocMessage()
    status = _fake_update(language_code="zh-hant")

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        _send_stage(on_progress, "轉檔")
        press = _fake_callback_update("lang:en", language_code="zh-hant")
        _on_loop(message, tb.handle_language_callback(press, _fake_context()))
        _send_stage(on_progress, "語音辨識")
        return _hello()

    async def ask_status():
        await tb.cmd_status(status, None)

    model = _GpuStatusModel(RemoteGpuStatus("idle", containers=0))
    _run_audio(
        monkeypatch, model, fake_transcribe, message=message, after=ask_status,
        user=_fake_user(language_code="zh-hant"),
    )
    second = _run_audio(
        monkeypatch, model, lambda *a, **k: _hello(), file_name="b.m4a",
        user=_fake_user(language_code="zh-hant"),
    )

    edits = message.sent[0].edits
    assert any("→ 語音辨識" in e for e in edits)
    assert not any("Transcri" in e for e in edits)
    assert edits[-1].startswith("✅ <b>轉錄完成</b>　a.m4a")
    assert message.documents == ["a_逐字稿.txt"]
    assert message.captions == ["逐字稿：a.m4a"]
    assert status.message.replies[0].startswith("<b>Status</b>")
    assert second.replies[0].startswith("<b>Receiving</b>　b.m4a")


def test_english_job_is_english_from_receipt_to_transcript(monkeypatch):
    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        for stage in ("轉檔", "語音辨識 第 1／2 段"):
            _send_stage(on_progress, stage)
        return _hello()

    message = _run_audio(monkeypatch, _RemoteModel(), fake_transcribe, user=_english())

    assert message.replies == ["<b>Receiving</b>　a.m4a\nDownloading and checking the file…"]
    edits = message.sent[0].edits
    conversion = next(i for i, e in enumerate(edits) if "→ Conversion" in e)
    recognition = next(i for i, e in enumerate(edits) if "→ Speech recognition　▱▱ 1/2" in e)
    assert conversion < recognition
    assert edits[-1].startswith("✅ <b>Transcription complete</b>　a.m4a")
    assert "Audio length: 5 sec" in edits[-1].splitlines()
    assert message.documents == ["a_transcript.txt"]
    assert message.captions == ["Transcript: a.m4a"]


def test_stop_reply_follows_the_presser_and_the_stopped_file_keeps_its_own_language(monkeypatch):
    from src.transcriber import TranscriptionCancelled

    message = _LoopDocMessage()
    menu = _fake_update(user_id=2, language_code="en")
    pressed = {}

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        _on_loop(message, tb.cmd_stop(menu, _fake_context([])))
        (button,) = menu.message.reply_markups[0].inline_keyboard[0]
        pressed["label"] = button.text
        press = _fake_callback_update(button.callback_data, user_id=2, language_code="en")
        _on_loop(message, tb.handle_stop_callback(press, _fake_context()))
        pressed["result"] = press.callback_query.edits
        raise TranscriptionCancelled("stop")

    _run_audio(monkeypatch, _RemoteModel(), fake_transcribe, message=message, user=_fake_user(1))

    assert menu.message.replies == ["<b>Which file should I stop?</b>"]
    assert pressed["label"] == "a.m4a (transcribing)"
    assert pressed["result"] == [
        "Stop requested: a.m4a\nThe file being transcribed will stop within a few seconds."
    ]
    assert message.sent[0].edits[-1] == "<b>已取消</b>　a.m4a"


def _raising(error):
    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        raise error

    return fake_transcribe


def _must_not_transcribe(*args, **kwargs):
    pytest.fail("must not transcribe")


def test_english_user_never_sees_chinese_on_any_path(monkeypatch, tmp_path):
    from src.modal_remote import RemoteGpuStatus
    from src.transcriber import TranscriptionCancelled, TranscriptResult

    def staged(model, path, config, cancel_event=None, on_progress=None):
        for stage in ("上傳中（12.34 MB）", "等待 GPU 啟動", "轉檔", "人聲分離", "語音辨識 第 1／2 段"):
            _send_stage(on_progress, stage)
        return _hello()

    def stopped_at_the_end(model, path, config, cancel_event=None, on_progress=None):
        cancel_event.set()
        return _hello()

    def send(transcribe, **kwargs):
        return _run_audio(monkeypatch, _RemoteModel(), transcribe, user=_english(), **kwargs)

    def english_update(user_id=42):
        return _fake_update(user_id, "en")

    # Every ending of a job
    send(staged)
    send(_raising(TranscriptionCancelled("stop")))
    send(stopped_at_the_end)
    send(lambda *a, **k: TranscriptResult())
    send(_raising(RuntimeError("boom")))
    send(_unreadable_transcribe)
    send(lambda *a, **k: _hello(audio_damaged=True))
    send(lambda *a, **k: _hello(audio_damaged=[(31.2, 36.5)]))
    monkeypatch.setattr(tb, "_probe_duration_sec", lambda path: 18120.0)
    send(_must_not_transcribe, probe=False)
    send(
        _must_not_transcribe, file_name="a.mov", tmp_path=tmp_path,
        local_path="videos/file_7.mov", video=True, extract=_no_audio_extract,
    )

    # Stopped before the download
    for config, megabytes in ((AppConfig(), 25), (_local_config(tmp_path), 2100)):
        monkeypatch.setattr(tb, "_config", config)
        asyncio.run(tb._process_audio(
            english_update(), SimpleNamespace(), "f", "a.m4a", megabytes * 1024 * 1024
        ))
    monkeypatch.setattr(tb, "_config", AppConfig())
    for file_name in ("notes.pdf", None):
        update = english_update()
        update.message.document = SimpleNamespace(file_name=file_name, file_id="f", file_size=1)
        asyncio.run(tb.handle_document(update, _fake_context()))
    monkeypatch.setattr(tb, "_config", None)
    asyncio.run(tb._process_audio(english_update(), SimpleNamespace(), "f", "a.m4a", 5))
    _whitelist_only_1(monkeypatch)
    update = _receive_update("voice", "voice.ogg", user_id=999)
    update.effective_user.language_code = "en"
    asyncio.run(tb.handle_voice(update, _fake_context()))
    outsider = _fake_callback_update(f"stop:{tb._STOP_MENU_NONCE}:1", user_id=999, language_code="en")
    asyncio.run(tb.handle_stop_callback(outsider, _fake_context()))

    # /start, /help, /status
    monkeypatch.setattr(tb, "_config", AppConfig())
    for command in (tb.cmd_start, tb.cmd_help):
        asyncio.run(command(english_update(), _fake_context()))
    snapshot = RemoteGpuStatus(
        "snapshot", csv_row="NVIDIA L40S, 18636, 46068, 87, 41", age_sec=12, ram_used_mb=6144
    )
    _status_reply(monkeypatch, _GpuStatusModel(RemoteGpuStatus("idle", containers=0)), language_code="en")
    _status_reply(monkeypatch, _GpuStatusModel(RemoteGpuStatus("idle", containers=1)), language_code="en")
    _status_reply(monkeypatch, _GpuStatusModel(error=ConnectionError("down")), language_code="en")
    _status_reply(
        monkeypatch, _GpuStatusModel(RemoteGpuStatus("starting")), queue=["a.m4a"], language_code="en"
    )
    _status_in_slot(
        monkeypatch, ["語音辨識 第 3／8 段"], name="a.m4a", waiting=("b.m4a",), language_code="en",
        gpu=snapshot,
    )
    _status_in_slot(monkeypatch, name="a.m4a", language_code="en")

    # /stop
    def stop(queue, active=None, args=(), data=None):
        """Run /stop, or press the button with `data` (a function of the queue entries)."""
        entries = [tb._QueuedTranscription(display_name=name) for name in queue]
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque(entries))
        monkeypatch.setattr(tb, "_active_transcription_name", active)
        if data is None:
            return asyncio.run(tb.cmd_stop(english_update(), _fake_context(list(args))))
        press = _fake_callback_update(data(entries), language_code="en")
        asyncio.run(tb.handle_stop_callback(press, _fake_context()))

    nonce = tb._STOP_MENU_NONCE
    stop([])
    stop(["a.m4a", "b.m4a"], active="a.m4a")
    stop(["a.m4a", "b.m4a"], active="a.m4a", data=lambda e: f"stop:{nonce}:{e[0].seq}")
    stop(["a.m4a", "b.m4a"], active="a.m4a", data=lambda e: f"stop:{nonce}:{e[1].seq}")
    stop(["a.m4a", "b.m4a", "c.m4a"], active="a.m4a", data=lambda e: f"stop:{nonce}:all:{e[2].seq}")
    stop(["a.m4a", "b.m4a", "c.m4a"], active="a.m4a", args=["all"])
    stop(["a.m4a"], data=lambda e: f"stop:deadbeef:{e[0].seq}")
    stop(["a.m4a"], data=lambda e: f"stop:{nonce}:all:0")
    stop(["a.m4a"], data=lambda e: f"stop:{nonce}:0")

    assert len(_shown) > 60  # every path above showed something
    for text in _shown:
        fixed = text.replace("語言 / Language", "")
        assert not re.search("[\u3400-\u9fff：（）／、，。～｜]", fixed), text


def test_english_messages_escape_the_file_name(monkeypatch):
    from src.transcriber import TranscriptionCancelled

    evil, safe = "a<b>&c.m4a", "a&lt;b&gt;&amp;c.m4a"

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        _send_stage(on_progress, "人聲分離")
        return _hello()

    done = _run_audio(monkeypatch, _RemoteModel(), fake_transcribe, file_name=evil, user=_english())
    cancelled = _run_audio(
        monkeypatch, _RemoteModel(), _raising(TranscriptionCancelled("stop")), file_name=evil,
        user=_english(),
    )
    entry = tb._QueuedTranscription(display_name=evil)
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([entry]))
    monkeypatch.setattr(tb, "_active_transcription_name", evil)
    press = _fake_callback_update(f"stop:{tb._STOP_MENU_NONCE}:{entry.seq}", language_code="en")
    asyncio.run(tb.handle_stop_callback(press, _fake_context()))

    progress = next(e for e in done.sent[0].edits if "→ Vocal separation" in e)
    messages = [progress, done.sent[0].edits[-1], cancelled.sent[0].edits[-1], press.callback_query.edits[-1]]
    assert messages[1].startswith("✅ <b>Transcription complete</b>")
    assert messages[2].startswith("<b>Cancelled</b>")
    assert messages[3].startswith("Stop requested: ")
    for text in messages:
        assert safe in text and evil not in text


@pytest.mark.parametrize("ahead, counted", [(2, "2 files ahead"), (1, "1 file ahead")])
def test_english_queue_notice_counts_the_files_ahead(monkeypatch, ahead, counted):
    class _Bot:
        async def get_file(self, file_id, **kwargs):
            raise RuntimeError("the test ends at the download")

    async def scenario():
        monkeypatch.setattr(tb, "_config", AppConfig())
        monkeypatch.setattr(tb, "_queue_notice_lock", asyncio.Lock())
        waiting = [tb._QueuedTranscription(f"{i}.m4a") for i in range(ahead)]
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque(waiting))
        update = _fake_update(language_code="en")
        await tb._process_audio(update, SimpleNamespace(bot=_Bot()), "f", "voice.ogg", 5)
        return update.message.replies[0]

    assert asyncio.run(scenario()) == (
        f"<b>Queued</b>　voice.ogg\n{counted}. This one starts automatically when its turn comes."
    )


def test_english_transcript_file_is_named_after_the_upload(monkeypatch):
    def documents(file_name, user):
        return _run_audio(
            monkeypatch, _RemoteModel(), lambda *a, **k: _hello(), file_name=file_name, user=user,
        ).documents

    assert documents("a.m4a", _english()) == ["a_transcript.txt"]
    assert documents("voice.ogg", _english()) == ["voice_transcript.txt"]
    assert documents("a.m4a", _fake_user()) == ["a_逐字稿.txt"]


def test_english_file_too_large_replies(monkeypatch, tmp_path):
    def reply(config, megabytes):
        monkeypatch.setattr(tb, "_config", config)
        update = _fake_update(language_code="en")
        asyncio.run(tb._process_audio(update, SimpleNamespace(), "f", "a.m4a", megabytes * 1024 * 1024))
        return update.message.replies

    assert reply(_local_config(tmp_path), 2100) == [
        "⚠️ <b>File too large</b> (about 2100 MB)\n"
        "It is over the current download limit of 2000 MB.\n"
        "Please process this file in CLI mode instead."
    ]
    assert reply(AppConfig(), 25) == [
        "⚠️ <b>File too large</b> (about 25 MB)\n"
        "It is over the current download limit of 20 MB.\n"
        "Compress it at a lower bitrate and send it again (for example opus or m4a at 32-64 kbps; "
        "a 1-hour recording is about 15-28 MB), process the original file in CLI mode, "
        "or self-host a Bot API server to lift the limit (see docker-compose.yml)."
    ]


# --- English /status ---


def test_english_status_full_layout_with_current_step(monkeypatch):
    from src.modal_remote import RemoteGpuStatus

    gpu = RemoteGpuStatus(
        "snapshot", csv_row="NVIDIA L40S, 18636, 46068, 87, 41", age_sec=12, ram_used_mb=6144
    )
    lines = _status_in_slot(
        monkeypatch, ["語音辨識 第 3／8 段"], waiting=("b", "c"), language_code="en", gpu=gpu,
    )

    assert lines == [
        "<b>Status</b>",
        "",
        "Model: MOSS",
        "Transcribing: voice.ogg",
        "Step: Speech recognition 3/8",
        "Queued: 2 files",
        "",
        "GPU: NVIDIA L40S (updated 12 sec ago)",
        "VRAM: 18.2 / 45.0 GB (40%)",
        "Usage: 87% | Temperature: 41°C",
        "RAM: 6.0 / 16.0 GB (38%)",
    ]


def test_english_status_step_line_for_each_step(monkeypatch):
    stages = ["上傳中（12.34 MB）", "等待 GPU 啟動", "轉檔", "人聲分離", "語音辨識"]
    steps = [
        "Preparing", "Upload 12.34 MB", "GPU startup", "Conversion", "Vocal separation",
        "Speech recognition",
    ]
    for count, step in enumerate(steps):
        lines = _status_in_slot(monkeypatch, stages[:count], language_code="en")
        assert lines[2:4] == ["Transcribing: voice.ogg", f"Step: {step}"]


def test_english_status_preparing_idle_and_one_queued(monkeypatch):
    from src.modal_remote import RemoteGpuStatus

    model = _GpuStatusModel(RemoteGpuStatus("starting"))
    preparing = _status_reply(monkeypatch, model, queue=["voice.ogg"], language_code="en")
    idle = _status_reply(monkeypatch, model, language_code="en")
    one_queued = _status_in_slot(monkeypatch, name="a.ogg", waiting=("b.ogg",), language_code="en")

    assert "Preparing: voice.ogg" in preparing.splitlines()
    assert "Queued: no other files" in preparing.splitlines() and "Step:" not in preparing
    assert "Idle" in idle.splitlines() and "Queued" not in idle
    assert "Queued: 1 file" in one_queued


@pytest.mark.parametrize(
    "model, gpu_line",
    [
        (lambda status: _GpuStatusModel(status("starting")), "GPU: starting up"),
        (lambda status: _GpuStatusModel(status("idle", containers=1)), "GPU: idle (shuts down after 2 min idle)"),
        (lambda status: _GpuStatusModel(status("idle", containers=0)), "GPU: off (not billed)"),
        (lambda status: _GpuStatusModel(error=ConnectionError("down")), "GPU: status check failed (ConnectionError)"),
    ],
    ids=["starting", "idle", "off", "query-failed"],
)
def test_english_status_gpu_line_without_a_snapshot(monkeypatch, model, gpu_line):
    from src.modal_remote import RemoteGpuStatus

    lines = _status_reply(monkeypatch, model(RemoteGpuStatus), language_code="en").splitlines()

    assert lines[-1] == gpu_line
    assert "" not in lines and not any(line.startswith("RAM") for line in lines)


def test_english_status_of_the_local_engine_shows_this_machine(monkeypatch):
    _local_hardware(monkeypatch)

    lines = _status_reply(monkeypatch, object(), engine="local", language_code="en").splitlines()

    assert lines == [
        "<b>Status</b>",
        "",
        "Model: MOSS",
        "Idle",
        "",
        "GPU: NVIDIA GeForce RTX 4060",
        "VRAM: 2.1 / 8.0 GB (26%)",
        "Usage: 3% | Temperature: 45°C",
        "RAM: 3.0 / 7.0 GB (43%)",
    ]


# --- English jobs: only the damage marker of the transcript is translated ---


def test_english_transcript_translates_only_the_damage_marker(monkeypatch):
    from src.asr_base import ASRSegment
    from src.transcriber import TranscriptResult

    spoken = "[Speaker 1] [00:00 - 00:30]  你好"

    def transcript(user, formatted_text, audio_damaged):
        result = TranscriptResult(
            text="你好",
            formatted_text=formatted_text,
            language="zh",
            time_stamps=[ASRSegment(text="你好", start_time=0.0, end_time=30.0, speaker="Speaker 1")],
            audio_damaged=audio_damaged,
        )
        message = _run_audio(
            monkeypatch, _RemoteModel(), lambda *a, **k: result, message=_ContentDocMessage(), user=user,
        )
        return message.contents, message.sent[0].edits[-1], result

    marked = f"{spoken}\n[00:31 - 00:37]（這段聲音損壞，無法辨識）"
    zh_file, zh_summary, _ = transcript(_fake_user(), marked, [(31.2, 36.5)])
    en_file, en_summary, en_result = transcript(_english(), marked, [(31.2, 36.5)])

    assert zh_file == [marked + "\n"]
    assert en_file == [
        f"{spoken}\n[00:31 - 00:37] (this part of the audio is damaged and could not be transcribed)\n"
    ]
    assert "字數：2 字" in zh_summary.splitlines()
    assert "Characters: 2" in en_summary.splitlines()
    assert en_result.formatted_text == marked

    intact_zh, _, _ = transcript(_fake_user(), spoken, False)
    intact_en, _, _ = transcript(_english(), spoken, False)
    assert intact_en == intact_zh == [spoken + "\n"]
