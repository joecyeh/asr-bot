"""
Telegram Bot module.

Receives the audio files and videos users upload (a video's audio track is extracted
locally first), runs speech recognition and sends back the transcript.
"""

import asyncio
import itertools
import json
import os
import uuid
import shutil
import subprocess
import tempfile
import threading
from collections import deque
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from time import monotonic

from telegram import (
    BotCommand,
    BotCommandScopeChat,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Update,
)
from telegram.constants import ParseMode
from telegram.error import TelegramError
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    Defaults,
    MessageHandler,
    filters,
)

from .audio_utils import (
    AUDIO_INPUT_FORMATS,
    DamagedAudioError,
    NoAudioTrackError,
    _stderr_tail,
    cleanup_stale_temp_files,
    cleanup_temp_files,
    extract_audio_track,
    is_supported_audio,
    is_video_file,
)
from .config import AppConfig
from .gpu_status import format_gpu_rows, format_ram_line, query_nvidia_smi, read_meminfo_mb
from .logger import get_logger
from . import telegram_text as tt
from .remote_contract import CONTAINER_MEMORY_MB, SCALEDOWN_WINDOW_SEC
from .transcriber import DAMAGE_MARK, TranscriptionCancelled, TranscriptResult, transcribe_file


# Model instance (injected by setup_bot)
_model = None
_config = None

# Telegram Bot API file limits (MB): the official cloud getFile download limit is 20MB;
# a local server has no official download limit, but this project sets a 2000MB input
# safety cap.
_TELEGRAM_MAX_FILE_MB = 20
_LOCAL_API_MAX_FILE_MB = 2000


def _max_file_mb() -> int:
    if _config and _config.telegram_api_base_url:
        return _LOCAL_API_MAX_FILE_MB
    return _TELEGRAM_MAX_FILE_MB


# Fixed working directory inside the self-hosted server's container (aiogram image)
_CONTAINER_API_DIR = "/var/lib/telegram-bot-api"


def _redact_token(text: str) -> str:
    """
    Replace the bot token with <token>: the shared directory's per-bot folder is named
    after the token, so every shared path must go through this before a log or an exception.
    """
    token = _config.telegram_bot_token if _config else ""
    return text.replace(token, "<token>") if token else text


def _resolve_local_file_path(file_path: str | None) -> str | None:
    """
    Self-hosted local mode: getFile returns an absolute path inside the container;
    map it to the path in the host's shared directory.

    Returns a host path that can be read directly; outside local mode (cloud URL /
    relative path) returns None and leaves it to the HTTP download. In local mode a
    failed mapping raises at once: the server offers no HTTP file download then, so a
    fallback would only 404 again, and a clear configuration error is easier to debug.
    """
    if not file_path or not _config or not _config.telegram_local_dir:
        return None
    # When PTB's get_file() finds the path missing on the host, it wraps it into a full
    # URL "<base_file_url>//var/lib/telegram-bot-api/...", so search instead of matching
    # the start; the directory boundary avoids false matches such as ...-evil
    marker = _CONTAINER_API_DIR + "/"
    idx = file_path.find(marker)
    if idx == -1:
        return None
    container_path = file_path[idx:]
    host_path = _config.telegram_local_dir + container_path[len(_CONTAINER_API_DIR):]
    if not os.path.isfile(host_path):
        raise FileNotFoundError(
            f"Self-hosted local mode file mapping failed: {_redact_token(host_path)} does not exist. "
            "Check that the docker-compose mount directory matches TELEGRAM_LOCAL_DIR in .env."
        )
    return host_path

# Serialize ASR inference so several users cannot trigger a GPU OOM at once.
_transcribe_lock = asyncio.Lock()
# Receipt notices are serialized too, so Telegram API latency cannot show "前面 3 件"
# before "前面 2 件". This lock covers only the short reply_text, not the download or
# the transcription.
_queue_notice_lock = asyncio.Lock()


# /stop buttons identify queue entries by seq (display_name may repeat)
_queue_seq = itertools.count(1)
# Stop buttons carry this run's nonce: seq restarts from 1 after a restart, and without
# the nonce a button left in an old message would stop a new job with the same number
_STOP_MENU_NONCE = uuid.uuid4().hex[:8]


@dataclass(eq=False)
class _QueuedTranscription:
    """A FIFO transcription place, reserved as soon as the update arrives."""

    display_name: str
    turn: asyncio.Event = field(default_factory=asyncio.Event)
    seq: int = field(default_factory=lambda: next(_queue_seq))
    # Cooperative cancel flag for /stop: a queued entry is skipped when its turn comes;
    # for the running one the client cancels the remote job at its next poll (about
    # 2 s), or once the upload finishes, and raises TranscriptionCancelled
    cancel_event: threading.Event = field(default_factory=threading.Event)


# An entry stays in the deque from when its update arrives until the transcription ends
# or the request fails or is cancelled early, so downloads can run in parallel but a
# file received later cannot overtake by downloading faster.
_transcription_queue: deque[_QueuedTranscription] = deque()
_active_transcription_name: str | None = None
# Status message object of the file being transcribed: /status reads the current step
# from it
_active_status: "_TranscriptionStatus | None" = None


def _probe_duration_sec(path: str) -> float | None:
    """
    Get the audio length (seconds) with ffprobe.

    Returns None when it cannot (no ffprobe, a damaged file, etc.), without stopping
    the transcription.
    """
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-format_whitelist", AUDIO_INPUT_FORMATS,
                "-show_entries", "format=duration",
                "-of", "csv=p=0",
                path,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return float(proc.stdout.strip())
    except Exception:
        return None


async def _edit_transcription_status(processing_msg, text: str) -> None:
    """Best-effort update of the queue / transcription status; a transient Telegram error must not drop the audio."""
    try:
        await processing_msg.edit_text(text)
    except Exception as e:
        _get_logger().warning(f"Updating the transcription status failed; still processing the audio: {e}")


class _TranscriptionStatus:
    """
    A job's in-progress message: remote stage edits and the final message share one
    lock.

    Sending the final message sets finished, and any stage edit arriving after that is
    skipped; a stage edit already in flight finishes first and the final message comes
    after it, so a late stage can never overwrite the final message.

    The message is the step list, redrawn on every new stage, in the language the
    job was received in: a background edit has no update to read the sender's
    language from, and one message must not change language halfway.
    """

    def __init__(self, message, display_name: str, lang: str = "zh"):
        self._message = message
        self._display_name = display_name
        self._lang = lang
        self._lock = asyncio.Lock()
        self._finished = False
        self.duration_sec: float | None = None
        self.started_at: float | None = None  # when this file took the transcription slot
        self._plan: list[str] = []
        self._events: list[tuple[str, float, str | None]] = []

    def _render(self) -> str:
        return tt.render_progress(
            self._display_name, self._plan, self._events, self.duration_sec, self._lang
        )

    def step_label(self, lang: str = "zh") -> str | None:
        """The current step for the /status step line, in the asker's language; None before any stage."""
        return tt.progress_step_label(self._events, lang)

    async def begin(self, enable_vocal_separation: bool, engine: str = "modal") -> None:
        """Take the transcription slot and lay out the step list of the engine."""
        self.started_at = monotonic()
        async with self._lock:
            if self._finished:
                return
            self._plan = tt.progress_plan(enable_vocal_separation, engine)
            await _edit_transcription_status(self._message, self._render())

    async def stage(self, text: str, run=None, at: float | None = None) -> None:
        # Take the time before the lock: it may still be waiting on the previous Telegram
        # edit, and that wait must not count toward the previous step's time
        # The progress callback passes its own time, so scheduling delay is not counted either
        if at is None:
            at = monotonic()
        async with self._lock:
            if self._finished:
                return
            self._events.append((text, at, run))
            await _edit_transcription_status(self._message, self._render())

    async def finish(self, text: str) -> None:
        """Send the final message (done / cancelled / error / no speech, etc.); exceptions propagate as usual."""
        async with self._lock:
            self._finished = True
            await self._message.edit_text(text)


def _remote_progress_callback(status: _TranscriptionStatus):
    """
    Progress callback for the remote engine (called on the worker thread): drops
    repeats and schedules the edit on the event loop.

    Returns the scheduled concurrent future (the caller may wait on it; the
    transcription itself does not).
    """
    loop = asyncio.get_running_loop()
    last = {"key": None}

    def on_progress(text: str, run=None):
        # Only a repeat within one container run is dropped: a rerun's first stage
        # often repeats the last text and must still reach the step list
        if (run, text) == last["key"]:
            return None
        last["key"] = (run, text)
        return asyncio.run_coroutine_threadsafe(status.stage(text, run, monotonic()), loop)

    return on_progress


def _display_file_name(file_name: str | None) -> str:
    """Make a short file name for Telegram status messages, without the path or control characters."""
    name = (file_name or "voice.ogg").replace("\\", "/").rsplit("/", 1)[-1]
    name = " ".join(name.split()) or "voice.ogg"
    return name if len(name) <= 120 else name[:117] + "..."


def _enqueue_transcription(display_name: str) -> tuple[_QueuedTranscription, int]:
    """Enqueue in the order the handlers receive updates; returns the entry and how many were ahead when it joined."""
    entry = _QueuedTranscription(display_name=display_name)
    if _shutting_down:
        # During shutdown the framework still dispatches messages already in update_queue:
        # mark them cancelled at once and submit no new job
        entry.cancel_event.set()
    ahead = len(_transcription_queue)
    _transcription_queue.append(entry)
    if ahead == 0:
        entry.turn.set()
    return entry, ahead


def _finish_queue_entry(entry: _QueuedTranscription) -> None:
    """Remove the entry safely; if it was at the head, wake the next one at once. Safe to call repeatedly."""
    try:
        was_head = _transcription_queue[0] is entry
        _transcription_queue.remove(entry)
    except (IndexError, ValueError):
        return
    if was_head and _transcription_queue:
        _transcription_queue[0].turn.set()


async def _send_queue_notice(update: Update, entry: _QueuedTranscription, lang: str = "zh"):
    """Send the receipt notice in queue order; returns the Telegram message to edit later."""
    async with _queue_notice_lock:
        # If an earlier entry was rejected or cancelled while waiting for the notice, use
        # the actual position at the time of sending.
        ahead = list(_transcription_queue).index(entry)
        notice = (
            tt.queued(entry.display_name, ahead, lang) if ahead
            else tt.receiving(entry.display_name, lang)
        )
        return await update.message.reply_text(notice)


@asynccontextmanager
async def _transcription_slot(status: _TranscriptionStatus, entry: _QueuedTranscription):
    """
    Wait until the entry is at the head of the queue, then take the single ASR
    transcription slot.

    The FIFO entry is created before the download, so the actual transcription order
    does not depend on file size or download speed. The lock stays as a second
    safeguard; normally the next entry is woken only after the previous one releases it.
    """
    global _active_transcription_name, _active_status
    acquired = False

    try:
        await entry.turn.wait()
        await _transcribe_lock.acquire()
        acquired = True
        _active_transcription_name = entry.display_name
        _active_status = status
        await status.begin(
            enable_vocal_separation=bool(_config and _config.enable_vocal_separation),
            engine=_config.asr_engine if _config else "modal",
        )
        yield
    finally:
        if acquired:
            _active_transcription_name = None
            _active_status = None
            _transcribe_lock.release()
        _finish_queue_entry(entry)


async def _run_transcription_worker(
    temp_input: str,
    cancel_event: threading.Event | None = None,
    status: _TranscriptionStatus | None = None,
) -> TranscriptResult:
    """
    Run the synchronous transcription on a worker thread; when the handler is
    cancelled, still wait for the worker to really finish.

    `asyncio.to_thread` can only cancel the coroutine awaiting it, not a thread that
    has started. Leaving `_transcription_slot` right after a cancel would let the next
    file in while the previous one still uses the GPU. So shield keeps the worker
    going, and the cancel is passed back to the caller and the lock released only
    after it finishes.

    With a status message, the progress callback is always passed so each stage
    shows up in the step list.
    """
    extra = {}
    if status is not None:
        extra["on_progress"] = _remote_progress_callback(status)
    worker_task = asyncio.create_task(
        asyncio.to_thread(
            transcribe_file, _model, temp_input, _config, cancel_event, **extra
        )
    )
    try:
        return await asyncio.shield(worker_task)
    except asyncio.CancelledError as cancelled:
        # Shutdown or restart: stop the worker first, which cancels the GPU job so it
        # stops billing
        if cancel_event is not None:
            cancel_event.set()
        # Shutdown may cancel the handler repeatedly; however many times, the GPU lock
        # must not be released early.
        while not worker_task.done():
            try:
                await asyncio.shield(worker_task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break

        # Retrieve and log the worker's exception so no "Task exception was never
        # retrieved" is left; to the caller it is still the original handler cancellation.
        if worker_task.done() and not worker_task.cancelled():
            try:
                worker_task.result()
            except TranscriptionCancelled:
                # the expected result of /stop, not an error
                _get_logger().info("Background transcription stopped after the handler was cancelled (/stop or shutdown)")
            except Exception:
                _get_logger().error(
                    "Background transcription ended with an error after the handler was cancelled", exc_info=True
                )
            except BaseException:
                pass
        raise cancelled


def _duration_limit_message(
    display_name: str, duration_sec: float | None, config, lang: str = "zh"
) -> str | None:
    """The rejection message when over the length limit; None when within it or when the length is unknown (None)."""
    limit = config.max_audio_duration_sec if config else 14400.0
    if duration_sec is None or duration_sec <= limit:
        return None
    return tt.too_long(display_name, duration_sec, limit, lang)


def _get_logger():
    global _config
    level = _config.log_level if _config else "INFO"
    return get_logger(__name__, level)


# Interface language each user chose with /language: a JSON object of Telegram user ID
# -> "zh" or "en" in the project root (found from this file's location, so the host and
# the container read the same file, whatever the working directory)
_LANGUAGE_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "user_languages.json"
)
_user_languages: dict[int, str] = {}


def _load_user_languages() -> dict[int, str]:
    """
    Read the language file. A missing file means nobody has chosen; one that cannot be
    read or holds anything but user ID -> zh / en is ignored whole, with a warning, and
    left as it is until the next choice replaces it.
    """
    try:
        with open(_LANGUAGE_FILE, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or not all(
            key.isascii() and key.isdigit() and value in ("zh", "en") for key, value in data.items()
        ):
            raise ValueError("its content is not user ID -> zh / en")
        return {int(key): value for key, value in data.items()}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError) as e:
        _get_logger().warning(f"Ignoring the language file: {e}")
        return {}


def _save_user_language(user_id: int, lang: str) -> None:
    """
    Write every choice to a temp file next to the language file and replace the file
    with it, so a process killed midway never leaves half a file; the choice counts only
    once that worked. Nothing awaits in here, so two handlers cannot interleave.
    """
    chosen = {**_user_languages, user_id: lang}
    temp_path = _LANGUAGE_FILE + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump({str(key): value for key, value in chosen.items()}, f)
    os.replace(temp_path, _LANGUAGE_FILE)
    _user_languages[user_id] = lang


def _user_lang(user) -> str:
    """
    The user's interface language, "zh" or "en": what they chose with /language, else
    what their Telegram app reports (zh…, empty or missing: zh; anything else: en).
    """
    if user is None:
        return "zh"
    chosen = _user_languages.get(user.id)
    if chosen:
        return chosen
    code = user.language_code or ""
    return "zh" if not code or code.lower().startswith("zh") else "en"


async def _reject_if_unauthorized(update: Update) -> bool:
    """Whitelist check: when TELEGRAM_ALLOWED_USER_IDS is not empty, reject every user not on it."""
    allowed = _config.telegram_allowed_user_ids if _config else frozenset()
    if not allowed:
        return False
    user = update.effective_user
    if user is not None and user.id in allowed:
        return False
    _get_logger().warning(
        f"Unauthorized user {user.id if user else '(unknown)'}: audio request rejected"
    )
    await update.message.reply_text(tt.UNAUTHORIZED[_user_lang(user)])
    return True


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /start command."""
    logger = _get_logger()
    user = update.effective_user
    logger.info(f"User {user.id} ({user.full_name}) started the bot")

    await update.message.reply_text(tt.START_TEXT[_user_lang(user)])


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /help command."""
    await update.message.reply_text(tt.HELP_TEXT[_user_lang(update.effective_user)])


def _command_menu(lang: str) -> list[BotCommand]:
    return [BotCommand(cmd, desc) for cmd, desc in tt.BOT_COMMANDS[lang]]


async def _register_user_command_menu(bot, user_id: int, lang: str) -> None:
    """
    Give someone who chose a language a command menu of their own in it: Telegram
    prefers the menu of a chat over the default ones it picks by app language, and a
    private chat's ID is the user's ID.

    A failure only leaves the / menu in the other language (the messages themselves are
    right), so it is logged and not retried; the next startup registers it again.
    """
    try:
        await bot.set_my_commands(_command_menu(lang), scope=BotCommandScopeChat(chat_id=user_id))
    except TelegramError as e:
        _get_logger().warning(f"Registering the command menu of user {user_id} failed: {e}")


async def cmd_language(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /language command: show the two language buttons."""
    if await _reject_if_unauthorized(update):
        return
    keyboard = InlineKeyboardMarkup([[
        InlineKeyboardButton(label, callback_data=f"lang:{lang}")
        for label, lang in tt.LANGUAGE_BUTTONS
    ]])
    await update.message.reply_text(tt.LANGUAGE_MENU, reply_markup=keyboard)


async def handle_language_callback(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """
    Handle a language button (data: lang:zh or lang:en): set the language of whoever
    pressed it, not of whoever asked for the menu.

    The data names nothing that changes between runs, so a menu left from before a
    restart still works.
    """
    logger = _get_logger()
    query = update.callback_query
    user = update.effective_user

    allowed = _config.telegram_allowed_user_ids if _config else frozenset()
    if allowed and (user is None or user.id not in allowed):
        logger.warning(
            f"Unauthorized user {user.id if user else '(unknown)'}: language request rejected"
        )
        await query.answer(tt.UNAUTHORIZED[_user_lang(user)], show_alert=True)
        return

    await query.answer()
    lang = query.data.split(":")[1]
    try:
        _save_user_language(user.id, lang)
    except OSError as e:
        logger.error(f"Saving the language choice of user {user.id} failed: {e}")
        await query.edit_message_text(tt.LANGUAGE_NOT_SAVED[_user_lang(user)])
        return
    await _register_user_command_menu(context.bot, user.id, lang)
    await query.edit_message_text(tt.LANGUAGE_SET[lang])


# Engine names shown to users; what they see never mentions Modal, the cloud or "local"
_ENGINE_DISPLAY = {"modal": "MOSS", "local": "MOSS"}


def _engine_display(engine: str) -> str:
    return _ENGINE_DISPLAY.get(engine.lower(), engine)


def _remote_gpu_status_text(query, lang: str = "zh") -> str:
    """The remote engine's GPU lines; to users it is just the GPU, so the text never mentions the cloud or Modal."""
    try:
        status = query()
        if status.kind == "snapshot":
            text = format_gpu_rows(
                status.csv_row, name_suffix=tt.gpu_snapshot_age(status.age_sec, lang), lang=lang
            )
            if status.ram_used_mb is not None:
                text += "\n" + format_ram_line(status.ram_used_mb, CONTAINER_MEMORY_MB, lang)
            return text
    except Exception as e:
        return tt.gpu_query_failed(type(e).__name__, lang)
    if status.kind == "starting":
        return tt.GPU_STARTING[lang]
    if status.containers:
        return tt.gpu_idle(SCALEDOWN_WINDOW_SEC // 60, lang)
    return tt.GPU_OFF[lang]


_LOCAL_GPU_QUERY_TIMEOUT_SEC = 10


def _local_hardware_status_text(lang: str) -> str:
    """
    The local engine's GPU lines and RAM line: this machine as it is now, one block per
    card, the same whether a file is running or not. No "N 秒前更新" and none of the
    remote states (starting, idle, off).
    """
    try:
        text = format_gpu_rows(query_nvidia_smi(timeout_sec=_LOCAL_GPU_QUERY_TIMEOUT_SEC), lang=lang)
    except Exception as e:
        text = tt.gpu_query_failed(type(e).__name__, lang)
    try:
        used_mb, total_mb = read_meminfo_mb()
    except Exception:
        return text
    return text + "\n" + format_ram_line(used_mb, total_mb, lang)


def _hardware_status_text(engine: str, job_id, lang: str) -> str:
    """
    The /status GPU block and RAM line, always of the computer that transcribes the audio.

    local: this machine. Otherwise the GPU container that runs job_id; the bot host
    then runs no model, so its own GPU and RAM are never shown or read.
    """
    if engine == "local":
        return _local_hardware_status_text(lang)
    return _remote_gpu_status_text(lambda: _model.remote_gpu_status(job_id), lang)


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /status command: show the server's GPU / RAM status and the current model."""
    if await _reject_if_unauthorized(update):
        return

    lang = _user_lang(update.effective_user)
    engine = _config.asr_engine if _config else "(未知)"
    # Read the job with the lines below, with no await in between: the GPU query
    # starts later on a worker thread, when the slot may already hold another file.
    # The local engine has no remote job (its model has no active_job_id).
    active_name = _active_transcription_name
    job_id = None if engine == "local" else _model.active_job_id
    queue_size = len(_transcription_queue)

    if active_name:
        step = _active_status.step_label(lang) if _active_status is not None else None
        state = tt.status_state(active_name, active=True, step=step, lang=lang)
        waiting = max(0, queue_size - 1)
    elif queue_size:
        state = tt.status_state(_transcription_queue[0].display_name, active=False, lang=lang)
        waiting = max(0, queue_size - 1)
    else:
        state = tt.status_state(None, lang=lang)
        waiting = None

    # The query runs on a worker thread so the event loop is not blocked; the remote
    # one reads the job taken above, so the GPU block belongs to the file shown.
    gpu_text = await asyncio.to_thread(_hardware_status_text, engine, job_id, lang)

    await update.message.reply_text(
        tt.render_status(_engine_display(engine), state, waiting, gpu_text, lang)
    )


def _stop_keyboard(lang: str) -> InlineKeyboardMarkup | None:
    """Build the /stop buttons (one per file plus stop-all); None when the queue is empty."""
    entries = list(_transcription_queue)
    rows = []
    for idx, entry in enumerate(entries):
        active = idx == 0 and bool(_active_transcription_name)
        rows.append([
            InlineKeyboardButton(
                tt.stop_button(entry.display_name, active, lang),
                callback_data=f"stop:{_STOP_MENU_NONCE}:{entry.seq}",
            )
        ])
    if not rows:
        return None
    if len(rows) > 1:
        # Stop-all is bound to the largest seq when the menu was made: a button left in
        # an old menu must not cancel jobs queued after it
        max_seq = max(e.seq for e in entries)
        rows.append([
            InlineKeyboardButton(
                tt.STOP_ALL_BUTTON[lang],
                callback_data=f"stop:{_STOP_MENU_NONCE}:all:{max_seq}",
            )
        ])
    return InlineKeyboardMarkup(rows)


def _cancel_entries(target: str, max_seq: int | None = None, lang: str = "zh") -> str:
    """
    Set the cancel flags and return the result text, in the language of whoever asked.
    target is "all" or a seq string.

    max_seq: with target "all", only entries with seq <= max_seq are cancelled
    (the generation boundary of the button menu); None = no limit (a typed /stop all).

    Only sets flags and leaves the queue alone: a queued entry skips itself when its
    turn comes; for the running one the client cancels the remote job at its next
    poll (about 2 s), or once the upload finishes if it is still uploading.
    """
    entries = list(_transcription_queue)
    if not entries:
        return tt.NOTHING_TO_STOP[lang]
    if target == "all":
        hit = [
            e for e in entries if max_seq is None or e.seq <= max_seq
        ]
        if not hit:
            return tt.STOP_MENU_ALL_DONE[lang]
        for e in hit:
            e.cancel_event.set()
        return tt.stop_sent_all(len(hit), lang)
    for idx, e in enumerate(entries):
        if str(e.seq) == target:
            e.cancel_event.set()
            return tt.stop_sent(
                e.display_name, active=idx == 0 and bool(_active_transcription_name), lang=lang
            )
    return tt.STOP_ENTRY_GONE[lang]


async def cmd_stop(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    Handle the /stop command: stop transcriptions.

    - No argument: list buttons for the files in progress / queued (tapping one stops it).
    - /stop all: stop everything.
    """
    logger = _get_logger()
    if await _reject_if_unauthorized(update):
        return
    user = update.effective_user
    lang = _user_lang(user)

    if context.args:
        target = context.args[0].strip().lower()
        logger.info(
            f"User {user.id if user else '(unknown)'} asked to stop transcription: {target}"
        )
        await update.message.reply_text(_cancel_entries(target, lang=lang))
        return

    keyboard = _stop_keyboard(lang)
    if keyboard is None:
        await update.message.reply_text(tt.NOTHING_TO_STOP[lang])
        return
    await update.message.reply_text(tt.STOP_MENU[lang], reply_markup=keyboard)


async def handle_stop_callback(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Handle the /stop button callback (data: stop:<nonce>:<seq> or stop:<nonce>:all:<max_seq>)."""
    logger = _get_logger()
    query = update.callback_query

    allowed = _config.telegram_allowed_user_ids if _config else frozenset()
    user = update.effective_user
    if allowed and (user is None or user.id not in allowed):
        logger.warning(
            f"Unauthorized user {user.id if user else '(unknown)'}: stop request rejected"
        )
        await query.answer(tt.UNAUTHORIZED[_user_lang(user)], show_alert=True)
        return

    await query.answer()
    lang = _user_lang(user)
    # callback data format: stop:<nonce>:<seq> or stop:<nonce>:all:<max_seq>
    parts = (query.data or "").split(":")
    if len(parts) < 3 or parts[1] != _STOP_MENU_NONCE:
        # An old menu from before a restart: seq has been reset, so do not act on it
        await query.edit_message_text(tt.STOP_MENU_EXPIRED[lang])
        return
    if parts[2] == "all":
        max_seq = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else None
        target, limit = "all", max_seq
    else:
        target, limit = parts[2], None
    logger.info(
        f"User {user.id if user else '(unknown)'} asked to stop transcription with a button: {target}"
        + (f" (seq<={limit})" if limit else "")
    )
    await query.edit_message_text(_cancel_entries(target, max_seq=limit, lang=lang))


async def _process_audio(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    file_id: str,
    file_name: str | None = None,
    file_size: int | None = None,
    video: bool = False,
) -> None:
    """
    Download and process an audio file.

    Args:
        update: Telegram update object.
        context: Bot context.
        file_id: Telegram file ID.
        file_name: Original file name.
        file_size: File size (bytes), used to check the Bot API download limit up front.
        video: The file is a video (decided by the handler).
    """
    logger = _get_logger()
    global _model, _config

    # The sender's language now is this job's language for every message it sends, to
    # the end: the sender switching midway does not change a file already sent
    lang = _user_lang(update.effective_user)

    if _config is None:
        await update.message.reply_text(tt.NOT_READY[lang])
        return

    if await _reject_if_unauthorized(update):
        return

    # Download limit check up front: 20MB for the official cloud API; self-hosted mode
    # uses this project's 2000MB safety cap
    limit_mb = _max_file_mb()
    if file_size and file_size > limit_mb * 1024 * 1024:
        hint = (
            tt.TOO_LARGE_OFFICIAL_HINT
            if limit_mb == _TELEGRAM_MAX_FILE_MB
            else tt.TOO_LARGE_SELF_HOSTED_HINT
        )
        await update.message.reply_text(
            tt.too_large(file_size / 1024 / 1024, limit_mb, hint[lang], lang)
        )
        return

    processing_msg = None
    status = None
    temp_input = None
    temp_output = None
    shared_src = None  # original the server wrote to the shared directory (self-hosted local mode)
    downloaded = None  # a video downloaded over HTTP, before its audio track is extracted
    extraction_damaged = False  # the video's container was damaged; its track was still extracted
    display_name = _display_file_name(file_name)
    queue_entry, ahead = _enqueue_transcription(display_name)
    logger.info(f"Queued for transcription: {display_name} ({ahead} ahead)")

    try:
        # Receipt notices go out one by one in FIFO order, so concurrent API latency
        # cannot swap the order in which 2 and 3 are shown.
        processing_msg = await _send_queue_notice(update, queue_entry, lang)
        status = _TranscriptionStatus(processing_msg, display_name, lang)

        # 1. Download the file
        # In local mode the server fetches the whole file from Telegram before it
        # replies, and a large file exceeds PTB's default read_timeout of 5 seconds
        file = await context.bot.get_file(file_id, read_timeout=180)
        suffix = ".ogg"  # default (Telegram voice messages are usually ogg)
        if file_name:
            _, ext = os.path.splitext(file_name)
            if ext:
                suffix = ext

        local_path = _resolve_local_file_path(file.file_path)
        if local_path:
            # Self-hosted local mode: the server already wrote the file to the shared
            # directory. The original is registered before any await and always deleted
            # in finally, so a failed copy, extraction or transcription leaves no 2GB
            # file behind
            shared_src = local_path
        if video:
            if local_path:
                # Read the video straight from the shared directory, without a full copy
                src = local_path
            else:
                # Registered before the download starts, so finally removes a partial one
                temp_fd, downloaded = tempfile.mkstemp(suffix=suffix, prefix="tg_audio_")
                os.close(temp_fd)
                await file.download_to_drive(downloaded)
                src = downloaded
            # Only the extracted audio track goes on (extracted on a worker thread)
            logger.info(f"Extracting audio track from {_redact_token(src)}")
            try:
                temp_input = await asyncio.to_thread(extract_audio_track, src)
            except NoAudioTrackError:
                raise
            except Exception as e:
                # ffmpeg's stderr, TimeoutExpired, CalledProcessError and OSError all carry
                # the shared path; from None drops the chain, or the traceback prints it
                # again. Cancellation is a BaseException and passes through
                text = str(e)
                stderr = getattr(e, "stderr", None)
                if isinstance(stderr, str) and stderr:
                    # The reason ffprobe failed (e.g. moov atom not found) is only in its stderr
                    text += f"\n{_stderr_tail(stderr)}"
                raise RuntimeError(_redact_token(text)) from None
            extraction_damage = getattr(temp_input, "damage", "")
            if extraction_damage:
                # ffmpeg's text names the shared path, so it is logged here, redacted
                extraction_damaged = True
                logger.warning(
                    f"The video is partly damaged (audio track extraction): {_redact_token(extraction_damage)}"
                )
            if downloaded:
                # The bot's own download is not shared, so it goes as soon as the track is out
                os.remove(downloaded)
        else:
            temp_fd, temp_input = tempfile.mkstemp(suffix=suffix, prefix="tg_audio_")
            os.close(temp_fd)
            if local_path:
                # Copy on a worker thread, so copying a large file does not block the event loop
                try:
                    await asyncio.to_thread(shutil.copyfile, local_path, temp_input)
                except Exception as e:
                    raise RuntimeError(_redact_token(str(e))) from None  # OSError carries the shared path
            else:
                await file.download_to_drive(temp_input)
        logger.info(f"Downloaded audio file: {temp_input} ({file_name or 'voice'})")

        # Get the audio length (None on failure, which only affects the stats shown and
        # the limit check, without stopping the flow)
        duration_sec = await asyncio.to_thread(_probe_duration_sec, temp_input)
        status.duration_sec = duration_sec

        # Length limit: the whole file is decoded into RAM and a very long file would
        # exhaust memory, so stop it before the transcription queue
        limit_msg = _duration_limit_message(display_name, duration_sec, _config, lang)
        if limit_msg:
            logger.warning(
                f"Audio length {duration_sec:.0f}s is over the limit; transcription refused: {file_name or 'voice'}"
            )
            await status.finish(limit_msg)
            return

        # /stop check: if cancelled during the download, do not take the transcription slot
        if queue_entry.cancel_event.is_set():
            await status.finish(tt.cancelled(display_name, lang))
            return

        # Download and checks are done: only the time from here until this file's turn
        # counts as queueing
        ready_at = monotonic()

        # 2. Transcribe: run on a worker thread so synchronous inference does not block
        #    the bot's event loop (otherwise the bot would not answer anyone during a
        #    transcription); the lock runs one inference at a time
        async with _transcription_slot(status, queue_entry):
            # Cancelled by /stop while queued: skip it when its turn comes
            if queue_entry.cancel_event.is_set():
                await status.finish(tt.cancelled(display_name, lang))
                return
            # The engine named in the completion message
            engine_used = _config.asr_engine if _config else ""
            try:
                result = await _run_transcription_worker(
                    temp_input, queue_entry.cancel_event, status
                )
            except TranscriptionCancelled:
                logger.info(f"Transcription cancelled by /stop: {display_name}")
                await status.finish(tt.cancelled(display_name, lang))
                return
            # /stop can arrive after the client's last poll, while the finished result
            # is on its way back, so check once more before publishing: once a stop
            # was sent, no transcript goes out (as the stop reply promised)
            if queue_entry.cancel_event.is_set():
                logger.info(f"Transcription finished but was cancelled by /stop; not sending it: {display_name}")
                await status.finish(tt.cancelled(display_name, lang))
                return

        # Damage found at either step is noticed once; the transcription's value wins
        # because it can carry the positions
        audio_damaged = result.audio_damaged or extraction_damaged

        if not result.text.strip() and not (result.formatted_text or "").strip():
            # The damaged part may be the one that held the speech, so not "no speech"
            await status.finish(
                tt.damaged_audio(display_name, lang) if audio_damaged
                else tt.no_speech(display_name, lang)
            )
            return

        # 3. Prepare the reply
        output_text = result.formatted_text or result.text

        # 4. Always send the transcript back as a txt file, however long
        temp_fd, temp_output = tempfile.mkstemp(suffix=".txt", prefix="transcript_")
        os.close(temp_fd)

        # The transcript is what was said and is never translated. The one fixed text in
        # it, the pipeline's marker of a damaged span, is replaced for an English job
        file_text = output_text.replace(DAMAGE_MARK, tt.DAMAGE_MARK_EN) if lang == "en" else output_text
        with open(temp_output, "w", encoding="utf-8") as f:
            f.write(file_text)
            # End with a newline, as a text file should
            if not file_text.endswith("\n"):
                f.write("\n")

        stem = os.path.splitext(file_name)[0] if file_name else "transcript"
        # Processing time runs from this file's turn until the transcript is ready;
        # queueing counts only the wait for the transcription lock after the file was ready
        now = monotonic()
        started = status.started_at if status.started_at is not None else ready_at
        elapsed_sec = now - started
        queue_sec = started - ready_at
        # The character count covers the recognized text only, without timestamps and
        # speaker labels (with short segments those would take up half)
        char_count = len(result.text.strip()) or len(output_text)
        speakers = {
            seg.speaker for seg in (result.time_stamps or []) if getattr(seg, "speaker", None)
        }
        await status.finish(
            tt.render_summary(
                display_name,
                duration_sec,
                elapsed_sec,
                char_count,
                len(speakers),
                _engine_display(engine_used) if engine_used else "",
                queue_sec=queue_sec,
                audio_damaged=audio_damaged,
                lang=lang,
            )
        )
        with open(temp_output, "rb") as doc_file:
            await update.message.reply_document(
                document=doc_file,
                filename=tt.transcript_file_name(stem, lang),
                caption=tt.caption(display_name, lang),
            )
        logger.info(f"Sent the transcript file ({char_count} characters)")

    except NoAudioTrackError as e:
        # Raised only by the extraction, before the transcription slot; finally frees the queue entry
        logger.warning(f"No usable audio track in the video ({e}): {_redact_token(src)}")
        try:
            # The user may have deleted the status message, as in the general error ending
            await status.finish(tt.no_audio_track(display_name, lang))
        except Exception:
            pass

    except DamagedAudioError as e:
        # Raised only by the transcription: ffmpeg gave up on the audio
        logger.warning(f"The audio is too damaged; nothing was transcribed: {_redact_token(str(e))}")
        try:
            # A stop sent between two polls can be overtaken by this error; the stop
            # reply promised a cancellation. The user may also have deleted the message
            stopped = queue_entry.cancel_event.is_set()
            await status.finish(
                tt.cancelled(display_name, lang) if stopped else tt.damaged_audio(display_name, lang)
            )
        except Exception:
            pass

    except Exception as e:
        logger.error(f"Error while processing audio: {e}", exc_info=True)
        try:
            # Error details stay in the server log, so internal paths and the like do not
            # leak to users
            user_msg = tt.failed(display_name, lang)
            if status is not None:
                await status.finish(user_msg)
            else:
                # Sending the in-progress notice itself failed: reply directly instead
                await update.message.reply_text(user_msg)
        except Exception:
            pass

    finally:
        # A failure before the slot (download / format / length checks, etc.) must not
        # block the FIFO forever.
        _finish_queue_entry(queue_entry)
        # Delete the original in the shared directory (if the same file is sent again the
        # server downloads it again, so this has no side effects)
        if shared_src:
            try:
                os.remove(shared_src)
            except FileNotFoundError:
                pass
            except OSError as e:
                logger.warning(
                    f"Failed to clean up the audio in the shared directory: {_redact_token(shared_src)} "
                    f"({_redact_token(str(e))})"
                )
        # Delete the temp files
        paths_to_clean = [p for p in [temp_input, temp_output, downloaded] if p]
        if paths_to_clean:
            cleanup_temp_files(*paths_to_clean)


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle a voice message."""
    if update.message is None or update.effective_user is None:
        return  # channel_post and other non-private updates: no user to authorize, so ignore
    if await _reject_if_unauthorized(update):
        return
    logger = _get_logger()
    logger.info(f"Voice message received from user {update.effective_user.id}")
    voice = update.message.voice
    await _process_audio(
        update, context, voice.file_id,
        file_name="voice.ogg", file_size=voice.file_size,
    )


async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle an audio file."""
    if update.message is None or update.effective_user is None:
        return  # channel_post and other non-private updates: no user to authorize, so ignore
    if await _reject_if_unauthorized(update):
        return
    logger = _get_logger()
    audio = update.message.audio

    if audio.file_name and not is_supported_audio(audio.file_name):
        await update.message.reply_text(tt.UNSUPPORTED_FILE[_user_lang(update.effective_user)])
        return

    logger.info(
        f"Audio file received: {audio.file_name}, from user {update.effective_user.id}"
    )
    await _process_audio(
        update, context, audio.file_id,
        file_name=audio.file_name, file_size=audio.file_size,
    )


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle a document upload (an audio or video file, told apart by its extension)."""
    if update.message is None or update.effective_user is None:
        return  # channel_post and other non-private updates: no user to authorize, so ignore
    if await _reject_if_unauthorized(update):
        return
    logger = _get_logger()
    doc = update.message.document

    if not doc.file_name:
        await update.message.reply_text(tt.UNKNOWN_FILE_TYPE[_user_lang(update.effective_user)])
        return

    # An animation (GIF) also sets document, often as .mp4; it keeps the old reply, not the video path
    if update.message.animation:
        await update.message.reply_text(tt.UNSUPPORTED_FILE[_user_lang(update.effective_user)])
        return

    video = is_video_file(doc.file_name)
    if not video and not is_supported_audio(doc.file_name):
        await update.message.reply_text(tt.UNSUPPORTED_FILE[_user_lang(update.effective_user)])
        return

    logger.info(
        f"Document upload received: {doc.file_name}, from user {update.effective_user.id}"
    )
    await _process_audio(
        update, context, doc.file_id,
        file_name=doc.file_name, file_size=doc.file_size, video=video,
    )


async def handle_video(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle a video message: Telegram guarantees it is a video, so it is never rejected by name or type."""
    if update.message is None or update.effective_user is None:
        return  # channel_post and other non-private updates: no user to authorize, so ignore
    if await _reject_if_unauthorized(update):
        return
    logger = _get_logger()
    video = update.message.video
    name = video.file_name or ("video.mov" if video.mime_type == "video/quicktime" else "video.mp4")
    logger.info(f"Video received: {name}, from user {update.effective_user.id}")
    await _process_audio(
        update, context, video.file_id,
        file_name=name, file_size=video.file_size, video=True,
    )


async def handle_error(update, context) -> None:
    """Global error handler: exceptions that escape a handler go to our own log, not only to PTB's internal logger."""
    _get_logger().error(
        f"Uncaught handler exception: {context.error}", exc_info=context.error
    )


# Media subdirectories of this bot's folder in the shared directory (tdlib file type
# names); temp/ holds the server's downloads in progress and is never swept
_SHARED_MEDIA_DIRS = ("voice", "music", "documents", "videos")


def cleanup_stale_shared_files(local_dir: str, token: str, max_age_hours: float) -> None:
    """
    Delete leftover media files in this bot's own folder of the shared directory.

    Each job deletes its original in finally; a crash or a forced shutdown leaves it
    behind. Only <local_dir>/<token>/<media subdirectory>/* is swept: the folder is
    named after this bot's token, so other bots' folders, temp/ and the binlogs are
    never touched.
    """
    import glob
    import time

    cutoff = time.time() - max_age_hours * 3600
    for sub in _SHARED_MEDIA_DIRS:
        for path in glob.glob(os.path.join(local_dir, token, sub, "*")):
            try:
                if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                    os.remove(path)
            except OSError as e:
                _get_logger().warning(
                    f"Failed to clean up a leftover file in the shared directory: {_redact_token(path)} "
                    f"({_redact_token(str(e))})"
                )


def _daily_cleanup_once() -> None:
    """
    Clean up leftovers older than 24 hours once: local temp files, this bot's media
    files in the shared directory and the remote engine's leftover uploads.

    When the bot runs for months without a restart, cloud uploads left by jobs killed
    midway are reclaimed only here.
    """
    cleanup_stale_temp_files(24.0)
    if _config and _config.telegram_local_dir:
        cleanup_stale_shared_files(_config.telegram_local_dir, _config.telegram_bot_token, 24.0)
    sweep = getattr(_model, "cleanup_stale_uploads", None)
    if sweep is None:
        return
    try:
        sweep(24.0)
    except Exception as e:
        _get_logger().warning(f"Daily cleanup of leftover remote uploads failed: {e}")


async def _daily_cleanup_loop() -> None:
    """Clean up stale leftovers every 24 hours (after a bot crash the startup cleanup does the main work; this is the backstop)."""
    while True:
        await asyncio.sleep(24 * 3600)
        await asyncio.to_thread(_daily_cleanup_once)


# Shutdown has started (_BotApplication.stop); any job queued after this is marked cancelled
_shutting_down = False


def _cancel_all_transcriptions() -> int:
    """Set the cancel flag of every job in the queue (the one being transcribed included); returns the count."""
    entries = list(_transcription_queue)
    for entry in entries:
        entry.cancel_event.set()
    return len(entries)


class _BotApplication(Application):
    """
    On shutdown, cancel every transcription first, then let the framework wrap up.

    PTB's stop() waits for running handlers to end on their own and does not cancel
    them; a transcription may run much longer, docker kills the process after 30
    seconds, and the remote engine's cloud job would be left uncancelled and keep billing.
    Setting every cancel flag first makes the remote engine cancel its GPU job.
    """

    async def stop(self) -> None:
        global _shutting_down
        _shutting_down = True
        count = _cancel_all_transcriptions()
        if count:
            _get_logger().info(f"Shutdown: asked {count} transcription(s) to stop")
        await super().stop()


def create_bot(model, config: AppConfig) -> Application:
    """
    Build the Telegram Bot Application.

    Args:
        model: The loaded ASR model.
        config: Application settings.

    Returns:
        Application: The Telegram Bot Application.
    """
    global _model, _config, _active_transcription_name, _shutting_down, _user_languages
    _model = model
    _config = config
    _shutting_down = False
    _transcription_queue.clear()
    _active_transcription_name = None
    _user_languages = _load_user_languages()

    logger = get_logger(__name__, config.log_level)
    logger.info("Building the Telegram Bot...")
    # Clean up the previous run's leftovers unconditionally (0-hour threshold): after a
    # crash and an automatic restart within seconds they are still new, a 24-hour
    # threshold would miss them all, and months of uptime would give no other chance
    cleanup_stale_temp_files(max_age_hours=0.0)
    # Same for this bot's media files in the shared directory: no job of this process
    # has started yet, so every one there is left from the previous run
    if config.telegram_local_dir:
        cleanup_stale_shared_files(config.telegram_local_dir, config.telegram_bot_token, 0.0)

    async def _register_commands(application: Application) -> None:
        """
        Register the Telegram command menus at startup (the suggestions shown when the
        user types /): English as the default and Traditional Chinese for apps set to
        zh, then again the own menu of everyone who chose a language. Their menu hides
        the defaults, so without this they would never see a command added later.
        """
        await application.bot.set_my_commands(_command_menu("en"))
        await application.bot.set_my_commands(_command_menu("zh"), language_code="zh")
        for user_id, lang in _user_languages.items():
            await _register_user_command_menu(application.bot, user_id, lang)
        logger.info(
            f"Registered the default command menus and those of {len(_user_languages)} user(s)"
        )
        # A long-running container goes through the startup cleanup above only when it
        # restarts, so a daily cleanup runs as a backstop (24-hour threshold: temp files
        # in use are never that old, so they are not deleted)
        application.bot_data["cleanup_task"] = asyncio.create_task(
            _daily_cleanup_loop()
        )

    async def _cancel_background_tasks(application: Application) -> None:
        task = application.bot_data.get("cleanup_task")
        if task:
            task.cancel()

    # concurrent_updates: commands and messages still get answered during a transcription
    # (inference itself is serialized by _transcribe_lock, so it never shares the GPU)
    builder = (
        Application.builder()
        .application_class(_BotApplication)
        .token(config.telegram_bot_token)
        .concurrent_updates(True)
        # Every message and file caption uses HTML (bold titles); dynamic content is
        # escaped in telegram_text
        .defaults(Defaults(parse_mode=ParseMode.HTML))
        .post_init(_register_commands)
        .post_shutdown(_cancel_background_tasks)
    )

    # Self-hosted Bot API server: switch base_url to lift the 20MB download limit.
    # local_mode pairs with the server's TELEGRAM_LOCAL=1: getFile returns an absolute
    # path in the shared directory, and PTB copies from disk instead of downloading over HTTP.
    if config.telegram_api_base_url:
        base = config.telegram_api_base_url
        builder = (
            builder
            .base_url(f"{base}/bot")
            .base_file_url(f"{base}/file/bot")
            .local_mode(True)
        )
        logger.info(f"Using the self-hosted Bot API server: {base} (file limit {_LOCAL_API_MAX_FILE_MB}MB)")

    app = builder.build()

    # Exceptions that escape a handler (e.g. failing to send the in-progress message) go
    # to our own log
    app.add_error_handler(handle_error)

    # Register the command handlers
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("stop", cmd_stop))
    app.add_handler(CommandHandler("language", cmd_language))
    app.add_handler(CallbackQueryHandler(handle_stop_callback, pattern=r"^stop:"))
    app.add_handler(CallbackQueryHandler(handle_language_callback, pattern=r"^lang:(zh|en)\Z"))

    # Register the message handlers
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.AUDIO, handle_audio))
    app.add_handler(MessageHandler(filters.VIDEO, handle_video))
    app.add_handler(
        MessageHandler(filters.Document.ALL, handle_document)
    )

    logger.info("Telegram Bot built ✓")
    return app
