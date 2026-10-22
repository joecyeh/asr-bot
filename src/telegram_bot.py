"""
Telegram Bot 模組。

接收使用者上傳的音訊檔案，進行語音辨識後回傳逐字稿。
"""

import asyncio
import gc
import itertools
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

import torch
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .asr_model import load_model
from .audio_utils import cleanup_stale_temp_files, cleanup_temp_files, is_supported_audio
from .config import AppConfig, SUPPORTED_ENGINES
from .gpu_status import NvidiaSmiNoOutput, format_gpu_rows, query_nvidia_smi
from .logger import get_logger
from .remote_contract import SCALEDOWN_WINDOW_SEC
from .transcriber import (
    TranscriptionCancelled,
    TranscriptResult,
    _format_time,
    transcribe_file,
)


# 模型實例（由 setup_bot 時注入）
_model = None
_config = None

# Telegram Bot API 的檔案限制（MB）：官方雲端 getFile 下載上限 20MB；
# local server 下載無官方上限，但本專案設 2000MB 輸入安全上限。
_TELEGRAM_MAX_FILE_MB = 20
_LOCAL_API_MAX_FILE_MB = 2000


def _max_file_mb() -> int:
    if _config and _config.telegram_api_base_url:
        return _LOCAL_API_MAX_FILE_MB
    return _TELEGRAM_MAX_FILE_MB


# 自架 server（aiogram image）容器內的固定工作目錄
_CONTAINER_API_DIR = "/var/lib/telegram-bot-api"


def _resolve_local_file_path(file_path: str | None) -> str | None:
    """
    自架 local mode：getFile 回傳容器內絕對路徑，轉換為主機側共享目錄路徑。

    回傳可直接讀取的主機路徑；非 local mode（雲端 URL / 相對路徑）回傳 None
    交給 HTTP 下載。local mode 下映射失敗直接報錯——此時 server 不提供
    HTTP 檔案下載，fallback 只會再 404 一次，明確的設定錯誤比較好排查。
    """
    if not file_path or not _config or not _config.telegram_local_dir:
        return None
    # PTB 的 get_file() 發現路徑在主機上不存在時，會把它包成
    # 「<base_file_url>//var/lib/telegram-bot-api/...」的完整 URL，
    # 所以用搜尋而非開頭比對；帶目錄邊界避免 ...-evil 之類誤判
    marker = _CONTAINER_API_DIR + "/"
    idx = file_path.find(marker)
    if idx == -1:
        return None
    container_path = file_path[idx:]
    host_path = _config.telegram_local_dir + container_path[len(_CONTAINER_API_DIR):]
    if not os.path.isfile(host_path):
        raise FileNotFoundError(
            f"自架 local mode 檔案映射失敗：{host_path} 不存在。"
            "請確認 docker-compose 的掛載目錄與 .env 的 TELEGRAM_LOCAL_DIR 一致。"
        )
    return host_path

# 序列化 ASR 推論，避免多使用者同時觸發 GPU OOM。
_transcribe_lock = asyncio.Lock()
# 收件通知也序列化，避免 Telegram API 回應速度讓「前面 3 件」顯示在
# 「前面 2 件」之前。這把鎖只包短暫的 reply_text，不包下載或轉錄。
_queue_notice_lock = asyncio.Lock()


# /stop 按鈕以 seq 指認佇列項目（display_name 可能重複）
_queue_seq = itertools.count(1)
# 停止按鈕帶本次啟動的 nonce：重啟後 seq 從 1 重算，沒有 nonce 的話
# 舊訊息裡殘留的按鈕會誤殺編號相同的新工作
_STOP_MENU_NONCE = uuid.uuid4().hex[:8]


@dataclass(eq=False)
class _QueuedTranscription:
    """收到 update 時立即保留的 FIFO 轉錄位置。"""

    display_name: str
    turn: asyncio.Event = field(default_factory=asyncio.Event)
    seq: int = field(default_factory=lambda: next(_queue_seq))
    # /stop 的合作式取消旗標：排隊中→輪到時直接跳過；
    # 轉錄中→worker 於下一個段落邊界拋 TranscriptionCancelled
    cancel_event: threading.Event = field(default_factory=threading.Event)


# entry 從收到 update 起留在 deque，直到轉錄結束或請求提早失敗/取消。
# 因此下載可並行，但較晚收到的檔案不會因下載較快而超車。
_transcription_queue: deque[_QueuedTranscription] = deque()
_active_transcription_name: str | None = None
# 從收到音檔到回傳/失敗清理完成都計入，idle 釋放不得只看 GPU lock。
_processing_audio_count = 0
_last_audio_activity_at = monotonic()
_model_released_for_idle = False


def _probe_duration_sec(path: str) -> float | None:
    """
    用 ffprobe 取得音檔時長（秒）。

    取不到（無 ffprobe、檔案損壞等）回傳 None，不中斷轉錄流程。
    """
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error",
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


def _format_stats_line(
    duration_sec: float | None,
    elapsed_sec: float | None,
) -> str:
    """
    組出「🎧 音檔時長：MM:SS｜⏱️ 總處理耗時：N 秒」統計列（含結尾換行）。

    缺哪項就略過哪項；兩項都沒有時回傳空字串。
    """
    parts = []
    if duration_sec is not None:
        parts.append(f"🎧 音檔時長：{_format_time(duration_sec)}")
    if elapsed_sec is not None:
        parts.append(f"⏱️ 總處理耗時：{round(elapsed_sec)} 秒")
    if not parts:
        return ""
    return "｜".join(parts) + "\n"


async def _edit_transcription_status(processing_msg, text: str) -> None:
    """Best-effort 更新排隊/轉錄狀態；暫時性 Telegram 錯誤不可丟棄音檔。"""
    try:
        await processing_msg.edit_text(text)
    except Exception as e:
        _get_logger().warning(f"更新轉錄狀態失敗，仍繼續處理音檔：{e}")


class _TranscriptionStatus:
    """
    一件工作的「處理中」訊息：遠端階段編輯與結束訊息共用一把鎖。

    結束訊息送出時設 finished，之後才到的階段編輯一律略過；在途的階段編輯
    則會先完成，結束訊息排在它之後——遲到的階段永遠蓋不掉結束訊息。
    """

    def __init__(self, message, display_name: str):
        self._message = message
        self._display_name = display_name
        self._lock = asyncio.Lock()
        self._finished = False

    async def stage(self, text: str) -> None:
        async with self._lock:
            if self._finished:
                return
            await _edit_transcription_status(
                self._message, f"🎙️ 正在轉錄：{self._display_name}\n{text}"
            )

    async def finish(self, text: str) -> None:
        """送出結束訊息（完成／取消／錯誤／無語音等）；例外照常往外拋。"""
        async with self._lock:
            self._finished = True
            await self._message.edit_text(text)


def _remote_progress_callback(status: _TranscriptionStatus):
    """
    給遠端引擎的進度回呼（在 worker thread 呼叫）：去重後把編輯排進 event loop。

    回傳排好的 concurrent future（呼叫端可選擇等待；轉錄本身不等）。
    """
    loop = asyncio.get_running_loop()
    last = {"text": None}

    def on_progress(text: str):
        if text == last["text"]:
            return None
        last["text"] = text
        return asyncio.run_coroutine_threadsafe(status.stage(text), loop)

    return on_progress


def _display_file_name(file_name: str | None) -> str:
    """產生適合 Telegram 狀態訊息的短檔名，移除路徑與控制字元。"""
    name = (file_name or "voice.ogg").replace("\\", "/").rsplit("/", 1)[-1]
    name = " ".join(name.split()) or "voice.ogg"
    return name if len(name) <= 120 else name[:117] + "..."


def _enqueue_transcription(display_name: str) -> tuple[_QueuedTranscription, int]:
    """按 handler 收到 update 的順序入列，回傳 entry 與加入當下的前件數。"""
    entry = _QueuedTranscription(display_name=display_name)
    if _shutting_down:
        # 關機途中框架仍會派送已收進 update_queue 的訊息：直接標成取消，不再提交新工作
        entry.cancel_event.set()
    ahead = len(_transcription_queue)
    _transcription_queue.append(entry)
    if ahead == 0:
        entry.turn.set()
    return entry, ahead


def _finish_queue_entry(entry: _QueuedTranscription) -> None:
    """安全移除 entry；若它是隊首，立即喚醒下一件。可重複呼叫。"""
    try:
        was_head = _transcription_queue[0] is entry
        _transcription_queue.remove(entry)
    except (IndexError, ValueError):
        return
    if was_head and _transcription_queue:
        _transcription_queue[0].turn.set()


async def _send_queue_notice(update: Update, entry: _QueuedTranscription):
    """依入列順序送出收件通知，回傳後續可 edit 的 Telegram message。"""
    async with _queue_notice_lock:
        # 前一件若在等待通知期間已被拒絕/取消，採送出當下的實際位置。
        ahead = list(_transcription_queue).index(entry)
        if ahead:
            notice = (
                f"⏳ 已加入轉錄佇列：{entry.display_name}\n"
                f"前面還有 {ahead} 件。"
            )
        else:
            notice = f"⏳ 正在接收並檢查：{entry.display_name}\n請稍候..."
        return await update.message.reply_text(notice)


@asynccontextmanager
async def _transcription_slot(processing_msg, entry: _QueuedTranscription):
    """
    等候 entry 成為隊首，再取得唯一的 ASR 轉錄席位。

    FIFO entry 在下載前就建立，所以實際轉錄順序不受檔案大小或下載速度影響。
    lock 保留為第二層保險；正常時上一件釋放 lock 後才會喚醒下一個 entry。
    """
    global _active_transcription_name
    acquired = False

    try:
        await entry.turn.wait()
        await _transcribe_lock.acquire()
        acquired = True
        _active_transcription_name = entry.display_name
        await _edit_transcription_status(
            processing_msg,
            f"🎙️ 正在轉錄：{entry.display_name}",
        )
        yield
    finally:
        if acquired:
            _active_transcription_name = None
            _transcribe_lock.release()
        _finish_queue_entry(entry)


async def _run_transcription_worker(
    temp_input: str,
    cancel_event: threading.Event | None = None,
    status: _TranscriptionStatus | None = None,
) -> TranscriptResult:
    """
    在 worker thread 跑同步轉錄；handler 取消時仍等 worker 真正結束。

    `asyncio.to_thread` 只能取消等待它的 coroutine，無法停止已開始的 thread。
    若取消後立刻離開 `_transcription_slot`，下一件會在前一件仍使用 GPU 時進場。
    因此以 shield 保住 worker，直到它完成後才把取消傳回呼叫端並釋放鎖。

    遠端引擎（有 transcribe_remote）才接進度回呼，把雲端階段顯示在 status；
    本機引擎的狀態訊息維持一行「正在轉錄」。
    """
    global _model_released_for_idle
    # idle 釋放後，模型的 transcribe() 會在 worker 內自動重載
    # （FireRed / MOSS 重啟 sidecar；Breeze 重載 CT2 模型）。
    _model_released_for_idle = False
    extra = {}
    if status is not None and hasattr(_model, "transcribe_remote"):
        extra["on_progress"] = _remote_progress_callback(status)
    worker_task = asyncio.create_task(
        asyncio.to_thread(
            transcribe_file, _model, temp_input, _config, cancel_event, **extra
        )
    )
    try:
        return await asyncio.shield(worker_task)
    except asyncio.CancelledError as cancelled:
        # 關機／重啟：先叫 worker 停下（遠端引擎會因此取消雲端工作、不再計費；
        # 本機引擎在下一個檢查點停止——docker 30 秒後本來就會強制結束）
        if cancel_event is not None:
            cancel_event.set()
        # shutdown 可能重複 cancel handler；無論幾次都不能提早放掉 GPU 鎖。
        while not worker_task.done():
            try:
                await asyncio.shield(worker_task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break

        # 取走並記錄 worker 例外，避免留下「Task exception was never retrieved」；
        # 對外仍維持原始的 handler cancellation 語意。
        if worker_task.done() and not worker_task.cancelled():
            try:
                worker_task.result()
            except TranscriptionCancelled:
                # /stop 的預期結果，不是錯誤
                _get_logger().info("handler 取消後，背景轉錄已停止（/stop 或關機）")
            except Exception:
                _get_logger().error(
                    "handler 取消後，背景轉錄仍以錯誤結束", exc_info=True
                )
            except BaseException:
                pass
        raise cancelled


def _duration_limit_message(duration_sec: float | None, config) -> str | None:
    """超過時長上限時回拒絕訊息；未超限或探測不到時長（None）回 None。"""
    limit = config.max_audio_duration_sec if config else 14400.0
    if duration_sec is None or duration_sec <= limit:
        return None
    return (
        f"⚠️ 音檔長度 {_format_time(duration_sec)}"
        f"（約 {duration_sec / 3600:.1f} 小時），"
        f"超過上限 {limit / 3600:.1f} 小時。\n\n"
        "建議：切成較短的檔案分次上傳，或在主機上以 CLI 模式處理。"
    )


def _get_logger():
    global _config
    level = _config.log_level if _config else "INFO"
    return get_logger(__name__, level)


async def _reject_if_unauthorized(update: Update) -> bool:
    """白名單檢查：TELEGRAM_ALLOWED_USER_IDS 非空時，不在名單內的使用者一律拒絕。"""
    allowed = _config.telegram_allowed_user_ids if _config else frozenset()
    if not allowed:
        return False
    user = update.effective_user
    if user is not None and user.id in allowed:
        return False
    _get_logger().warning(
        f"拒絕未授權使用者 {user.id if user else '(unknown)'} 的音訊請求"
    )
    await update.message.reply_text("🚫 你沒有使用此 Bot 的權限。")
    return True


# 給使用者看的可選模型（modal 以 moss 的名義出現，不另外列）
_USER_ENGINES_TEXT = "firered / breeze / moss"


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """處理 /start 指令。"""
    logger = _get_logger()
    user = update.effective_user
    logger.info(f"使用者 {user.id} ({user.full_name}) 啟動了 Bot")

    await update.message.reply_text(
        "👋 你好！我是 ASR 語音辨識機器人。\n\n"
        "📎 請傳送語音訊息或上傳音訊檔案，我會幫你轉成文字逐字稿。\n\n"
        "支援格式：m4a、mp3、ogg、flac、wav、opus 等\n"
        "⏱️ 逐字稿會附上時間戳記方便對照。\n"
        "👥 語者標籤：選 moss 模型會自動標註說話者；"
        "其他模型需由管理員啟用。\n"
        "🖥️ /status 可查看伺服器狀態。\n"
        f"🔧 /model 可查看或切換語音辨識模型（{_USER_ENGINES_TEXT}）。"
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """處理 /help 指令。"""
    await update.message.reply_text(
        "📖 使用說明：\n\n"
        "1️⃣ 按住聊天室的 🎤 麥克風即時錄音，放開送出；\n"
        "2️⃣ 或按 📎 迴紋針上傳現成的音檔（m4a / mp3 / wav…）\n"
        "3️⃣ 稍等片刻，我會回傳逐字稿\n\n"
        "🖥️ /status — 查看目前檔案、等待件數與 GPU / RAM 狀態\n"
        "🔧 /model — 查看目前模型，並可用按鈕切換\n"
        f"🔧 /model <名稱> — 直接切換模型（{_USER_ENGINES_TEXT}）\n"
        "⏹ /stop — 停止轉錄（按鈕選單檔，/stop all 停止全部）\n\n"
        "💡 逐字稿一律以 .txt 檔案回傳，並附上語言、音檔時長與"
        "包含排隊等待的總處理耗時。"
    )


# Bot 指令描述（主程式可用 set_my_commands 註冊）
BOT_COMMANDS = [
    ("start", "顯示歡迎訊息與功能簡介"),
    ("help", "顯示使用說明"),
    ("status", "查看目前檔案、佇列與 GPU / RAM"),
    ("model", f"查看或切換 ASR 模型（{_USER_ENGINES_TEXT}）"),
    ("stop", "停止轉錄（單檔或全部）"),
]


# /model 指令的按鈕清單（label, engine）
_MODEL_BUTTONS = [
    ("FireRed（普通話，準確度優先）", "firered"),
    ("Breeze-26（台灣國語／台語，速度優先）", "breeze"),
    # MOSS 只走遠端 GPU；本機 MOSS 只能由 .env 的 ASR_ENGINE=moss 啟用
    ("MOSS（自動標註語者＋時間戳）", "modal"),
]

# 引擎顯示名稱（設定與 SUPPORTED_ENGINES 仍用 key；此表僅影響訊息呈現）。
# 使用者看到的文字不提 Modal 或雲端：對使用者來說遠端引擎就是 moss
_ENGINE_DISPLAY = {"breeze": "breeze-26", "modal": "moss", "moss": "moss（本機）"}
# 使用者輸入的別名 → 引擎 key（讓 /model breeze-26 也通；moss 一律走遠端）
_ENGINE_ALIASES = {"breeze-26": "breeze", "moss": "modal"}


def _engine_display(engine: str) -> str:
    return _ENGINE_DISPLAY.get(engine.lower(), engine)


def _transcription_busy_notice() -> str | None:
    """
    有音檔處理中／排隊中時回傳拒絕切換的說明文字，閒置時回傳 None。

    切換要等轉錄鎖，處理中按下去只會默默排隊（可能一等數十分鐘），
    且會改變佇列中檔案使用的引擎——直接拒絕比較不會誤導。
    """
    busy = _processing_audio_count or _transcription_queue or _active_transcription_name
    if not busy:
        return None
    count = max(_processing_audio_count, len(_transcription_queue))
    return (
        f"⚠️ 目前有 {count} 件音檔處理中／排隊中，"
        "全部完成後再切換模型。"
    )


def _model_keyboard() -> InlineKeyboardMarkup:
    """組出 /model 的模型切換按鈕（目前使用中的引擎標 ✅）。"""
    current = _config.asr_engine.lower() if _config else ""
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(
            ("✅ " if engine == current else "") + label,
            callback_data=f"model:{engine}",
        )]
        for label, engine in _MODEL_BUTTONS
    ])


async def _switch_model(target: str, edit) -> None:
    """
    執行模型切換（/model 指令與按鈕 callback 共用）。

    在 _transcribe_lock 內先卸載舊模型（含 close()：FireRed / MOSS 要收 sidecar、
    Breeze 要釋放 CT2 模型，GPU 同時放不下兩個模型）、再載入新模型；
    載入失敗回退原模型。切換為 runtime 狀態，不寫回 .env——
    重啟後回到 .env 的 ASR_ENGINE。

    Args:
        target: 目標引擎名稱（已通過白名單與 SUPPORTED_ENGINES 驗證）。
        edit: async callable(text)，用於更新進度／結果訊息。
    """
    global _model, _config, _model_released_for_idle, _last_audio_activity_at
    logger = _get_logger()

    # 在轉錄鎖內切換，避免轉錄進行到一半時換掉模型
    async with _transcribe_lock:
        # 鎖內重查：busy 檢查到取得鎖之間可能有新音檔入列或另一個切換先執行
        # （TOCTOU），以取得鎖當下的狀態為準
        if _processing_audio_count or _transcription_queue:
            await edit("⚠️ 切換取消：剛有音檔進入佇列，全部完成後再試。")
            return
        if target == _config.asr_engine.lower() and _model is not None:
            await edit(f"ℹ️ 目前已是 {_engine_display(target)} 模型，無需切換。")
            return

        old_engine = _config.asr_engine

        # 先卸載舊模型釋放 VRAM；卸載失敗照樣繼續（目標是換上新模型）。
        # 整段丟 worker thread：close/gc/empty_cache 都可能卡數百 ms，
        # 不可佔住 event loop
        old_model = _model
        _model = None

        def _unload():
            if old_model is not None:
                close = getattr(old_model, "close", None)
                if callable(close):
                    close()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        try:
            await asyncio.to_thread(_unload)
        except Exception:
            logger.error("卸載舊模型時發生錯誤，仍繼續切換", exc_info=True)
        del old_model

        _config.asr_engine = target
        try:
            # 丟 worker thread 載入，避免卡住 event loop
            _model = await asyncio.to_thread(load_model, _config)
        except Exception as e:
            logger.error(f"切換模型至 {target} 失敗：{e}", exc_info=True)
            # 回退：還原設定並重載原模型
            _config.asr_engine = old_engine
            try:
                _model = await asyncio.to_thread(load_model, _config)
            except Exception as e2:
                logger.error(f"回退模型 {old_engine} 重載失敗：{e2}", exc_info=True)
                try:
                    await edit(
                        f"❌ 切換至 {_engine_display(target)} 失敗，"
                        f"且回退 {_engine_display(old_engine)} 也失敗，"
                        "目前無法轉錄。可用 /model 重試載入，或聯絡管理員重啟 Bot。"
                    )
                except Exception:
                    logger.warning("更新切換結果訊息失敗", exc_info=True)
                return
            # 回退成功也要恢復閒置釋放狀態機（否則 idle loop 會誤以為已釋放）
            _model_released_for_idle = False
            _last_audio_activity_at = monotonic()
            # UI 通知與模型載入分開處理：edit 失敗不代表回退失敗
            try:
                await edit(
                    f"❌ 切換至 {_engine_display(target)} 失敗，"
                    f"已回退至 {_engine_display(old_engine)} 模型。"
                )
            except Exception:
                logger.warning("回退成功，但更新 Telegram 訊息失敗", exc_info=True)
            return
        # 新模型剛載好視同一次活動：閒置釋放計時器重新起算
        _model_released_for_idle = False
        _last_audio_activity_at = monotonic()

    logger.info(f"ASR 模型已切換：{old_engine} → {target}")
    try:
        await edit(f"✅ 已切換至 {_engine_display(target)} 模型。")
    except Exception:
        logger.warning("切換成功，但更新 Telegram 訊息失敗", exc_info=True)


async def cmd_model(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    處理 /model 指令：查看或切換語音辨識模型。

    - 無參數：顯示目前模型 + inline keyboard 按鈕（點按鈕即切換）。
    - /model <名稱>：直接切換（進階用法）。
    """
    global _config
    logger = _get_logger()

    if await _reject_if_unauthorized(update):
        return

    if _config is None:
        await update.message.reply_text("❌ 系統尚未就緒，請稍後再試。")
        return

    # 無參數：顯示目前模型與切換按鈕
    if not context.args:
        await update.message.reply_text(
            f"🔧 目前模型：{_engine_display(_config.asr_engine)}\n\n"
            "點下方按鈕切換模型（或用 /model <名稱>）：",
            reply_markup=_model_keyboard(),
        )
        return

    target = context.args[0].strip().lower()
    target = _ENGINE_ALIASES.get(target, target)
    if target not in SUPPORTED_ENGINES:
        await update.message.reply_text(
            f"⚠️ 未知的模型：{target}\n可用模型：{_USER_ENGINES_TEXT}"
        )
        return

    # _model 為 None（切換雙重失敗後）時不擋：讓 /model <目前引擎> 觸發重載
    if target == _config.asr_engine.lower() and _model is not None:
        await update.message.reply_text(
            f"ℹ️ 目前已是 {_engine_display(target)} 模型，無需切換。"
        )
        return

    busy_notice = _transcription_busy_notice()
    if busy_notice:
        await update.message.reply_text(busy_notice)
        return

    user = update.effective_user
    logger.info(
        f"使用者 {user.id if user else '(unknown)'} 要求切換模型："
        f"{_config.asr_engine} → {target}"
    )
    notice = await update.message.reply_text(
        f"⏳ 正在切換模型至 {_engine_display(target)}，請稍候...\n（首次使用需下載模型權重）"
    )
    await _switch_model(target, notice.edit_text)


async def handle_model_callback(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """處理 /model inline keyboard 按鈕的 callback（callback data：model:<引擎>）。"""
    logger = _get_logger()
    query = update.callback_query

    # 白名單檢查（callback 沒有一般訊息可回覆，改用 answer 彈窗提示）
    allowed = _config.telegram_allowed_user_ids if _config else frozenset()
    user = update.effective_user
    if allowed and (user is None or user.id not in allowed):
        logger.warning(
            f"拒絕未授權使用者 {user.id if user else '(unknown)'} 的模型切換請求"
        )
        await query.answer("🚫 你沒有使用此 Bot 的權限。", show_alert=True)
        return

    await query.answer()

    if _config is None:
        await query.edit_message_text("❌ 系統尚未就緒，請稍後再試。")
        return

    target = (query.data or "").split(":", 1)[-1].strip().lower()
    # 舊訊息上的 model:moss 按鈕也跟打字一樣走別名
    target = _ENGINE_ALIASES.get(target, target)
    if target not in SUPPORTED_ENGINES:
        await query.edit_message_text(
            f"⚠️ 未知的模型：{target}\n可用模型：{_USER_ENGINES_TEXT}"
        )
        return

    # _model 為 None（切換雙重失敗後）時不擋：讓按鈕觸發重載
    if target == _config.asr_engine.lower() and _model is not None:
        await query.edit_message_text(
            f"ℹ️ 目前已是 {_engine_display(target)} 模型，無需切換。"
        )
        return

    busy_notice = _transcription_busy_notice()
    if busy_notice:
        await query.edit_message_text(busy_notice)
        return

    logger.info(
        f"使用者 {user.id if user else '(unknown)'} 透過按鈕要求切換模型："
        f"{_config.asr_engine} → {target}"
    )
    # 把按鈕訊息改為切換中（同時移除按鈕，避免重複點擊）
    await query.edit_message_text(
        f"⏳ 正在切換模型至 {_engine_display(target)}，請稍候...\n（首次使用需下載模型權重）"
    )
    await _switch_model(target, query.edit_message_text)


def _remote_gpu_status_text(query) -> str:
    """遠端引擎的 GPU 列；對使用者來說它就是 GPU，文字不提雲端或 Modal。"""
    try:
        status = query()
        if status.kind == "snapshot":
            return format_gpu_rows(status.csv_row, name_suffix=f"（{status.age_sec} 秒前更新）")
    except Exception as e:
        return f"🖥️ GPU：狀態查詢失敗（{type(e).__name__}）"
    if status.kind == "starting":
        return "🖥️ GPU：啟動中"
    if status.containers:
        return f"🖥️ GPU：待命中（閒置 {SCALEDOWN_WINDOW_SEC // 60} 分鐘後自動關機）"
    return "🖥️ GPU：未開機（不計費）"


def _gpu_status_text() -> str:
    """
    以 nvidia-smi 組出 GPU 狀態文字；無 GPU 或查詢失敗時回傳對應說明。

    遠端引擎改查遠端 GPU：本機顯卡沒在跑轉錄，顯示它只會誤導。
    """
    remote_query = getattr(_model, "remote_gpu_status", None)
    if remote_query is not None:
        return _remote_gpu_status_text(remote_query)
    # 遠端引擎還在載入，或切換失敗後模型不可用：還不能查，也不能拿本機顯卡充數
    if _config is not None and _config.asr_engine.lower() == "modal":
        return "🖥️ GPU：未就緒"
    try:
        return format_gpu_rows(query_nvidia_smi(timeout_sec=15))
    except FileNotFoundError:
        return "🖥️ GPU：無（找不到 nvidia-smi）"
    except NvidiaSmiNoOutput:
        return "🖥️ GPU：查詢失敗（nvidia-smi 無輸出）"
    except Exception as e:
        return f"🖥️ GPU：查詢失敗（{type(e).__name__}）"


def _ram_status_text() -> str:
    """讀 /proc/meminfo 組出主機 RAM 狀態文字；失敗時回傳空字串。"""
    try:
        info = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                key, _, rest = line.partition(":")
                info[key] = int(rest.strip().split()[0])  # kB
        total = info["MemTotal"] / 1024 / 1024
        avail = info["MemAvailable"] / 1024 / 1024
        used = total - avail
        return f"💾 RAM：{used:.1f} / {total:.1f} GB（{used / total * 100:.0f}%）"
    except Exception:
        return ""


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """處理 /status 指令：顯示伺服器 GPU / RAM 狀態與目前模型。"""
    if await _reject_if_unauthorized(update):
        return

    # 查詢丟 worker thread，不卡 event loop
    gpu_text = await asyncio.to_thread(_gpu_status_text)
    ram_text = await asyncio.to_thread(_ram_status_text)

    engine = _config.asr_engine if _config else "(未知)"
    active_name = _active_transcription_name
    queue_size = len(_transcription_queue)

    if active_name:
        state = "🔴 轉錄中"
        work_text = f"🎧 目前檔案：{active_name}"
        waiting = max(0, queue_size - 1)
    elif queue_size:
        state = "🟡 準備轉錄"
        work_text = f"🎧 目前檔案：{_transcription_queue[0].display_name}"
        waiting = max(0, queue_size - 1)
    else:
        state = "🟢 閒置"
        work_text = ""
        waiting = 0

    parts = [f"🤖 模型：{_engine_display(engine)}｜{state}"]
    # 模型狀態：VRAM 數字要對得上（閒置釋放後 VRAM 掉到接近 0 是正常的），
    # 切換雙重失敗後也要讓使用者知道現在傳檔會被退回
    if _model is None and _config is not None:
        parts.append("⚠️ 模型不可用（切換失敗後尚未恢復），請用 /model 重新載入")
    elif _model_released_for_idle:
        parts.append("💤 模型已閒置釋放 VRAM，下次轉錄自動重載")
    if work_text:
        parts.append(work_text)
        parts.append(f"📚 等待中：{waiting} 件")
    parts.append(gpu_text)
    if ram_text:
        parts.append(ram_text)
    await update.message.reply_text("\n".join(parts))


def _stop_keyboard() -> InlineKeyboardMarkup | None:
    """組出 /stop 的停止按鈕（每件一顆＋全部停止）；佇列為空回 None。"""
    entries = list(_transcription_queue)
    rows = []
    for idx, entry in enumerate(entries):
        state = "轉錄中" if idx == 0 and _active_transcription_name else "排隊中"
        rows.append([
            InlineKeyboardButton(
                f"⏹ {entry.display_name}（{state}）",
                callback_data=f"stop:{_STOP_MENU_NONCE}:{entry.seq}",
            )
        ])
    if not rows:
        return None
    if len(rows) > 1:
        # 「全部停止」綁定產生選單當下的最大 seq：舊選單殘留的按鈕
        # 不得取消之後才入列的工作
        max_seq = max(e.seq for e in entries)
        rows.append([
            InlineKeyboardButton(
                "⏹ 全部停止",
                callback_data=f"stop:{_STOP_MENU_NONCE}:all:{max_seq}",
            )
        ])
    return InlineKeyboardMarkup(rows)


def _cancel_entries(target: str, max_seq: int | None = None) -> str:
    """
    設定取消旗標並回傳結果文字。target 為 "all" 或 seq 字串。

    max_seq：target 為 "all" 時只取消 seq <= max_seq 的項目
    （按鈕選單的世代邊界）；None = 不設限（打字的 /stop all）。

    只設旗標不直接動佇列：排隊中的項目輪到時自行跳過；轉錄中的
    worker 於下一個段落邊界停止（前處理階段則於階段結束時停止）。
    """
    entries = list(_transcription_queue)
    if not entries:
        return "ℹ️ 目前沒有處理中的音檔。"
    if target == "all":
        hit = [
            e for e in entries if max_seq is None or e.seq <= max_seq
        ]
        if not hit:
            return "ℹ️ 該選單上的音檔都已完成或已取消。"
        for e in hit:
            e.cancel_event.set()
        return (
            f"⏹️ 已送出停止：全部 {len(hit)} 件。\n"
            "轉錄中的檔案會在目前段落結束後停止。"
        )
    for idx, e in enumerate(entries):
        if str(e.seq) == target:
            e.cancel_event.set()
            if idx == 0 and _active_transcription_name:
                return (
                    f"⏹️ 已送出停止：{e.display_name}（轉錄中）。\n"
                    "會在目前段落結束後停止。"
                )
            return f"⏹️ 已送出停止：{e.display_name}（排隊中）。"
    return "ℹ️ 該音檔已完成或不在佇列中。"


async def cmd_stop(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    處理 /stop 指令：停止轉錄。

    - 無參數：列出處理中／排隊中的音檔按鈕（點按即停止該件）。
    - /stop all：停止全部。
    """
    logger = _get_logger()
    if await _reject_if_unauthorized(update):
        return

    if context.args:
        target = context.args[0].strip().lower()
        user = update.effective_user
        logger.info(
            f"使用者 {user.id if user else '(unknown)'} 要求停止轉錄：{target}"
        )
        await update.message.reply_text(_cancel_entries(target))
        return

    keyboard = _stop_keyboard()
    if keyboard is None:
        await update.message.reply_text("ℹ️ 目前沒有處理中的音檔。")
        return
    await update.message.reply_text(
        "選擇要停止的音檔：", reply_markup=keyboard
    )


async def handle_stop_callback(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """處理 /stop 按鈕 callback（data：stop:<nonce>:<seq> 或 stop:<nonce>:all:<max_seq>）。"""
    logger = _get_logger()
    query = update.callback_query

    allowed = _config.telegram_allowed_user_ids if _config else frozenset()
    user = update.effective_user
    if allowed and (user is None or user.id not in allowed):
        logger.warning(
            f"拒絕未授權使用者 {user.id if user else '(unknown)'} 的停止請求"
        )
        await query.answer("🚫 你沒有使用此 Bot 的權限。", show_alert=True)
        return

    await query.answer()
    # callback data 格式：stop:<nonce>:<seq> 或 stop:<nonce>:all:<max_seq>
    parts = (query.data or "").split(":")
    if len(parts) < 3 or parts[1] != _STOP_MENU_NONCE:
        # 重啟前殘留的舊選單：seq 已重算，不可依其操作
        await query.edit_message_text("ℹ️ 此停止選單已過期，請重新輸入 /stop。")
        return
    if parts[2] == "all":
        max_seq = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else None
        target, limit = "all", max_seq
    else:
        target, limit = parts[2], None
    logger.info(
        f"使用者 {user.id if user else '(unknown)'} 透過按鈕要求停止轉錄：{target}"
        + (f"（seq<={limit}）" if limit else "")
    )
    await query.edit_message_text(_cancel_entries(target, max_seq=limit))


async def _release_model_if_idle() -> bool:
    """
    已達 idle timeout 且完全沒有音檔工作時，安全釋放模型 VRAM
    （FireRed / MOSS 關 sidecar、Breeze 釋放 CT2 模型；下次轉錄自動重載）。

    先做快速檢查，再取得和推論相同的 lock 後重查一次，避免檢查結束到
    close 之間剛好有音檔開始。回傳這次是否真的執行了釋放。
    """
    global _model_released_for_idle

    config = _config
    model = _model
    timeout = config.firered_idle_timeout_sec if config else 0.0
    if (
        timeout <= 0
        or model is None
        or _model_released_for_idle
        or _processing_audio_count
        or _transcription_queue
        or monotonic() - _last_audio_activity_at < timeout
    ):
        return False

    async with _transcribe_lock:
        # 等 lock 期間可能有新 update 入列；關閉前必須以最新狀態再判斷。
        if (
            _model_released_for_idle
            or _processing_audio_count
            or _transcription_queue
            or monotonic() - _last_audio_activity_at < timeout
        ):
            return False

        close = getattr(model, "close", None)
        if not callable(close):
            return False
        await asyncio.to_thread(close)
        _model_released_for_idle = True
        _get_logger().info(
            f"Bot 已閒置 {timeout / 60:g} 分鐘，已釋放 ASR 模型"
            f"（{_config.asr_engine if _config else '?'}）的 VRAM"
        )
        return True


async def _model_idle_release_loop() -> None:
    """定期檢查 ASR 模型是否已符合閒置釋放條件。"""
    timeout = _config.firered_idle_timeout_sec if _config else 0.0
    if timeout <= 0:
        return
    check_interval = min(60.0, max(1.0, timeout))
    while True:
        await asyncio.sleep(check_interval)
        try:
            await _release_model_if_idle()
        except asyncio.CancelledError:
            raise
        except Exception:
            _get_logger().error("閒置釋放 ASR 模型失敗", exc_info=True)


async def _process_audio(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    file_id: str,
    file_name: str | None = None,
    file_size: int | None = None,
) -> None:
    """
    下載並處理音訊檔案。

    Args:
        update: Telegram 更新物件。
        context: Bot context。
        file_id: Telegram 檔案 ID。
        file_name: 原始檔案名稱。
        file_size: 檔案大小（bytes），用於預檢 Bot API 下載上限。
    """
    logger = _get_logger()
    global _model, _config, _processing_audio_count, _last_audio_activity_at

    # 只擋設定未就緒；_model 為 None（模型切換進行中）時照常入列，
    # 進入轉錄席位（等到切換釋放鎖）後再檢查模型可用性——切換期間
    # 上傳的音檔會排隊等待，而不是被「系統尚未就緒」退件
    if _config is None:
        await update.message.reply_text("❌ 系統尚未就緒，請稍後再試。")
        return

    if await _reject_if_unauthorized(update):
        return

    # 下載上限預檢：官方雲端 API 20MB；自架模式採本專案 2000MB 安全上限
    limit_mb = _max_file_mb()
    if file_size and file_size > limit_mb * 1024 * 1024:
        hint = (
            "建議：以較低位元率壓縮後再傳（例如 32-64kbps 的 opus/m4a，"
            "1 小時錄音約 15-28MB），改用 CLI 模式直接處理原始檔，"
            "或自架 Bot API server 解除限制（見 docker-compose.yml）。"
            if limit_mb == _TELEGRAM_MAX_FILE_MB
            else "請改用 CLI 模式處理此檔案。"
        )
        await update.message.reply_text(
            f"⚠️ 檔案約 {file_size / 1024 / 1024:.0f}MB，"
            f"超過目前 Bot API 的 {limit_mb}MB 下載上限。\n\n{hint}"
        )
        return

    processing_msg = None
    status = None
    temp_input = None
    temp_output = None
    shared_src = None  # 自架 local mode 下 server 寫進共享目錄的原始檔
    process_start = monotonic()
    display_name = _display_file_name(file_name)
    queue_entry, ahead = _enqueue_transcription(display_name)
    logger.info(f"加入轉錄佇列：{display_name}（前面 {ahead} 件）")
    _processing_audio_count += 1
    _last_audio_activity_at = monotonic()

    try:
        # 收件通知依 FIFO 順序逐一送出，避免並發 API 延遲顛倒 2、3 的顯示順序。
        processing_msg = await _send_queue_notice(update, queue_entry)
        status = _TranscriptionStatus(processing_msg, display_name)

        # 1. 下載檔案
        # local 模式下 server 要先從 Telegram 抓完整檔才回應，
        # 大檔會超過 PTB 預設的 read_timeout=5 秒
        file = await context.bot.get_file(file_id, read_timeout=180)
        suffix = ".ogg"  # 預設（Telegram voice 通常是 ogg）
        if file_name:
            _, ext = os.path.splitext(file_name)
            if ext:
                suffix = ext

        temp_fd, temp_input = tempfile.mkstemp(suffix=suffix, prefix="tg_audio_")
        os.close(temp_fd)

        local_path = _resolve_local_file_path(file.file_path)
        if local_path:
            # 自架 local mode：server 已把檔案寫進共享目錄，直接複製
            # （丟 worker thread，大檔複製不卡 event loop）；
            # 原始檔統一在 finally 刪，複製或轉錄失敗也不留 2GB 殘檔
            shared_src = local_path
            await asyncio.to_thread(shutil.copyfile, local_path, temp_input)
        else:
            await file.download_to_drive(temp_input)
        logger.info(f"已下載音訊檔案：{temp_input}（{file_name or 'voice'}）")

        # 取音檔時長（失敗回 None，只影響統計顯示與上限檢查，不中斷流程）
        duration_sec = await asyncio.to_thread(_probe_duration_sec, temp_input)

        # 時長上限：整檔解碼進 RAM，超長檔會壓垮記憶體，進轉錄佇列前先擋
        limit_msg = _duration_limit_message(duration_sec, _config)
        if limit_msg:
            logger.warning(
                f"音檔時長 {duration_sec:.0f}s 超過上限，拒絕轉錄：{file_name or 'voice'}"
            )
            await status.finish(limit_msg)
            return

        # /stop 檢查：下載期間被取消就不進轉錄席位
        if queue_entry.cancel_event.is_set():
            await status.finish(f"⏹️ 已取消：{display_name}")
            return

        # 2. 轉錄：丟到 worker thread 執行，避免同步推論卡死 bot 的 event loop
        #    （否則轉錄期間 bot 對所有使用者完全無回應）；lock 讓推論一次一件
        async with _transcription_slot(processing_msg, queue_entry):
            # 排隊等待期間被 /stop 取消：輪到也直接跳過
            if queue_entry.cancel_event.is_set():
                await status.finish(f"⏹️ 已取消：{display_name}")
                return
            # 席位內（持轉錄鎖）模型不可能被切換：此時仍為 None 代表
            # 先前的切換雙重失敗，明確告知而非丟 generic 錯誤
            if _model is None:
                await status.finish(
                    "❌ 模型目前不可用（切換失敗後尚未恢復），"
                    "請用 /model 重新載入後再傳一次。"
                )
                return
            # 持鎖期間引擎不會變，在此快照供完成訊息標註——
            # 鎖釋放後到訊息送出前可能發生切換，屆時全域值會標錯
            engine_used = _config.asr_engine if _config else ""
            try:
                result = await _run_transcription_worker(
                    temp_input, queue_entry.cancel_event, status
                )
            except TranscriptionCancelled:
                logger.info(f"轉錄已由 /stop 取消：{display_name}")
                await status.finish(f"⏹️ 已取消：{display_name}")
                return
            # 最後一段／單段／direct 路徑的取消在 worker 內沒有下一個
            # 檢查點，會正常跑完——以結果發布前的最終檢查兜底，
            # 已按停止就不得回傳逐字稿（與「已送出停止」的承諾一致）
            if queue_entry.cancel_event.is_set():
                logger.info(f"轉錄完成但已被 /stop 取消，不回傳：{display_name}")
                await status.finish(f"⏹️ 已取消：{display_name}")
                return

        if not result.text.strip() and not (result.formatted_text or "").strip():
            await status.finish("🔇 未偵測到語音內容，請確認音訊是否包含人聲。")
            return

        # 3. 準備回覆內容
        output_text = result.formatted_text or result.text
        # 語言代碼轉成使用者看得懂的名稱(輸出經 OpenCC 轉繁,zh 即繁體中文)
        lang_display = {"zh": "繁體中文"}.get(result.language, result.language)
        lang_info = f"🌐 語言：{lang_display}\n" if lang_display else ""

        # 4. 不論長短，一律以 txt 檔回傳逐字稿
        temp_fd, temp_output = tempfile.mkstemp(suffix=".txt", prefix="transcript_")
        os.close(temp_fd)

        with open(temp_output, "w", encoding="utf-8") as f:
            f.write(output_text)
            # 檔尾保留換行，維持文字檔好習慣
            if not output_text.endswith("\n"):
                f.write("\n")

        stem = os.path.splitext(file_name)[0] if file_name else "transcript"
        # 從開始接收算到逐字稿準備完成，包含下載、檢查、排隊與實際轉錄。
        elapsed_sec = monotonic() - process_start
        stats_line = _format_stats_line(duration_sec, elapsed_sec)
        # 標註使用的模型：用轉錄席位內的快照，不讀全域（見席位內註解）
        engine_tag = (
            f"🤖 模型：{_engine_display(engine_used)}\n" if engine_used else ""
        )
        # 字數算辨識出的文字，不含時間戳與語者標籤（逐段短句時那些會佔掉一半）
        char_count = len(result.text.strip()) or len(output_text)
        await status.finish(
            f"{lang_info}{engine_tag}✅ 轉錄完成（{char_count} 字）\n"
            f"{stats_line}逐字稿檔案如下。"
        )
        with open(temp_output, "rb") as doc_file:
            await update.message.reply_document(
                document=doc_file,
                filename=f"{stem}_逐字稿.txt",
                caption="📝 完整逐字稿",
            )
        logger.info(f"已回傳逐字稿檔案（{char_count} 字）")

    except Exception as e:
        logger.error(f"處理音訊時發生錯誤：{e}", exc_info=True)
        try:
            # 詳細錯誤只留在伺服器日誌，避免內部路徑等資訊外洩給使用者
            user_msg = (
                "❌ 處理音訊時發生錯誤，請稍後再試，"
                "或確認檔案是否為有效的音訊格式。"
            )
            if status is not None:
                await status.finish(user_msg)
            else:
                # 「處理中」提示本身發送失敗:改直接回覆
                await update.message.reply_text(user_msg)
        except Exception:
            pass

    finally:
        # 下載/格式/時長檢查等若在進 slot 前失敗，也不能永久堵住後續 FIFO。
        _finish_queue_entry(queue_entry)
        # 清除共享目錄的原始檔（同一檔案重傳時 server 會自動重新下載，無副作用）
        if shared_src:
            try:
                os.remove(shared_src)
            except FileNotFoundError:
                pass
            except OSError as e:
                logger.warning(f"清理共享目錄音檔失敗：{shared_src}（{e}）")
        # 清除暫存檔
        paths_to_clean = [p for p in [temp_input, temp_output] if p]
        if paths_to_clean:
            cleanup_temp_files(*paths_to_clean)
        _processing_audio_count -= 1
        _last_audio_activity_at = monotonic()


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """處理語音訊息。"""
    if update.message is None or update.effective_user is None:
        return  # channel_post 等非私訊 update:無授權主體,直接忽略
    logger = _get_logger()
    logger.info(f"收到語音訊息，來自使用者 {update.effective_user.id}")
    voice = update.message.voice
    await _process_audio(
        update, context, voice.file_id,
        file_name="voice.ogg", file_size=voice.file_size,
    )


async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """處理音訊檔案。"""
    if update.message is None or update.effective_user is None:
        return  # channel_post 等非私訊 update:無授權主體,直接忽略
    logger = _get_logger()
    audio = update.message.audio

    if audio.file_name and not is_supported_audio(audio.file_name):
        await update.message.reply_text(
            "⚠️ 不支援此檔案格式。\n"
            "支援格式：m4a、mp3、ogg、flac、wav、opus、aac"
        )
        return

    logger.info(
        f"收到音訊檔案：{audio.file_name}，來自使用者 {update.effective_user.id}"
    )
    await _process_audio(
        update, context, audio.file_id,
        file_name=audio.file_name, file_size=audio.file_size,
    )


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """處理文件上傳（音訊格式）。"""
    if update.message is None or update.effective_user is None:
        return  # channel_post 等非私訊 update:無授權主體,直接忽略
    logger = _get_logger()
    doc = update.message.document

    if not doc.file_name:
        await update.message.reply_text("⚠️ 無法辨識檔案類型，請上傳音訊檔案。")
        return

    if not is_supported_audio(doc.file_name):
        await update.message.reply_text(
            "⚠️ 不支援此檔案格式。\n"
            "支援格式：m4a、mp3、ogg、flac、wav、opus、aac"
        )
        return

    logger.info(
        f"收到文件上傳：{doc.file_name}，來自使用者 {update.effective_user.id}"
    )
    await _process_audio(
        update, context, doc.file_id,
        file_name=doc.file_name, file_size=doc.file_size,
    )


async def handle_error(update, context) -> None:
    """全域 error handler:漏出 handler 的例外進自家日誌,而非只進 PTB 內部 logger。"""
    _get_logger().error(
        f"未攔截的 handler 例外：{context.error}", exc_info=context.error
    )


def _daily_cleanup_once() -> None:
    """
    清一次超過 24 小時的殘檔：本機暫存檔，以及遠端引擎的上傳殘檔。

    bot 常駐數月不重啟時，工作中途被殺留下的雲端上傳檔只靠這裡回收。
    """
    cleanup_stale_temp_files(24.0)
    sweep = getattr(_model, "cleanup_stale_uploads", None)
    if sweep is None:
        return
    try:
        sweep(24.0)
    except Exception as e:
        _get_logger().warning(f"每日清理遠端上傳殘檔失敗：{e}")


async def _daily_cleanup_loop() -> None:
    """每 24 小時清一次超齡殘檔（bot crash 過的話啟動清理才是主力，這是兜底）。"""
    while True:
        await asyncio.sleep(24 * 3600)
        await asyncio.to_thread(_daily_cleanup_once)


# 關機已開始（_BotApplication.stop）；之後才入列的工作一律標成取消
_shutting_down = False


def _cancel_all_transcriptions() -> int:
    """設起佇列中每件工作（含轉錄中的那件）的取消旗標，回傳件數。"""
    entries = list(_transcription_queue)
    for entry in entries:
        entry.cancel_event.set()
    return len(entries)


class _BotApplication(Application):
    """
    關機時先取消所有轉錄，再交給框架收尾。

    PTB 的 stop() 會等處理中的 handler 自己結束、不會取消它們；轉錄可能還要
    跑很久，docker 30 秒後就強制結束，遠端引擎的雲端工作會沒人取消、繼續計費。
    先設取消旗標，本機引擎在下一個檢查點停下，遠端引擎則取消雲端工作。
    """

    async def stop(self) -> None:
        global _shutting_down
        _shutting_down = True
        count = _cancel_all_transcriptions()
        if count:
            _get_logger().info(f"關機：已要求停止 {count} 件轉錄")
        await super().stop()


def create_bot(model, config: AppConfig) -> Application:
    """
    建立 Telegram Bot Application。

    Args:
        model: 已載入的 ASR 模型。
        config: 應用程式設定。

    Returns:
        Application: Telegram Bot Application。
    """
    global _model, _config, _active_transcription_name
    global _processing_audio_count, _last_audio_activity_at
    global _model_released_for_idle, _shutting_down
    _model = model
    _config = config
    _shutting_down = False
    _transcription_queue.clear()
    _active_transcription_name = None
    _processing_audio_count = 0
    _last_audio_activity_at = monotonic()
    _model_released_for_idle = False

    logger = get_logger(__name__, config.log_level)
    logger.info("正在建立 Telegram Bot...")
    # 無條件清上一輪殘留（0 小時門檻）：crash 後幾秒內自動重啟時，
    # 殘檔還很新，24 小時門檻會全部漏掉，之後常駐數月都沒機會再清
    cleanup_stale_temp_files(max_age_hours=0.0)

    async def _register_commands(application: Application) -> None:
        """啟動時註冊 Telegram 指令選單（使用者打 / 時的自動補全提示）。"""
        from telegram import BotCommand

        await application.bot.set_my_commands(
            [BotCommand(cmd, desc) for cmd, desc in BOT_COMMANDS]
        )
        logger.info(f"已註冊 {len(BOT_COMMANDS)} 個指令選單提示")
        # 常駐容器只有重啟才會走上面的啟動清理，另排每日清理兜底
        # （24 小時門檻：處理中的暫存檔不會超齡，不會誤刪）
        application.bot_data["cleanup_task"] = asyncio.create_task(
            _daily_cleanup_loop()
        )
        if config.firered_idle_timeout_sec > 0:
            application.bot_data["model_idle_task"] = asyncio.create_task(
                _model_idle_release_loop()
            )

    async def _cancel_background_tasks(application: Application) -> None:
        for key in ("cleanup_task", "model_idle_task"):
            task = application.bot_data.get(key)
            if task:
                task.cancel()

    # concurrent_updates：讓指令/訊息在轉錄期間仍可即時回應
    # （推論本身由 _transcribe_lock 序列化，不會並發吃 GPU）
    builder = (
        Application.builder()
        .application_class(_BotApplication)
        .token(config.telegram_bot_token)
        .concurrent_updates(True)
        .post_init(_register_commands)
        .post_shutdown(_cancel_background_tasks)
    )

    # 自架 Bot API server：切換 base_url，解除 20MB 下載限制。
    # local_mode 需與 server 的 TELEGRAM_LOCAL=1 配對：getFile 回傳共享目錄
    # 的絕對路徑，PTB 直接從磁碟複製，不走 HTTP 下載。
    if config.telegram_api_base_url:
        base = config.telegram_api_base_url
        builder = (
            builder
            .base_url(f"{base}/bot")
            .base_file_url(f"{base}/file/bot")
            .local_mode(True)
        )
        logger.info(f"使用自架 Bot API server：{base}（檔案上限 {_LOCAL_API_MAX_FILE_MB}MB）")

    app = builder.build()

    # 漏出個別 handler 的例外(如「處理中」訊息發送失敗)進自家日誌
    app.add_error_handler(handle_error)

    # 註冊指令處理器
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("model", cmd_model))
    app.add_handler(CallbackQueryHandler(handle_model_callback, pattern=r"^model:"))
    app.add_handler(CommandHandler("stop", cmd_stop))
    app.add_handler(CallbackQueryHandler(handle_stop_callback, pattern=r"^stop:"))

    # 註冊訊息處理器
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.AUDIO, handle_audio))
    app.add_handler(
        MessageHandler(filters.Document.ALL, handle_document)
    )

    logger.info("Telegram Bot 建立完成 ✓")
    return app
