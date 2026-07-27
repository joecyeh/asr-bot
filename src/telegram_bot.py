"""
Telegram Bot 模組。

接收使用者上傳的音訊檔案，進行語音辨識後回傳逐字稿。
"""

import asyncio
import os
import shutil
import subprocess
import tempfile
from contextlib import asynccontextmanager, suppress
from time import monotonic

import torch
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .audio_utils import cleanup_stale_temp_files, cleanup_temp_files, is_supported_audio
from .config import AppConfig
from .logger import get_logger
from .transcriber import TranscriptResult, _format_time, transcribe_file


# 模型實例（由 setup_bot 時注入）
_model = None
_config = None

# Telegram Bot API 的 getFile 下載硬限制（MB）：官方雲端 20MB，自架 server 2GB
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

# 序列化 ASR 推論，避免多使用者同時觸發 GPU OOM
_transcribe_lock = asyncio.Lock()
# 正在等待上面這把鎖的請求數（不含目前正在轉錄的那一件）。
# 只在 asyncio event loop thread 內修改，不需要另一把同步鎖。
_transcribe_waiter_count = 0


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


@asynccontextmanager
async def _transcription_slot(processing_msg):
    """
    依抵達順序取得唯一的 ASR 轉錄席位，並更新使用者看得到的佇列狀態。

    `asyncio.Lock` 保證等待者依序取得鎖；額外計數只用來顯示加入當下
    前面還有幾件。排隊提示送出期間就先建立 acquire task，避免 Telegram
    API 回應速度改變原本的排隊順序。
    """
    global _transcribe_waiter_count

    ahead = int(_transcribe_lock.locked()) + _transcribe_waiter_count
    acquired = False

    if ahead:
        _transcribe_waiter_count += 1
        acquire_task = None
        registered_as_waiter = True

        async def _acquire_registered_waiter():
            """取得或取消鎖時立刻移出等待計數，避免已持鎖者仍被重複計入。"""
            nonlocal registered_as_waiter
            global _transcribe_waiter_count
            try:
                return await _transcribe_lock.acquire()
            finally:
                if registered_as_waiter:
                    _transcribe_waiter_count -= 1
                    registered_as_waiter = False

        try:
            # 先註冊 lock waiter，佇列順序不受 edit_text 網路延遲影響。
            acquire_task = asyncio.create_task(_acquire_registered_waiter())
            await _edit_transcription_status(
                processing_msg,
                f"⏳ 已加入轉錄佇列，前面還有 {ahead} 件，請稍候..."
            )
            await acquire_task
            acquired = True
        except BaseException:
            # handler 被取消時，不可在背景偷拿鎖或永久卡住。
            if acquire_task is not None:
                if acquire_task.done() and not acquire_task.cancelled():
                    with suppress(BaseException):
                        acquired = bool(acquire_task.result())
                else:
                    acquire_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await acquire_task
            if acquired:
                _transcribe_lock.release()
            raise
        finally:
            # create_task 本身若失敗，巢狀 coroutine 沒機會執行 finally。
            if registered_as_waiter:
                _transcribe_waiter_count -= 1
                registered_as_waiter = False
    else:
        await _transcribe_lock.acquire()
        acquired = True

    try:
        await _edit_transcription_status(
            processing_msg, "🎙️ 正在轉錄音訊，請稍候..."
        )
        yield
    finally:
        if acquired:
            _transcribe_lock.release()


async def _run_transcription_worker(temp_input: str) -> TranscriptResult:
    """
    在 worker thread 跑同步轉錄；handler 取消時仍等 worker 真正結束。

    `asyncio.to_thread` 只能取消等待它的 coroutine，無法停止已開始的 thread。
    若取消後立刻離開 `_transcription_slot`，下一件會在前一件仍使用 GPU 時進場。
    因此以 shield 保住 worker，直到它完成後才把取消傳回呼叫端並釋放鎖。
    """
    worker_task = asyncio.create_task(
        asyncio.to_thread(transcribe_file, _model, temp_input, _config)
    )
    try:
        return await asyncio.shield(worker_task)
    except asyncio.CancelledError as cancelled:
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
        "👥 可選：啟用語者標籤後會標註說話者。\n"
        "🖥️ /status 可查看伺服器狀態。"
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """處理 /help 指令。"""
    await update.message.reply_text(
        "📖 使用說明：\n\n"
        "1️⃣ 按住聊天室的 🎤 麥克風即時錄音，放開送出；\n"
        "2️⃣ 或按 📎 迴紋針上傳現成的音檔（m4a / mp3 / wav…）\n"
        "3️⃣ 稍等片刻，我會回傳逐字稿\n\n"
        "🖥️ /status — 查看伺服器 GPU / RAM 狀態與目前模型\n\n"
        "💡 逐字稿一律以 .txt 檔案回傳，並附上語言、音檔時長與"
        "包含排隊等待的總處理耗時。"
    )


# Bot 指令描述（主程式可用 set_my_commands 註冊）
BOT_COMMANDS = [
    ("start", "顯示歡迎訊息與功能簡介"),
    ("help", "顯示使用說明"),
    ("status", "查看伺服器 GPU / RAM 狀態"),
]


def _gpu_status_text() -> str:
    """
    以 nvidia-smi 組出 GPU 狀態文字；無 GPU 或查詢失敗時回傳對應說明。
    """
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return "🖥️ GPU：查詢失敗（nvidia-smi 無輸出）"
        lines = []
        for row in proc.stdout.strip().splitlines():
            name, used, total, util, temp = [x.strip() for x in row.split(",")]
            used_gb, total_gb = int(used) / 1024, int(total) / 1024
            pct = int(used) / int(total) * 100
            lines.append(
                f"🖥️ GPU：{name}\n"
                f"📈 VRAM：{used_gb:.1f} / {total_gb:.1f} GB（{pct:.0f}%）\n"
                f"⚙️ 使用率：{util}%｜🌡️ 溫度：{temp}°C"
            )
        return "\n".join(lines)
    except FileNotFoundError:
        return "🖥️ GPU：無（找不到 nvidia-smi）"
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
    busy = _transcribe_lock.locked()
    state = "🔴 轉錄中" if busy else "🟢 閒置"

    parts = [f"🤖 模型：{engine}｜{state}", gpu_text]
    if ram_text:
        parts.append(ram_text)
    await update.message.reply_text("\n".join(parts))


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
    global _model, _config

    if _model is None or _config is None:
        await update.message.reply_text("❌ 系統尚未就緒，請稍後再試。")
        return

    if await _reject_if_unauthorized(update):
        return

    # 下載上限預檢：官方雲端 API 20MB，自架 server 2GB
    limit_mb = _max_file_mb()
    if file_size and file_size > limit_mb * 1024 * 1024:
        hint = (
            "建議：以較低位元率壓縮後再傳（例如 32-64kbps 的 opus/m4a，"
            "1 小時錄音約 15-28MB），改用 CLI 模式直接處理原始檔，"
            "或自架 Bot API server 解除限制（見 docker-compose.telegram-api.yml）。"
            if limit_mb == _TELEGRAM_MAX_FILE_MB
            else "請改用 CLI 模式處理此檔案。"
        )
        await update.message.reply_text(
            f"⚠️ 檔案約 {file_size / 1024 / 1024:.0f}MB，"
            f"超過目前 Bot API 的 {limit_mb}MB 下載上限。\n\n{hint}"
        )
        return

    processing_msg = None
    temp_input = None
    temp_output = None
    shared_src = None  # 自架 local mode 下 server 寫進共享目錄的原始檔
    process_start = monotonic()

    try:
        # 通知使用者正在處理（放 try 內：限流/網路抖動時走統一錯誤回報,
        # 不會靜默失敗讓使用者以為 bot 沒反應）
        processing_msg = await update.message.reply_text(
            "⏳ 正在接收並檢查音訊，請稍候..."
        )

        # 1. 下載檔案
        file = await context.bot.get_file(file_id)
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
            await processing_msg.edit_text(limit_msg)
            return

        # 2. 轉錄：丟到 worker thread 執行，避免同步推論卡死 bot 的 event loop
        #    （否則轉錄期間 bot 對所有使用者完全無回應）；lock 讓推論一次一件
        async with _transcription_slot(processing_msg):
            result = await _run_transcription_worker(temp_input)

        if not result.text.strip() and not (result.formatted_text or "").strip():
            await processing_msg.edit_text("🔇 未偵測到語音內容，請確認音訊是否包含人聲。")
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
        await processing_msg.edit_text(
            f"{lang_info}✅ 轉錄完成（{len(output_text)} 字）\n"
            f"{stats_line}逐字稿檔案如下。"
        )
        with open(temp_output, "rb") as doc_file:
            await update.message.reply_document(
                document=doc_file,
                filename=f"{stem}_逐字稿.txt",
                caption="📝 完整逐字稿",
            )
        logger.info(f"已回傳逐字稿檔案（{len(output_text)} 字）")

    except Exception as e:
        logger.error(f"處理音訊時發生錯誤：{e}", exc_info=True)
        try:
            # 詳細錯誤只留在伺服器日誌，避免內部路徑等資訊外洩給使用者
            user_msg = (
                "❌ 處理音訊時發生錯誤，請稍後再試，"
                "或確認檔案是否為有效的音訊格式。"
            )
            if processing_msg:
                await processing_msg.edit_text(user_msg)
            else:
                # 「處理中」提示本身發送失敗:改直接回覆
                await update.message.reply_text(user_msg)
        except Exception:
            pass

    finally:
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


async def _daily_cleanup_loop() -> None:
    """每 24 小時清一次超齡殘檔（bot crash 過的話啟動清理才是主力，這是兜底）。"""
    while True:
        await asyncio.sleep(24 * 3600)
        await asyncio.to_thread(cleanup_stale_temp_files, 24.0)


def create_bot(model, config: AppConfig) -> Application:
    """
    建立 Telegram Bot Application。

    Args:
        model: 已載入的 ASR 模型。
        config: 應用程式設定。

    Returns:
        Application: Telegram Bot Application。
    """
    global _model, _config, _transcribe_waiter_count
    _model = model
    _config = config
    _transcribe_waiter_count = 0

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

    async def _cancel_daily_cleanup(application: Application) -> None:
        task = application.bot_data.get("cleanup_task")
        if task:
            task.cancel()

    # concurrent_updates：讓指令/訊息在轉錄期間仍可即時回應
    # （推論本身由 _transcribe_lock 序列化，不會並發吃 GPU）
    builder = (
        Application.builder()
        .token(config.telegram_bot_token)
        .concurrent_updates(True)
        .post_init(_register_commands)
        .post_shutdown(_cancel_daily_cleanup)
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

    # 註冊訊息處理器
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.AUDIO, handle_audio))
    app.add_handler(
        MessageHandler(filters.Document.ALL, handle_document)
    )

    logger.info("Telegram Bot 建立完成 ✓")
    return app
