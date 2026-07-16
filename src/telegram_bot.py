"""
Telegram Bot 模組。

接收使用者上傳的音訊檔案，進行語音辨識後回傳逐字稿。
"""

import asyncio
import gc
import os
import shutil
import subprocess
import tempfile
import time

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
from .audio_utils import cleanup_temp_files, is_supported_audio
from .config import AppConfig, SUPPORTED_ENGINES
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
    組出「🎧 音檔時長：MM:SS｜⏱️ 處理耗時：N 秒」統計列（含結尾換行）。

    缺哪項就略過哪項；兩項都沒有時回傳空字串。
    """
    parts = []
    if duration_sec is not None:
        parts.append(f"🎧 音檔時長：{_format_time(duration_sec)}")
    if elapsed_sec is not None:
        parts.append(f"⏱️ 處理耗時：{round(elapsed_sec)} 秒")
    if not parts:
        return ""
    return "｜".join(parts) + "\n"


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
        "🔧 /model 可查看或切換語音辨識模型（breeze / qwen / sensevoice）。"
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """處理 /help 指令。"""
    await update.message.reply_text(
        "📖 使用說明：\n\n"
        "1️⃣ 直接傳送語音訊息（Voice Message）\n"
        "2️⃣ 或上傳音訊檔案（Audio / Document）\n"
        "3️⃣ 等待幾秒鐘，我會回傳逐字稿\n\n"
        "🔧 /model — 查看目前模型，並可用按鈕切換\n"
        "🔧 /model <名稱> — 直接切換模型（breeze / qwen / sensevoice），"
        "重啟後回到 .env 設定\n"
        "🖥️ /status — 查看伺服器 GPU / RAM 狀態與目前模型\n\n"
        "💡 逐字稿一律以 .txt 檔案回傳，並附上語言、音檔時長與處理耗時。"
    )


# /model 指令的按鈕清單（label, engine）
_MODEL_BUTTONS = [
    ("🇹🇼 Breeze（台灣中文）", "breeze"),
    ("🌏 Qwen（多語）", "qwen"),
    ("⚡ SenseVoice（快速）", "sensevoice"),
]

# Bot 指令描述（主程式可用 set_my_commands 註冊）
BOT_COMMANDS = [
    ("start", "顯示歡迎訊息與功能簡介"),
    ("help", "顯示使用說明"),
    ("model", "查看或切換語音辨識模型"),
    ("status", "查看伺服器 GPU / RAM 狀態"),
]


def _model_keyboard() -> InlineKeyboardMarkup:
    """建立模型切換的 inline keyboard（點按鈕即切換）。"""
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(label, callback_data=f"model:{engine}")]
        for label, engine in _MODEL_BUTTONS
    ])


async def _switch_model(target: str, edit) -> None:
    """
    執行模型切換（/model 指令與按鈕 callback 共用）。

    在 _transcribe_lock 內先卸載舊模型、再載入新模型；載入失敗回退原模型。
    切換為 runtime 狀態，不寫回 .env——重啟後回到 .env 的 ASR_ENGINE。

    Args:
        target: 目標引擎名稱（已通過白名單與 SUPPORTED_ENGINES 驗證）。
        edit: async callable(text)，用於更新進度／結果訊息。
    """
    global _model, _config
    logger = _get_logger()

    # 在轉錄鎖內切換，避免轉錄進行到一半時換掉模型
    async with _transcribe_lock:
        old_engine = _config.asr_engine

        # 先卸載舊模型釋放記憶體（GPU 可能同時放不下兩個模型）
        old_model = _model
        _model = None
        del old_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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
                await edit(
                    f"❌ 切換至 {target} 失敗，已回退至 {old_engine} 模型。"
                )
            except Exception as e2:
                logger.error(f"回退模型 {old_engine} 重載失敗：{e2}", exc_info=True)
                await edit(
                    f"❌ 切換至 {target} 失敗，且回退 {old_engine} 也失敗，"
                    "目前無法轉錄，請聯絡管理員重啟 Bot。"
                )
            return

    logger.info(f"ASR 模型已切換：{old_engine} → {target}")
    await edit(
        f"✅ 已切換至 {target} 模型。\n"
        "＊重啟後將回到 .env 的 ASR_ENGINE 設定。"
    )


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

    engines_text = " / ".join(SUPPORTED_ENGINES)

    # 無參數：顯示目前模型與切換按鈕
    if not context.args:
        await update.message.reply_text(
            f"🔧 目前模型：{_config.asr_engine}\n\n"
            "點下方按鈕切換模型（或用 /model <名稱>）：\n"
            "＊切換僅在本次執行期間有效，重啟後回到 .env 的 ASR_ENGINE 設定。",
            reply_markup=_model_keyboard(),
        )
        return

    target = context.args[0].strip().lower()
    if target not in SUPPORTED_ENGINES:
        await update.message.reply_text(
            f"⚠️ 未知的模型：{target}\n可用模型：{engines_text}"
        )
        return

    if target == _config.asr_engine.lower():
        await update.message.reply_text(f"ℹ️ 目前已是 {target} 模型，無需切換。")
        return

    user = update.effective_user
    logger.info(
        f"使用者 {user.id if user else '(unknown)'} 要求切換模型："
        f"{_config.asr_engine} → {target}"
    )
    notice = await update.message.reply_text(
        f"⏳ 正在切換模型至 {target}，請稍候...\n（首次使用需下載模型權重）"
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
    if target not in SUPPORTED_ENGINES:
        await query.edit_message_text(
            f"⚠️ 未知的模型：{target}\n可用模型：{' / '.join(SUPPORTED_ENGINES)}"
        )
        return

    if target == _config.asr_engine.lower():
        await query.edit_message_text(f"ℹ️ 目前已是 {target} 模型，無需切換。")
        return

    logger.info(
        f"使用者 {user.id if user else '(unknown)'} 透過按鈕要求切換模型："
        f"{_config.asr_engine} → {target}"
    )
    # 把按鈕訊息改為切換中（同時移除按鈕，避免重複點擊）
    await query.edit_message_text(
        f"⏳ 正在切換模型至 {target}，請稍候...\n（首次使用需下載模型權重）"
    )
    await _switch_model(target, query.edit_message_text)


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

    # 通知使用者正在處理
    processing_msg = await update.message.reply_text(
        "⏳ 正在處理音訊，請稍候...\n"
        "（較長的音訊可能需要數分鐘）"
    )

    temp_input = None
    temp_output = None

    try:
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
            # （丟 worker thread，大檔複製不卡 event loop）
            await asyncio.to_thread(shutil.copyfile, local_path, temp_input)
            # 複製完即刪共享目錄的原始檔，避免大檔累積吃滿磁碟
            # （同一檔案重傳時 server 會自動重新下載，無副作用）
            try:
                os.remove(local_path)
            except OSError as e:
                logger.warning(f"清理共享目錄音檔失敗：{local_path}（{e}）")
        else:
            await file.download_to_drive(temp_input)
        logger.info(f"已下載音訊檔案：{temp_input}（{file_name or 'voice'}）")

        # 取音檔時長（失敗回 None，只影響統計顯示，不中斷流程）
        duration_sec = await asyncio.to_thread(_probe_duration_sec, temp_input)

        # 2. 轉錄：丟到 worker thread 執行，避免同步推論卡死 bot 的 event loop
        #    （否則轉錄期間 bot 對所有使用者完全無回應）；lock 讓推論一次一件
        async with _transcribe_lock:
            transcribe_start = time.monotonic()
            result: TranscriptResult = await asyncio.to_thread(
                transcribe_file, _model, temp_input, _config
            )
            elapsed_sec = time.monotonic() - transcribe_start

        if not result.text.strip():
            await processing_msg.edit_text("🔇 未偵測到語音內容，請確認音訊是否包含人聲。")
            return

        # 3. 準備回覆內容
        output_text = result.formatted_text or result.text
        lang_info = f"🌐 語言：{result.language}\n" if result.language else ""

        # 4. 不論長短，一律以 txt 檔回傳逐字稿
        temp_fd, temp_output = tempfile.mkstemp(suffix=".txt", prefix="transcript_")
        os.close(temp_fd)

        with open(temp_output, "w", encoding="utf-8") as f:
            f.write(output_text)
            # 檔尾保留換行，維持文字檔好習慣
            if not output_text.endswith("\n"):
                f.write("\n")

        stem = os.path.splitext(file_name)[0] if file_name else "transcript"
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
            await processing_msg.edit_text(
                "❌ 處理音訊時發生錯誤，請稍後再試，"
                "或確認檔案是否為有效的音訊格式。"
            )
        except Exception:
            pass

    finally:
        # 清除暫存檔
        paths_to_clean = [p for p in [temp_input, temp_output] if p]
        if paths_to_clean:
            cleanup_temp_files(*paths_to_clean)


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """處理語音訊息。"""
    logger = _get_logger()
    logger.info(f"收到語音訊息，來自使用者 {update.effective_user.id}")
    voice = update.message.voice
    await _process_audio(
        update, context, voice.file_id,
        file_name="voice.ogg", file_size=voice.file_size,
    )


async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """處理音訊檔案。"""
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


def _cleanup_stale_temp_files(max_age_hours: float = 24.0) -> None:
    """清理 crash 殘留的暫存檔（tg_audio_* / transcript_*，超過 max_age_hours）。"""
    import glob
    import time

    cutoff = time.time() - max_age_hours * 3600
    tmp_dir = tempfile.gettempdir()
    removed = 0
    for pattern in ("tg_audio_*", "transcript_*"):
        for path in glob.glob(os.path.join(tmp_dir, pattern)):
            try:
                if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                    os.remove(path)
                    removed += 1
            except OSError:
                pass
    if removed:
        get_logger(__name__).info(f"已清理 {removed} 個過期暫存檔")


def create_bot(model, config: AppConfig) -> Application:
    """
    建立 Telegram Bot Application。

    Args:
        model: 已載入的 ASR 模型。
        config: 應用程式設定。

    Returns:
        Application: Telegram Bot Application。
    """
    global _model, _config
    _model = model
    _config = config

    logger = get_logger(__name__, config.log_level)
    logger.info("正在建立 Telegram Bot...")
    _cleanup_stale_temp_files()

    async def _register_commands(application: Application) -> None:
        """啟動時註冊 Telegram 指令選單（使用者打 / 時的自動補全提示）。"""
        from telegram import BotCommand

        await application.bot.set_my_commands(
            [BotCommand(cmd, desc) for cmd, desc in BOT_COMMANDS]
        )
        logger.info(f"已註冊 {len(BOT_COMMANDS)} 個指令選單提示")

    # concurrent_updates：讓指令/訊息在轉錄期間仍可即時回應
    # （推論本身由 _transcribe_lock 序列化，不會並發吃 GPU）
    builder = (
        Application.builder()
        .token(config.telegram_bot_token)
        .concurrent_updates(True)
        .post_init(_register_commands)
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

    # 註冊指令處理器
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("model", cmd_model))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CallbackQueryHandler(handle_model_callback, pattern=r"^model:"))

    # 註冊訊息處理器
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.AUDIO, handle_audio))
    app.add_handler(
        MessageHandler(filters.Document.ALL, handle_document)
    )

    logger.info("Telegram Bot 建立完成 ✓")
    return app
