"""
Telegram 送給使用者的文字（純函式，不碰 Telegram API）。

訊息以 HTML 格式送出（create_bot 設定 Defaults(parse_mode=HTML)）：標題用 <b>，
所有動態內容（檔名、使用者輸入、GPU 型號…）一律經 html.escape，靜態文字不含
< > &。版型：第一行「圖示 <b>標題</b>　檔名」，空一行接「圖示 標籤：值」明細，
建議放最後一行並以 💡 開頭。
"""

import math
import re
from html import escape


def format_duration_zh(seconds: float) -> str:
    """59 秒／1 分 1 秒／1 小時 9 分：音檔長度與處理時間用。"""
    total = int(seconds)
    if total < 60:
        return f"{total} 秒"
    if total < 3600:
        minutes, secs = divmod(total, 60)
        return f"{minutes} 分 {secs} 秒" if secs else f"{minutes} 分"
    hours, minutes = total // 3600, total % 3600 // 60
    return f"{hours} 小時 {minutes} 分" if minutes else f"{hours} 小時"


def format_step_time(seconds: float) -> str:
    """進度清單裡單一步驟的耗時，m:ss。"""
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}:{secs:02d}"


def title_line(icon: str, title: str, name: str | None = None) -> str:
    """第一行：圖示＋粗體標題，有檔名時以全形空白接在後面。"""
    line = f"{icon} <b>{title}</b>"
    return f"{line}　{escape(name)}" if name else line


# --- 收件、排隊與結束 ---


def receiving(name: str) -> str:
    return f"{title_line('📥', '接收中', name)}\n正在下載並檢查檔案…"


def queued(name: str, ahead: int) -> str:
    return f"{title_line('⏳', '排隊中', name)}\n前面還有 {ahead} 件，輪到時會自動開始。"


def cancelled(name: str) -> str:
    return title_line("⏹️", "已取消", name)


def no_speech(name: str) -> str:
    return f"{title_line('🔇', '沒有偵測到語音', name)}\n請確認錄音裡有人聲，或靠近麥克風再錄一次。"


def failed(name: str) -> str:
    return (
        f"{title_line('❌', '轉錄失敗', name)}\n處理時發生錯誤，請稍後再傳一次。\n"
        "💡 一直失敗的話，請確認檔案能正常播放。"
    )


def too_long(name: str, duration_sec: float, limit_sec: float) -> str:
    # 長度無條件進位到顯示精度（1 小時以上到分、以下到秒），
    # 才不會出現「長度 4 小時，上限 4 小時」這種看不出超過的寫法
    shown = math.ceil(duration_sec / 60) * 60 if duration_sec >= 3600 else math.ceil(duration_sec)
    return (
        f"{title_line('⚠️', '音檔太長', name)}\n"
        f"長度 {format_duration_zh(shown)}，上限 {format_duration_zh(limit_sec)}。\n"
        "💡 請切成較短的檔案分次上傳，或在主機上用 CLI 處理。"
    )


def too_large(size_mb: float, limit_mb: int, hint: str) -> str:
    return (
        f"{title_line('⚠️', '檔案太大')}（約 {size_mb:.0f} MB）\n"
        f"超過目前 {limit_mb} MB 的下載上限。\n💡 {hint}"
    )


UNSUPPORTED_FILE = f"{title_line('⚠️', '不支援這種檔案')}\n請傳音訊檔：m4a、mp3、ogg、flac、wav、opus、aac"
UNKNOWN_FILE_TYPE = f"{title_line('⚠️', '認不出檔案類型')}\n請上傳音訊檔案。"
# 也用在 callback 彈窗（不解析 HTML），所以不能有標籤
UNAUTHORIZED = "🚫 你沒有使用這個 Bot 的權限。"
NOT_READY = "⏳ 系統還在啟動，請稍後再試。"


def caption(name: str) -> str:
    """逐字稿檔案的說明。"""
    return f"📄 逐字稿：{escape(name)}"


# --- 進度清單 ---

_STEP_UPLOAD = "上傳"
_STEP_GPU = "啟動 GPU"
_STEP_CONVERT = "轉檔"
_STEP_VOCAL = "人聲分離"
_STEP_ASR = "語音辨識"
_ALL_STEPS = (_STEP_UPLOAD, _STEP_GPU, _STEP_CONVERT, _STEP_VOCAL, _STEP_ASR)
_ASR_PART = re.compile(r"^語音辨識 第 (\d+)／(\d+) 段$")


def progress_plan(enable_vocal_separation: bool) -> list[str]:
    """遠端引擎會走過的步驟；人聲分離關閉時不列。"""
    plan = [_STEP_UPLOAD, _STEP_GPU, _STEP_CONVERT]
    if enable_vocal_separation:
        plan.append(_STEP_VOCAL)
    return plan + [_STEP_ASR]


def _parse_stage(text: str):
    """Stage text -> (step, detail, (k, n)); (None, None, None) if unknown."""
    if text.startswith("上傳中（") and text.endswith("）"):
        return _STEP_UPLOAD, text[len("上傳中（"):-1], None
    if text == "等待 GPU 啟動":
        return _STEP_GPU, None, None
    if text in (_STEP_CONVERT, _STEP_VOCAL, _STEP_ASR):
        return text, None, None
    match = _ASR_PART.match(text)
    if match:
        return _STEP_ASR, None, (int(match[1]), int(match[2]))
    return None, None, None


def _progress_bar(k: int, n: int) -> str:
    cells = min(n, 10)
    filled = (k - 1) * cells // n
    return "▰" * filled + "▱" * (cells - filled)


def _progress_state(events):
    """
    Sort the events into each step's first time, end time and detail, the k／n of
    語音辨識, the current step and the last unknown stage.

    events are (stage text, seconds) or (stage text, seconds, run), run naming the
    container run that reported it (None for the client's own stages). An event
    from another run than the last one means the container restarted the job:
    轉檔 and 人聲分離 then take only the new run's times and the k／n is cleared,
    while upload and GPU start keep theirs.
    """
    starts, ends, details = {}, {}, {}
    part = None
    current = None
    unknown = None
    last_run = None
    for text, at, *tagged in events:
        run = tagged[0] if tagged else None
        if run is not None:
            if last_run is not None and run != last_run:
                for rerun_step in (_STEP_CONVERT, _STEP_VOCAL):
                    starts.pop(rerun_step, None)
                    ends.pop(rerun_step, None)
                part = None
                current = None  # the old run's step must not take an end from this one
            last_run = run
        step, detail, k_n = _parse_stage(text)
        if step is None:
            unknown = text
            continue
        unknown = None
        if current is not None and step != current:
            ends.setdefault(current, at)
            # 換步驟就清掉段數：容器崩潰重跑時，新一輪的語音辨識不沿用上一輪的 k／n
            part = None
        starts.setdefault(step, at)
        if detail is not None:
            details[step] = detail
        if step == _STEP_ASR:
            # 不帶段數的「語音辨識」也覆寫：重跑時輪詢可能漏掉前兩步，直接看到新一輪的開頭
            part = k_n
        current = step
    return starts, ends, details, part, current, unknown


def progress_step_label(events) -> str | None:
    """
    The current step for the /status step line (語音辨識 with its k／n, 上傳 with
    the same size text as the list); None before any step.
    """
    _, _, details, part, current, _ = _progress_state(events)
    if current == _STEP_ASR and part is not None:
        return f"{_STEP_ASR} {part[0]}／{part[1]}"
    if current == _STEP_UPLOAD:
        return f"{_STEP_UPLOAD} {details[_STEP_UPLOAD]}"
    return current


def render_progress(name: str, plan: list[str], events, duration_sec: float | None) -> str:
    """
    遠端引擎的轉錄中訊息：步驟清單（✅ 完成、⏳ 目前、▫️ 尚未開始）。

    events are (stage text, monotonic seconds), optionally with a run (see
    _progress_state). Steps before the current one count as done, without a time if
    they were never received; a step's time is the next different step's time minus
    its own first time.
    """
    starts, ends, details, part, current, unknown = _progress_state(events)
    # 實際收到的步驟一定顯示（例如設定說不做人聲分離、遠端卻回報了），照固定順序插入
    plan = [step for step in _ALL_STEPS if step in plan or step in starts]
    current_idx = plan.index(current) if current in plan else -1
    lines = [title_line("🎙️", "轉錄中", name)]
    if duration_sec is not None:
        lines.append(f"🎧 音檔長度：{format_duration_zh(duration_sec)}")
    lines.append("")
    for idx, step in enumerate(plan):
        label = f"{step} {escape(details[step])}" if step in details else step
        if idx < current_idx:
            if step in starts and step in ends:
                label += f"　{format_step_time(ends[step] - starts[step])}"
            lines.append(f"✅ {label}")
        elif idx == current_idx:
            if step == _STEP_ASR and part is not None:
                label += f"　{_progress_bar(*part)} {part[0]}／{part[1]}"
            lines.append(f"⏳ {label}")
        else:
            lines.append(f"▫️ {label}")
    if unknown is not None:
        lines.append(f"⏳ {escape(unknown)}")
    return "\n".join(lines)


# --- 完成摘要 ---


def render_summary(
    name: str,
    duration_sec: float | None,
    elapsed_sec: float | None,
    char_count: int,
    speaker_count: int,
    language: str,
    engine: str,
    queue_sec: float | None = None,
) -> str:
    """
    完成訊息；缺的明細整列省略。

    處理時間從輪到這一件開始算，倍速 = 音檔長度 ÷ 處理時間（兩者缺一就不寫）；
    之前的接收與排隊另列一行，滿 10 秒才寫——混在一起的話，排隊越久倍速越難看。
    """
    lines = [title_line("✅", "轉錄完成", name), ""]
    if duration_sec is not None:
        lines.append(f"🎧 音檔長度：{format_duration_zh(duration_sec)}")
    if elapsed_sec is not None:
        line = f"⏱️ 處理時間：{format_duration_zh(elapsed_sec)}"
        # 先四捨五入到一位小數再決定寫法（9.96 → 10 倍速）；不到 0.1 倍不寫
        speed = round(duration_sec / elapsed_sec, 1) if duration_sec and elapsed_sec > 0 else 0
        if speed >= 10:
            line += f"（{round(speed)} 倍速）"
        elif speed >= 0.1:
            line += f"（{speed:.1f} 倍速）"
        lines.append(line)
    if queue_sec is not None and queue_sec >= 10:
        lines.append(f"⏳ 排隊：{format_duration_zh(queue_sec)}")
    lines.append(f"📝 字數：{char_count:,} 字")
    if speaker_count:
        lines.append(f"👥 語者：{speaker_count} 位")
    if language:
        lines.append(f"🌐 語言：{escape(language)}")
    if engine:
        lines.append(f"🤖 模型：{escape(engine)}")
    return "\n".join(lines)


# --- /start、/help、指令選單 ---

START_TEXT = (
    "👋 <b>嗨，我是語音轉文字機器人</b>\n\n"
    "傳語音訊息或音檔給我，我會把逐字稿整理成 .txt 傳回來。\n\n"
    "✨ <b>我會幫你</b>\n"
    "• 標註每一段的時間\n"
    "• 分出不同的說話者\n"
    "• 輸出繁體中文\n\n"
    "📋 <b>指令</b>\n"
    "/status　目前狀態\n"
    "/stop　停止轉錄\n"
    "/help　使用說明"
)

HELP_TEXT = (
    "📖 <b>使用說明</b>\n\n"
    "<b>怎麼傳</b>\n"
    "1️⃣ 按住 🎤 錄音，放開就送出\n"
    "2️⃣ 或用 📎 上傳音檔（m4a、mp3、wav、ogg、flac、opus…）\n"
    "3️⃣ 等處理完成，我會傳回逐字稿 .txt\n\n"
    "<b>指令</b>\n"
    "/status　目前檔案、排隊件數與 GPU 狀態\n"
    "/stop　選擇要停止的檔案；/stop all 全部停止\n\n"
    "💡 逐字稿會附上音檔長度、處理時間與語言。"
)

BOT_COMMANDS = [
    ("start", "開始使用"),
    ("help", "使用說明"),
    ("status", "目前狀態與 GPU"),
    ("stop", "停止轉錄"),
]

# --- /status ---


def status_state(name: str | None, active: bool = False, step: str | None = None) -> str:
    """
    The state line: transcribing, preparing (queued) or idle.

    Transcribing always adds the step line below it, 準備中 until the first stage
    arrives.
    """
    if name is None:
        return "🟢 閒置中"
    if not active:
        return f"🟡 準備中：{escape(name)}"
    return f"🔴 轉錄中：{escape(name)}\n⏳ 步驟：{step or '準備中'}"


def render_status(engine: str, state: str, waiting: int | None, gpu_text: str) -> str:
    """
    /status: model and job in one group, the GPU block in another; no queue line when
    waiting is None (no job).

    gpu_text is the GPU container's block, with its RAM line when there is one.
    """
    lines = [title_line("📊", "目前狀態"), "", f"🤖 模型：{engine}", state]
    if waiting is not None:
        lines.append(f"📚 排隊：{waiting} 件" if waiting else "📚 排隊：沒有其他檔案")
    lines += ["", gpu_text]
    return "\n".join(lines)


# --- /stop ---

STOP_MENU = title_line("⏹️", "要停止哪一個？")
STOP_ALL_BUTTON = "⏹ 全部停止"
_STOP_LATER = "轉錄中的檔案會在目前這一段結束後停止。"
NOTHING_TO_STOP = "ℹ️ 目前沒有在處理的檔案。"
STOP_MENU_EXPIRED = "ℹ️ 這個選單已過期，請重新輸入 /stop。"
STOP_MENU_ALL_DONE = "ℹ️ 這個選單上的檔案都已經完成或取消。"
STOP_ENTRY_GONE = "ℹ️ 這個檔案已經完成或不在佇列中。"


def stop_button(name: str, active: bool) -> str:
    """按鈕文字不解析 HTML，檔名照原樣。"""
    return f"⏹ {name}（{'轉錄中' if active else '排隊中'}）"


def stop_sent(name: str, active: bool) -> str:
    line = f"⏹️ 已送出停止：{escape(name)}"
    return f"{line}\n{_STOP_LATER}" if active else line


def stop_sent_all(count: int) -> str:
    return f"⏹️ 已送出停止：全部 {count} 件\n{_STOP_LATER}"
