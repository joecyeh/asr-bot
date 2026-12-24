"""
Text the bot sends to Telegram users (pure functions, no Telegram API calls).

Messages are sent as HTML (create_bot sets Defaults(parse_mode=HTML)): titles use <b>,
all dynamic content (file names, user input, GPU model…) goes through html.escape, and
static text has no < > &. Layout: the first line is "<b>title</b>" with the file name
after a full-width space, then a blank line and "label：value" details; a tip goes on
the last line. Icons mark only results and warnings, at the start of the line: ✅ on
the completion title, ❌ on the failure titles, ⚠️ on the warning titles and on the
damage notice that ends a completion message.
"""

import math
import re
from html import escape

from .transcriber import format_gap


def format_duration_zh(seconds: float) -> str:
    """59 秒／1 分 1 秒／1 小時 9 分: for the audio length and the processing time."""
    total = int(seconds)
    if total < 60:
        return f"{total} 秒"
    if total < 3600:
        minutes, secs = divmod(total, 60)
        return f"{minutes} 分 {secs} 秒" if secs else f"{minutes} 分"
    hours, minutes = total // 3600, total % 3600 // 60
    return f"{hours} 小時 {minutes} 分" if minutes else f"{hours} 小時"


def format_step_time(seconds: float) -> str:
    """Time of one step in the progress list, m:ss."""
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}:{secs:02d}"


def title_line(title: str, name: str | None = None, icon: str | None = None) -> str:
    """First line: bold title, after the icon if any, then the file name after a full-width space when there is one."""
    line = f"{icon} <b>{title}</b>" if icon else f"<b>{title}</b>"
    return f"{line}　{escape(name)}" if name else line


# --- Receiving, queueing and endings ---


def receiving(name: str) -> str:
    return f"{title_line('接收中', name)}\n正在下載並檢查檔案…"


def queued(name: str, ahead: int) -> str:
    return f"{title_line('排隊中', name)}\n前面還有 {ahead} 件，輪到時會自動開始。"


def cancelled(name: str) -> str:
    return title_line("已取消", name)


def no_speech(name: str) -> str:
    return f"{title_line('沒有偵測到語音', name)}\n請確認錄音裡有人聲，或靠近麥克風再錄一次。"


def failed(name: str) -> str:
    return (
        f"{title_line('轉錄失敗', name, '❌')}\n處理時發生錯誤，請稍後再傳一次。\n"
        "一直失敗的話，請確認檔案能正常播放。"
    )


def damaged_audio(name: str) -> str:
    """The audio could not be read, or was partly damaged and gave no text: nothing was transcribed."""
    return (
        f"{title_line('音檔有損壞', name, '❌')}\n"
        "為了避免逐字稿缺漏，這個檔案沒有轉錄。請換一個完整的檔案再傳。"
    )


def too_long(name: str, duration_sec: float, limit_sec: float) -> str:
    # Round the length up to the shown precision (minutes from 1 hour up, seconds
    # below), so it never reads like "長度 4 小時，上限 4 小時" with no visible excess
    shown = math.ceil(duration_sec / 60) * 60 if duration_sec >= 3600 else math.ceil(duration_sec)
    return (
        f"{title_line('音檔太長', name, '⚠️')}\n"
        f"長度 {format_duration_zh(shown)}，上限 {format_duration_zh(limit_sec)}。\n"
        "請切成較短的檔案分次上傳，或在主機上用 CLI 處理。"
    )


def no_audio_track(name: str) -> str:
    return f"{title_line('影片沒有可用的音軌', name, '⚠️')}\n找不到能處理的聲音，請確認影片有錄到聲音。"


def too_large(size_mb: float, limit_mb: int, hint: str) -> str:
    return (
        f"{title_line('檔案太大', icon='⚠️')}（約 {size_mb:.0f} MB）\n"
        f"超過目前 {limit_mb} MB 的下載上限。\n{hint}"
    )


UNSUPPORTED_FILE = (
    f"{title_line('不支援這種檔案', icon='⚠️')}\n"
    "請傳音檔（m4a、mp3、ogg、flac、wav、opus、aac）或影片（mov、mp4、m4v、mkv、webm…）"
)
UNKNOWN_FILE_TYPE = f"{title_line('認不出檔案類型', icon='⚠️')}\n請上傳音檔或影片。"
# Also used in callback pop-ups (no HTML parsing), so no tags
UNAUTHORIZED = {
    "zh": "你沒有使用這個 Bot 的權限。",
    "en": "You do not have permission to use this bot.",
}
NOT_READY = "系統還在啟動，請稍後再試。"


def caption(name: str) -> str:
    """Caption of the transcript file."""
    return f"逐字稿：{escape(name)}"


# --- Progress list ---

_STEP_UPLOAD = "上傳"
_STEP_GPU = "啟動 GPU"
_STEP_CONVERT = "轉檔"
_STEP_VOCAL = "人聲分離"
_STEP_ASR = "語音辨識"
_ALL_STEPS = (_STEP_UPLOAD, _STEP_GPU, _STEP_CONVERT, _STEP_VOCAL, _STEP_ASR)
_ASR_PART = re.compile(r"^語音辨識 第 (\d+)／(\d+) 段$")


def progress_plan(enable_vocal_separation: bool, engine: str = "modal") -> list[str]:
    """
    Steps the engine goes through; 人聲分離 is left out when vocal separation is off.

    The local engine has no upload and no GPU start; listed, they would be drawn as done.
    """
    plan = [_STEP_CONVERT] if engine == "local" else [_STEP_UPLOAD, _STEP_GPU, _STEP_CONVERT]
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
            # A new step clears the part count: when the container crashes and reruns,
            # the new run's 語音辨識 does not keep the old run's k／n
            part = None
        starts.setdefault(step, at)
        if detail is not None:
            details[step] = detail
        if step == _STEP_ASR:
            # 語音辨識 without a part count overwrites it too: on a rerun the polling may
            # miss the two steps before it and see the new run's start directly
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
    The remote engine's in-progress message: a list of steps (✓ done, → current,
    · not started).

    events are (stage text, monotonic seconds), optionally with a run (see
    _progress_state). Steps before the current one count as done, without a time if
    they were never received; a step's time is the next different step's time minus
    its own first time.
    """
    starts, ends, details, part, current, unknown = _progress_state(events)
    # A step actually received is always shown (e.g. the settings say no vocal
    # separation but the remote reported it), inserted in the fixed order
    plan = [step for step in _ALL_STEPS if step in plan or step in starts]
    current_idx = plan.index(current) if current in plan else -1
    lines = [title_line("轉錄中", name)]
    if duration_sec is not None:
        lines.append(f"音檔長度：{format_duration_zh(duration_sec)}")
    lines.append("")
    for idx, step in enumerate(plan):
        label = f"{step} {escape(details[step])}" if step in details else step
        if idx < current_idx:
            if step in starts and step in ends:
                label += f"　{format_step_time(ends[step] - starts[step])}"
            lines.append(f"✓ {label}")
        elif idx == current_idx:
            if step == _STEP_ASR and part is not None:
                label += f"　{_progress_bar(*part)} {part[0]}／{part[1]}"
            lines.append(f"→ {label}")
        else:
            lines.append(f"· {label}")
    if unknown is not None:
        lines.append(f"→ {escape(unknown)}")
    return "\n".join(lines)


# --- Completion summary ---


def render_summary(
    name: str,
    duration_sec: float | None,
    elapsed_sec: float | None,
    char_count: int,
    speaker_count: int,
    language: str,
    engine: str,
    queue_sec: float | None = None,
    audio_damaged: bool | list = False,
) -> str:
    """
    The completion message; a missing detail leaves out its whole line.

    Processing time starts when this file takes the slot; the wait before that is
    listed on its own line, and only from 10 seconds up.

    audio_damaged (True, or the unreadable spans as (start, end) seconds) adds a notice
    as the last line, after a blank line so it does not read as one more detail.
    """
    lines = [title_line("轉錄完成", name, "✅"), ""]
    if duration_sec is not None:
        lines.append(f"音檔長度：{format_duration_zh(duration_sec)}")
    if elapsed_sec is not None:
        lines.append(f"處理時間：{format_duration_zh(elapsed_sec)}")
    if queue_sec is not None and queue_sec >= 10:
        lines.append(f"排隊：{format_duration_zh(queue_sec)}")
    lines.append(f"字數：{char_count:,} 字")
    if speaker_count:
        lines.append(f"語者：{speaker_count} 位")
    if language:
        lines.append(f"語言：{escape(language)}")
    if engine:
        lines.append(f"模型：{escape(engine)}")
    if audio_damaged:
        lines += ["", _damage_notice(audio_damaged)]
    return "\n".join(lines)


def _damage_notice(audio_damaged: bool | list) -> str:
    """The summary's last line for damaged audio: the first three spans when they are known."""
    if audio_damaged is True:
        return "⚠️ 這個音檔可能有損壞，逐字稿可能缺一段。"
    count = len(audio_damaged)
    spans = "、".join("{}～{}".format(*format_gap(gap)) for gap in audio_damaged[:3])
    more = f" 等 {count} 處" if count > 3 else " "
    return f"⚠️ 這個音檔有損壞，{spans}{more}的聲音讀不到，逐字稿可能缺這{'一段' if count == 1 else '幾段'}。"


# --- /start, /help, command menu ---

START_TEXT = (
    "<b>嗨，我是語音轉文字機器人</b>\n\n"
    "傳語音訊息、音檔或影片給我，我會把逐字稿整理成 .txt 傳回來。\n\n"
    "<b>我會幫你</b>\n"
    "• 標註每一段的時間\n"
    "• 分出不同的說話者\n"
    "• 輸出繁體中文\n\n"
    "<b>指令</b>\n"
    "/status　目前狀態\n"
    "/stop　停止轉錄\n"
    "/help　使用說明"
)

HELP_TEXT = {
    "zh": (
        "<b>使用說明</b>\n\n"
        "<b>怎麼傳</b>\n"
        "1. 按住麥克風錄音，放開就送出\n"
        "2. 或用迴紋針上傳音檔或影片（m4a、mp3、wav、ogg、mov、mp4…）\n"
        "3. 等處理完成，我會傳回逐字稿 .txt\n\n"
        "<b>指令</b>\n"
        "/status　目前檔案、排隊件數與 GPU 狀態\n"
        "/stop　選擇要停止的檔案；/stop all 全部停止\n\n"
        "逐字稿會附上音檔長度、處理時間與語言。"
    ),
    "en": (
        "<b>How to use</b>\n\n"
        "<b>Sending a recording</b>\n"
        "• Hold the microphone button to record, then release to send\n"
        "• Or tap the paperclip to upload an audio file or a video (m4a, mp3, wav, ogg, mov, mp4…)\n\n"
        "When it is done, I will send back the transcript as a .txt file.\n\n"
        "<b>Commands</b>\n"
        "/status\n"
        "Current file, queue and GPU status\n\n"
        "/stop\n"
        "Choose a file to stop\n"
        "Type /stop all to stop everything\n\n"
        "/language\n"
        "Switch between Traditional Chinese and English"
    ),
}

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
        return "閒置中"
    if not active:
        return f"準備中：{escape(name)}"
    return f"轉錄中：{escape(name)}\n步驟：{step or '準備中'}"


def render_status(engine: str, state: str, waiting: int | None, gpu_text: str) -> str:
    """
    /status: the title, model and job, and the GPU block; no queue line when waiting
    is None (no job).

    gpu_text is the block of the computer that transcribes (the GPU container, or this
    machine with the local engine), with its RAM line when there is one. Blank
    lines set the parts apart only when that block has several lines; around a single
    line they just leave gaps.
    """
    job = [f"模型：{engine}", state]
    if waiting is not None:
        job.append(f"排隊：{waiting} 件" if waiting else "排隊：沒有其他檔案")
    separator = "\n\n" if "\n" in gpu_text else "\n"
    return separator.join([title_line("目前狀態"), "\n".join(job), gpu_text])


# --- /stop ---

STOP_MENU = title_line("要停止哪一個？")
STOP_ALL_BUTTON = "全部停止"
_STOP_LATER = "轉錄中的檔案會在幾秒內停止。"
NOTHING_TO_STOP = "目前沒有在處理的檔案。"
STOP_MENU_EXPIRED = "這個選單已過期，請重新輸入 /stop。"
STOP_MENU_ALL_DONE = "這個選單上的檔案都已經完成或取消。"
STOP_ENTRY_GONE = "這個檔案已經完成或不在佇列中。"


def stop_button(name: str, active: bool) -> str:
    """Button text is not parsed as HTML, so the file name goes in as is."""
    return f"{name}（{'轉錄中' if active else '排隊中'}）"


def stop_sent(name: str, active: bool) -> str:
    line = f"已送出停止：{escape(name)}"
    return f"{line}\n{_STOP_LATER}" if active else line


def stop_sent_all(count: int) -> str:
    return f"已送出停止：全部 {count} 件\n{_STOP_LATER}"


# --- /language ---

# One bilingual menu: whoever opens it may be stuck in a language they cannot read
LANGUAGE_MENU = title_line("語言 / Language")
LANGUAGE_BUTTONS = [("繁體中文", "zh"), ("English", "en")]
# Shown in the language just chosen
LANGUAGE_SET = {
    "zh": "介面語言已改為繁體中文。\n已經送出的檔案會沿用原本的語言。",
    "en": "Interface language set to English.\nFiles you have already sent keep their earlier language.",
}
LANGUAGE_NOT_SAVED = {
    "zh": f"{title_line('語言設定沒有儲存', icon='⚠️')}\n請稍後再試一次。",
    "en": f"{title_line('Language setting was not saved', icon='⚠️')}\nPlease try again later.",
}
