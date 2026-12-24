"""
Text the bot sends to Telegram users (pure functions, no Telegram API calls).

Messages are sent as HTML (create_bot sets Defaults(parse_mode=HTML)): titles use <b>,
all dynamic content (file names, user input, GPU model…) goes through html.escape, and
static text has no < > &. Layout: the first line is "<b>title</b>" with the file name
after a full-width space, then a blank line and "label：value" details; a tip goes on
the last line. Icons mark only results and warnings, at the start of the line: ✅ on
the completion title, ❌ on the failure titles, ⚠️ on the warning titles and on the
damage notice that ends a completion message.

Every text comes in Traditional Chinese ("zh") and English ("en"), side by side: a
function takes lang ("zh" when left out) and a fixed text is a dict keyed by language.
The layout code is one and the same for both. English keeps the full-width space after
a title and after a step name, and writes details as "Label: value" with half-width
punctuation and k/n. The steps go by their Chinese names in here, which is what the
pipeline reports, and only their shown names are English.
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


def format_duration_en(seconds: float) -> str:
    """59 sec / 1 min 1 sec / 1 hr 9 min: the English of format_duration_zh."""
    total = int(seconds)
    if total < 60:
        return f"{total} sec"
    if total < 3600:
        minutes, secs = divmod(total, 60)
        return f"{minutes} min {secs} sec" if secs else f"{minutes} min"
    hours, minutes = total // 3600, total % 3600 // 60
    return f"{hours} hr {minutes} min" if minutes else f"{hours} hr"


def format_step_time(seconds: float) -> str:
    """Time of one step in the progress list, m:ss."""
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}:{secs:02d}"


def title_line(title: str, name: str | None = None, icon: str | None = None) -> str:
    """First line: bold title, after the icon if any, then the file name after a full-width space when there is one."""
    line = f"{icon} <b>{title}</b>" if icon else f"<b>{title}</b>"
    return f"{line}　{escape(name)}" if name else line


# --- Receiving, queueing and endings ---


def receiving(name: str, lang: str = "zh") -> str:
    if lang == "en":
        return f"{title_line('Receiving', name)}\nDownloading and checking the file…"
    return f"{title_line('接收中', name)}\n正在下載並檢查檔案…"


def queued(name: str, ahead: int, lang: str = "zh") -> str:
    if lang == "en":
        files = "1 file" if ahead == 1 else f"{ahead} files"
        return (
            f"{title_line('Queued', name)}\n"
            f"{files} ahead. This one starts automatically when its turn comes."
        )
    return f"{title_line('排隊中', name)}\n前面還有 {ahead} 件，輪到時會自動開始。"


def cancelled(name: str, lang: str = "zh") -> str:
    return title_line("Cancelled" if lang == "en" else "已取消", name)


def no_speech(name: str, lang: str = "zh") -> str:
    if lang == "en":
        return (
            f"{title_line('No speech detected', name)}\n"
            "Check that the recording has someone speaking, or record again closer to the microphone."
        )
    return f"{title_line('沒有偵測到語音', name)}\n請確認錄音裡有人聲，或靠近麥克風再錄一次。"


def failed(name: str, lang: str = "zh") -> str:
    if lang == "en":
        return (
            f"{title_line('Transcription failed', name, '❌')}\n"
            "Something went wrong while processing the file. Please send it again later.\n"
            "If it keeps failing, check that the file plays normally."
        )
    return (
        f"{title_line('轉錄失敗', name, '❌')}\n處理時發生錯誤，請稍後再傳一次。\n"
        "一直失敗的話，請確認檔案能正常播放。"
    )


def damaged_audio(name: str, lang: str = "zh") -> str:
    """The audio could not be read, or was partly damaged and gave no text: nothing was transcribed."""
    if lang == "en":
        return (
            f"{title_line('Damaged audio file', name, '❌')}\n"
            "To avoid a transcript with missing parts, this file was not transcribed. "
            "Please send a complete copy."
        )
    return (
        f"{title_line('音檔有損壞', name, '❌')}\n"
        "為了避免逐字稿缺漏，這個檔案沒有轉錄。請換一個完整的檔案再傳。"
    )


def too_long(name: str, duration_sec: float, limit_sec: float, lang: str = "zh") -> str:
    # Round the length up to the shown precision (minutes from 1 hour up, seconds
    # below), so it never reads like "長度 4 小時，上限 4 小時" with no visible excess
    shown = math.ceil(duration_sec / 60) * 60 if duration_sec >= 3600 else math.ceil(duration_sec)
    if lang == "en":
        return (
            f"{title_line('Audio too long', name, '⚠️')}\n"
            f"Length {format_duration_en(shown)}, limit {format_duration_en(limit_sec)}.\n"
            "Split it into shorter files and send them one at a time, "
            "or process it on the host with the CLI."
        )
    return (
        f"{title_line('音檔太長', name, '⚠️')}\n"
        f"長度 {format_duration_zh(shown)}，上限 {format_duration_zh(limit_sec)}。\n"
        "請切成較短的檔案分次上傳，或在主機上用 CLI 處理。"
    )


def no_audio_track(name: str, lang: str = "zh") -> str:
    if lang == "en":
        return (
            f"{title_line('No usable audio track in the video', name, '⚠️')}\n"
            "No sound that can be processed was found. Check that the video was recorded with sound."
        )
    return f"{title_line('影片沒有可用的音軌', name, '⚠️')}\n找不到能處理的聲音，請確認影片有錄到聲音。"


def too_large(size_mb: float, limit_mb: int, hint: str, lang: str = "zh") -> str:
    """hint is one of the two TOO_LARGE_…_HINT texts, in the same language."""
    if lang == "en":
        return (
            f"{title_line('File too large', icon='⚠️')} (about {size_mb:.0f} MB)\n"
            f"It is over the current download limit of {limit_mb} MB.\n{hint}"
        )
    return (
        f"{title_line('檔案太大', icon='⚠️')}（約 {size_mb:.0f} MB）\n"
        f"超過目前 {limit_mb} MB 的下載上限。\n{hint}"
    )


# The official Bot API's 20 MB download limit: there are ways around it
TOO_LARGE_OFFICIAL_HINT = {
    "zh": (
        "以較低位元率壓縮後再傳（例如 32-64kbps 的 opus/m4a，"
        "1 小時錄音約 15-28MB），改用 CLI 模式直接處理原始檔，"
        "或自架 Bot API server 解除限制（見 docker-compose.yml）。"
    ),
    "en": (
        "Compress it at a lower bitrate and send it again (for example opus or m4a at 32-64 kbps; "
        "a 1-hour recording is about 15-28 MB), process the original file in CLI mode, "
        "or self-host a Bot API server to lift the limit (see docker-compose.yml)."
    ),
}
# The cap this project sets on a self-hosted Bot API server
TOO_LARGE_SELF_HOSTED_HINT = {
    "zh": "請改用 CLI 模式處理此檔案。",
    "en": "Please process this file in CLI mode instead.",
}

UNSUPPORTED_FILE = {
    "zh": (
        f"{title_line('不支援這種檔案', icon='⚠️')}\n"
        "請傳音檔（m4a、mp3、ogg、flac、wav、opus、aac）或影片（mov、mp4、m4v、mkv、webm…）"
    ),
    "en": (
        f"{title_line('Unsupported file type', icon='⚠️')}\n"
        "Send an audio file (m4a, mp3, ogg, flac, wav, opus, aac) or a video (mov, mp4, m4v, mkv, webm…)."
    ),
}
UNKNOWN_FILE_TYPE = {
    "zh": f"{title_line('認不出檔案類型', icon='⚠️')}\n請上傳音檔或影片。",
    "en": f"{title_line('Unknown file type', icon='⚠️')}\nPlease upload an audio file or a video.",
}
# Also used in callback pop-ups (no HTML parsing), so no tags
UNAUTHORIZED = {
    "zh": "你沒有使用這個 Bot 的權限。",
    "en": "You do not have permission to use this bot.",
}
NOT_READY = {
    "zh": "系統還在啟動，請稍後再試。",
    "en": "The bot is still starting up. Please try again in a moment.",
}


def caption(name: str, lang: str = "zh") -> str:
    """Caption of the transcript file."""
    return f"Transcript: {escape(name)}" if lang == "en" else f"逐字稿：{escape(name)}"


def transcript_file_name(stem: str, lang: str = "zh") -> str:
    """Name of the transcript file; stem is the uploaded file's name without its extension."""
    return f"{stem}_transcript.txt" if lang == "en" else f"{stem}_逐字稿.txt"


# In an English job's transcript this replaces the pipeline's marker of a damaged span
# (transcriber.DAMAGE_MARK), giving "[00:31 - 00:37] (this part of the audio is damaged…)"
DAMAGE_MARK_EN = " (this part of the audio is damaged and could not be transcribed)"


# --- Progress list ---

_STEP_UPLOAD = "上傳"
_STEP_GPU = "啟動 GPU"
_STEP_CONVERT = "轉檔"
_STEP_VOCAL = "人聲分離"
_STEP_ASR = "語音辨識"
_ALL_STEPS = (_STEP_UPLOAD, _STEP_GPU, _STEP_CONVERT, _STEP_VOCAL, _STEP_ASR)
# The Chinese names above are what the pipeline and the GPU container report, and they
# identify the steps everywhere in here; English is only what gets shown
_STEP_EN = {
    _STEP_UPLOAD: "Upload",
    _STEP_GPU: "GPU startup",
    _STEP_CONVERT: "Conversion",
    _STEP_VOCAL: "Vocal separation",
    _STEP_ASR: "Speech recognition",
}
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


def _step_name(step: str, lang: str) -> str:
    return _STEP_EN[step] if lang == "en" else step


def progress_step_label(events, lang: str = "zh") -> str | None:
    """
    The current step for the /status step line (語音辨識 with its k／n, 上傳 with
    the same size text as the list); None before any step.
    """
    _, _, details, part, current, _ = _progress_state(events)
    if current is None:
        return None
    label = _step_name(current, lang)
    if current == _STEP_ASR and part is not None:
        return f"{label} {part[0]}{'/' if lang == 'en' else '／'}{part[1]}"
    if current == _STEP_UPLOAD:
        return f"{label} {details[_STEP_UPLOAD]}"
    return label


def render_progress(
    name: str, plan: list[str], events, duration_sec: float | None, lang: str = "zh"
) -> str:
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
    if lang == "en":
        lines = [title_line("Transcribing", name)]
        if duration_sec is not None:
            lines.append(f"Audio length: {format_duration_en(duration_sec)}")
    else:
        lines = [title_line("轉錄中", name)]
        if duration_sec is not None:
            lines.append(f"音檔長度：{format_duration_zh(duration_sec)}")
    lines.append("")
    for idx, step in enumerate(plan):
        label = _step_name(step, lang)
        if step in details:
            label += f" {escape(details[step])}"
        if idx < current_idx:
            if step in starts and step in ends:
                label += f"　{format_step_time(ends[step] - starts[step])}"
            lines.append(f"✓ {label}")
        elif idx == current_idx:
            if step == _STEP_ASR and part is not None:
                label += f"　{_progress_bar(*part)} {part[0]}{'/' if lang == 'en' else '／'}{part[1]}"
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
    engine: str,
    queue_sec: float | None = None,
    audio_damaged: bool | list = False,
    lang: str = "zh",
) -> str:
    """
    The completion message; a missing detail leaves out its whole line.

    Processing time starts when this file takes the slot; the wait before that is
    listed on its own line, and only from 10 seconds up.

    audio_damaged (True, or the unreadable spans as (start, end) seconds) adds a notice
    as the last line, after a blank line so it does not read as one more detail.
    """
    en = lang == "en"
    duration = format_duration_en if en else format_duration_zh
    lines = [title_line("Transcription complete" if en else "轉錄完成", name, "✅"), ""]
    if duration_sec is not None:
        lines.append(f"{'Audio length: ' if en else '音檔長度：'}{duration(duration_sec)}")
    if elapsed_sec is not None:
        lines.append(f"{'Processing time: ' if en else '處理時間：'}{duration(elapsed_sec)}")
    if queue_sec is not None and queue_sec >= 10:
        lines.append(f"{'Queue wait: ' if en else '排隊：'}{duration(queue_sec)}")
    lines.append(f"Characters: {char_count:,}" if en else f"字數：{char_count:,} 字")
    if speaker_count:
        lines.append(f"Speakers: {speaker_count}" if en else f"語者：{speaker_count} 位")
    if engine:
        lines.append(f"{'Model: ' if en else '模型：'}{escape(engine)}")
    if audio_damaged:
        lines += ["", _damage_notice(audio_damaged, lang)]
    return "\n".join(lines)


def _damage_notice(audio_damaged: bool | list, lang: str) -> str:
    """The summary's last line for damaged audio: the first three spans when they are known."""
    if lang == "en":
        if audio_damaged is True:
            return "⚠️ This audio file may be damaged, so the transcript may be missing a part."
        count = len(audio_damaged)
        spans = ", ".join("{}-{}".format(*format_gap(gap)) for gap in audio_damaged[:3])
        more = f" and elsewhere ({count} places in all)" if count > 3 else ""
        return (
            f"⚠️ This audio file is damaged. The audio at {spans}{more} could not be read, "
            f"so the transcript may be missing {'that part' if count == 1 else 'those parts'}."
        )
    if audio_damaged is True:
        return "⚠️ 這個音檔可能有損壞，逐字稿可能缺一段。"
    count = len(audio_damaged)
    spans = "、".join("{}～{}".format(*format_gap(gap)) for gap in audio_damaged[:3])
    more = f" 等 {count} 處" if count > 3 else " "
    return f"⚠️ 這個音檔有損壞，{spans}{more}的聲音讀不到，逐字稿可能缺這{'一段' if count == 1 else '幾段'}。"


# --- /start, /help, command menu ---

START_TEXT = {
    "zh": (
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
    ),
    "en": (
        "<b>Hi, I turn speech into text</b>\n\n"
        "Send me a voice message, an audio file or a video, "
        "and I will send back the transcript as a .txt file.\n\n"
        "<b>What you get</b>\n"
        "• Timestamps for every segment\n"
        "• Each speaker labelled\n\n"
        "<b>Commands</b>\n"
        "/status　Current status\n"
        "/stop　Stop a transcription\n"
        "/help　How to use\n"
        "/language　語言 / Language"
    ),
}

HELP_TEXT = {
    "zh": (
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

# The two command menus: the same commands in the same order. /language reads the same
# in both, so it can be found whichever menu Telegram shows
BOT_COMMANDS = {
    "zh": [
        ("start", "開始使用"),
        ("help", "使用說明"),
        ("status", "目前狀態與 GPU"),
        ("stop", "停止轉錄"),
        ("language", "語言 / Language"),
    ],
    "en": [
        ("start", "Get started"),
        ("help", "How to use"),
        ("status", "Status and GPU"),
        ("stop", "Stop a transcription"),
        ("language", "語言 / Language"),
    ],
}

# --- /status ---


def status_state(
    name: str | None, active: bool = False, step: str | None = None, lang: str = "zh"
) -> str:
    """
    The state line: transcribing, preparing (queued) or idle.

    Transcribing always adds the step line below it, 準備中 until the first stage
    arrives.
    """
    if lang == "en":
        if name is None:
            return "Idle"
        if not active:
            return f"Preparing: {escape(name)}"
        return f"Transcribing: {escape(name)}\nStep: {step or 'Preparing'}"
    if name is None:
        return "閒置中"
    if not active:
        return f"準備中：{escape(name)}"
    return f"轉錄中：{escape(name)}\n步驟：{step or '準備中'}"


def render_status(
    engine: str, state: str, waiting: int | None, gpu_text: str, lang: str = "zh"
) -> str:
    """
    /status: the title, model and job, and the GPU block; no queue line when waiting
    is None (no job).

    gpu_text is the block of the computer that transcribes (the GPU container, or this
    machine with the local engine), with its RAM line when there is one. Blank
    lines set the parts apart only when that block has several lines; around a single
    line they just leave gaps.
    """
    if lang == "en":
        title = title_line("Status")
        job = [f"Model: {engine}", state]
        if waiting is not None:
            files = "no other files" if not waiting else "1 file" if waiting == 1 else f"{waiting} files"
            job.append(f"Queued: {files}")
    else:
        title = title_line("目前狀態")
        job = [f"模型：{engine}", state]
        if waiting is not None:
            job.append(f"排隊：{waiting} 件" if waiting else "排隊：沒有其他檔案")
    separator = "\n\n" if "\n" in gpu_text else "\n"
    return separator.join([title, "\n".join(job), gpu_text])


# The remote engine's GPU line when there is no snapshot to lay out; to users it is just
# the GPU, in either language
GPU_STARTING = {"zh": "GPU：啟動中", "en": "GPU: starting up"}
GPU_OFF = {"zh": "GPU：未開機（不計費）", "en": "GPU: off (not billed)"}


def gpu_idle(minutes: int, lang: str = "zh") -> str:
    if lang == "en":
        return f"GPU: idle (shuts down after {minutes} min idle)"
    return f"GPU：閒置中（滿 {minutes} 分鐘自動關機）"


def gpu_query_failed(error_name: str, lang: str = "zh") -> str:
    if lang == "en":
        return f"GPU: status check failed ({escape(error_name)})"
    return f"GPU：狀態查詢失敗（{escape(error_name)}）"


def gpu_snapshot_age(age_sec: int, lang: str = "zh") -> str:
    """Goes right after the GPU model name of a snapshot."""
    return f" (updated {age_sec} sec ago)" if lang == "en" else f"（{age_sec} 秒前更新）"


# --- /stop ---

STOP_MENU = {"zh": title_line("要停止哪一個？"), "en": title_line("Which file should I stop?")}
STOP_ALL_BUTTON = {"zh": "全部停止", "en": "Stop all"}
_STOP_LATER = {
    "zh": "轉錄中的檔案會在幾秒內停止。",
    "en": "The file being transcribed will stop within a few seconds.",
}
NOTHING_TO_STOP = {"zh": "目前沒有在處理的檔案。", "en": "No file is being processed right now."}
STOP_MENU_EXPIRED = {
    "zh": "這個選單已過期，請重新輸入 /stop。",
    "en": "This menu has expired. Please send /stop again.",
}
STOP_MENU_ALL_DONE = {
    "zh": "這個選單上的檔案都已經完成或取消。",
    "en": "Every file on this menu has already finished or been cancelled.",
}
STOP_ENTRY_GONE = {
    "zh": "這個檔案已經完成或不在佇列中。",
    "en": "This file has already finished or is no longer in the queue.",
}


def stop_button(name: str, active: bool, lang: str = "zh") -> str:
    """Button text is not parsed as HTML, so the file name goes in as is."""
    if lang == "en":
        return f"{name} ({'transcribing' if active else 'queued'})"
    return f"{name}（{'轉錄中' if active else '排隊中'}）"


def stop_sent(name: str, active: bool, lang: str = "zh") -> str:
    line = f"{'Stop requested: ' if lang == 'en' else '已送出停止：'}{escape(name)}"
    return f"{line}\n{_STOP_LATER[lang]}" if active else line


def stop_sent_all(count: int, lang: str = "zh") -> str:
    line = f"Stop requested: all files ({count})" if lang == "en" else f"已送出停止：全部 {count} 件"
    return f"{line}\n{_STOP_LATER[lang]}"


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
