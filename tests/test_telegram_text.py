"""Telegram user text (pure functions): final wording compared verbatim."""

import pytest

from src import telegram_text as tt


@pytest.mark.parametrize(
    "sec, expected",
    [
        (59, "59 秒"),
        (60, "1 分"),
        (61, "1 分 1 秒"),
        (3599, "59 分 59 秒"),
        (3600, "1 小時"),
        (4158, "1 小時 9 分"),
    ],
)
def test_format_duration_zh(sec, expected):
    assert tt.format_duration_zh(sec) == expected


@pytest.mark.parametrize("sec, expected", [(3, "0:03"), (19, "0:19"), (65, "1:05")])
def test_format_step_time(sec, expected):
    assert tt.format_step_time(sec) == expected


def test_title_line_escapes_file_name():
    assert tt.title_line("轉錄中", "a<b>&c.m4a") == "<b>轉錄中</b>　a&lt;b&gt;&amp;c.m4a"


def test_title_line_without_name_has_no_separator():
    assert tt.title_line("目前狀態") == "<b>目前狀態</b>"


# --- Progress list ---

_FULL_EVENTS = [("上傳中（12.34 MB）", 0), ("等待 GPU 啟動", 3), ("轉檔", 22), ("人聲分離", 26)]


def _render(events, plan=None, duration=4158):
    return tt.render_progress("voice.ogg", plan or tt.progress_plan(True), events, duration)


def test_progress_full_list_up_to_vocal_separation():
    assert _render(_FULL_EVENTS) == (
        "<b>轉錄中</b>　voice.ogg\n"
        "音檔長度：1 小時 9 分\n"
        "\n"
        "✓ 上傳 12.34 MB　0:03\n"
        "✓ 啟動 GPU　0:19\n"
        "✓ 轉檔　0:04\n"
        "→ 人聲分離\n"
        "· 語音辨識"
    )


def test_progress_bar_for_recognition_parts():
    text = _render(_FULL_EVENTS + [("語音辨識 第 3／8 段", 100)])
    assert "✓ 人聲分離　1:14" in text.splitlines()
    assert text.splitlines()[-1] == "→ 語音辨識　▰▰▱▱▱▱▱▱ 3／8"


def test_progress_bar_scales_to_ten_cells():
    text = _render([("語音辨識 第 11／20 段", 0)])
    assert text.splitlines()[-1] == "→ 語音辨識　▰▰▰▰▰▱▱▱▱▱ 11／20"


def test_progress_unknown_stage_is_appended():
    lines = _render(_FULL_EVENTS[:3] + [("壓縮快取", 30)]).splitlines()
    assert "→ 轉檔" in lines and "· 語音辨識" in lines
    assert lines[-1] == "→ 壓縮快取"


def test_progress_without_vocal_separation_or_duration():
    assert _render([("上傳中（5.00 MB）", 0)], plan=tt.progress_plan(False), duration=None) == (
        "<b>轉錄中</b>　voice.ogg\n"
        "\n"
        "→ 上傳 5.00 MB\n"
        "· 啟動 GPU\n"
        "· 轉檔\n"
        "· 語音辨識"
    )


def test_progress_skipped_steps_count_as_done_without_time():
    lines = _render([("上傳中（5.00 MB）", 0), ("人聲分離", 9)]).splitlines()
    assert lines[-5:] == ["✓ 上傳 5.00 MB　0:09", "✓ 啟動 GPU", "✓ 轉檔", "→ 人聲分離", "· 語音辨識"]


def test_local_engine_list_has_no_upload_or_gpu_start():
    text = _render(
        [("轉檔", 0), ("語音辨識 第 1／3 段", 4)], plan=tt.progress_plan(False, "local"), duration=200
    )

    steps = text.split("\n\n", 1)[1].splitlines()
    assert steps == ["✓ 轉檔　0:04", "→ 語音辨識　▱▱▱ 1／3"]
    assert "上傳" not in text and "啟動 GPU" not in text


def test_progress_plan_by_engine():
    assert tt.progress_plan(True, "local") == ["轉檔", "人聲分離", "語音辨識"]
    assert tt.progress_plan(True, "modal") == ["上傳", "啟動 GPU", "轉檔", "人聲分離", "語音辨識"]
    assert tt.progress_plan(True) == tt.progress_plan(True, "modal")


def test_progress_step_label_for_status():
    assert tt.progress_step_label(_FULL_EVENTS) == "人聲分離"
    assert tt.progress_step_label(_FULL_EVENTS + [("語音辨識 第 3／8 段", 1)]) == "語音辨識 3／8"
    assert tt.progress_step_label([]) is None
    assert tt.progress_step_label([("上傳中（12.34 MB）", 0)]) == "上傳 12.34 MB"


def test_summary_full():
    text = tt.render_summary("voice.ogg", 4158, 463, 15826, 2, "moss")
    assert text == (
        "✅ <b>轉錄完成</b>　voice.ogg\n"
        "\n"
        "音檔長度：1 小時 9 分\n"
        "處理時間：7 分 43 秒\n"
        "字數：15,826 字\n"
        "語者：2 位\n"
        "模型：moss"
    )


def test_summary_missing_duration():
    text = tt.render_summary("a", None, 300, 1, 0, "moss")
    assert "處理時間：5 分" in text.splitlines()
    assert "音檔長度" not in text


def test_summary_omits_missing_speakers_and_language():
    text = tt.render_summary("a", 60, 30, 10, 0, "moss")
    assert "語者" not in text and "語言" not in text
    assert "模型：moss" in text


# --- Other screens ---


def test_receiving_and_queued():
    assert tt.receiving("voice.ogg") == "<b>接收中</b>　voice.ogg\n正在下載並檢查檔案…"
    assert tt.queued("voice.ogg", 2) == "<b>排隊中</b>　voice.ogg\n前面還有 2 件，輪到時會自動開始。"


def test_end_states():
    assert tt.cancelled("voice.ogg") == "<b>已取消</b>　voice.ogg"
    assert tt.no_speech("voice.ogg") == (
        "<b>沒有偵測到語音</b>　voice.ogg\n請確認錄音裡有人聲，或靠近麥克風再錄一次。"
    )
    assert tt.failed("voice.ogg") == (
        "❌ <b>轉錄失敗</b>　voice.ogg\n處理時發生錯誤，請稍後再傳一次。\n"
        "一直失敗的話，請確認檔案能正常播放。"
    )
    assert tt.too_long("voice.ogg", 18120, 14400) == (
        "⚠️ <b>音檔太長</b>　voice.ogg\n長度 5 小時 2 分，上限 4 小時。\n"
        "請切成較短的檔案分次上傳，或在主機上用 CLI 處理。"
    )


def test_rejections_before_download():
    lines = tt.too_large(2100, 2000, "請改用 CLI 模式處理此檔案。").splitlines()
    assert lines[0] == "⚠️ <b>檔案太大</b>（約 2100 MB）"
    assert lines[1] == "超過目前 2000 MB 的下載上限。"
    assert lines[-1] == "請改用 CLI 模式處理此檔案。"
    assert tt.UNSUPPORTED_FILE["zh"] == (
        "⚠️ <b>不支援這種檔案</b>\n請傳音檔（m4a、mp3、ogg、flac、wav、opus、aac）或影片（mov、mp4、m4v、mkv、webm…）"
    )
    assert tt.UNKNOWN_FILE_TYPE["zh"] == "⚠️ <b>認不出檔案類型</b>\n請上傳音檔或影片。"
    assert tt.UNAUTHORIZED["zh"] == "你沒有使用這個 Bot 的權限。"
    assert tt.NOT_READY["zh"] == "系統還在啟動，請稍後再試。"


def test_stop_texts():
    assert tt.STOP_MENU["zh"] == "<b>要停止哪一個？</b>"
    assert tt.stop_button("a<b>.m4a", active=True) == "a<b>.m4a（轉錄中）"  # buttons do not parse HTML
    assert tt.stop_button("b.m4a", active=False) == "b.m4a（排隊中）"
    assert tt.stop_sent("a.m4a", active=True) == (
        "已送出停止：a.m4a\n轉錄中的檔案會在幾秒內停止。"
    )
    assert tt.stop_sent("b.m4a", active=False) == "已送出停止：b.m4a"
    assert tt.stop_sent_all(3) == "已送出停止：全部 3 件\n轉錄中的檔案會在幾秒內停止。"
    assert tt.NOTHING_TO_STOP["zh"] == "目前沒有在處理的檔案。"
    assert tt.STOP_MENU_EXPIRED["zh"] == "這個選單已過期，請重新輸入 /stop。"
    assert tt.STOP_MENU_ALL_DONE["zh"] == "這個選單上的檔案都已經完成或取消。"
    assert tt.STOP_ENTRY_GONE["zh"] == "這個檔案已經完成或不在佇列中。"


def test_status_layout():
    text = tt.render_status(
        engine="moss",
        state=tt.status_state("voice.ogg", active=True, step="語音辨識 3／8"),
        waiting=2,
        gpu_text="GPU：X\nRAM：R",
    )
    assert text == (
        "<b>目前狀態</b>\n\n模型：moss\n轉錄中：voice.ogg\n步驟：語音辨識 3／8\n"
        "排隊：2 件\n\nGPU：X\nRAM：R"
    )
    assert tt.status_state("voice.ogg", True, "轉檔") == "轉錄中：voice.ogg\n步驟：轉檔"
    assert tt.status_state("voice.ogg", True, None) == "轉錄中：voice.ogg\n步驟：準備中"
    assert tt.status_state("v.ogg", active=False) == "準備中：v.ogg"
    assert tt.status_state(None) == "閒置中"
    idle = tt.render_status("moss", tt.status_state(None), None, "GPU：X")
    assert "排隊" not in idle and not idle.endswith("\n")
    assert "排隊：沒有其他檔案" in tt.render_status("moss", "s", 0, "g")


@pytest.mark.parametrize(
    "state, waiting, gpu_text",
    [
        (tt.status_state(None), None, "GPU：未開機（不計費）"),
        (tt.status_state("voice.ogg", active=False), 0, "GPU：閒置中（滿 2 分鐘自動關機）"),
        (tt.status_state("voice.ogg", active=True, step="上傳 38 KB"), 0, "GPU：啟動中"),
    ],
)
def test_status_has_no_blank_lines_when_the_gpu_block_is_one_line(state, waiting, gpu_text):
    lines = tt.render_status("MOSS", state, waiting, gpu_text).splitlines()

    assert lines[:2] == ["<b>目前狀態</b>", "模型：MOSS"]
    assert lines[-1] == gpu_text
    assert "" not in lines


def test_dynamic_names_are_escaped():
    evil = "a<b>&c.m4a"
    for text in (
        tt.render_progress(evil, tt.progress_plan(True), [("轉檔", 0)], None),
        tt.render_summary(evil, 60, 30, 10, 0, "moss"),
        tt.cancelled(evil),
        tt.stop_sent(evil, active=False),
        tt.status_state(evil, active=True, step=None),
        tt.caption(evil),
    ):
        assert "a&lt;b&gt;&amp;c.m4a" in text and evil not in text


def test_no_audio_track_text():
    assert tt.no_audio_track("IMG_9269.mov") == (
        "⚠️ <b>影片沒有可用的音軌</b>　IMG_9269.mov\n找不到能處理的聲音，請確認影片有錄到聲音。"
    )


def test_no_audio_track_escapes_the_file_name():
    text = tt.no_audio_track("a<b>&c.mov")
    assert "a&lt;b&gt;&amp;c.mov" in text
    assert "a<b>&c.mov" not in text
    bare = text.replace("<b>", "").replace("</b>", "")
    for entity in ("&lt;", "&gt;", "&amp;"):
        bare = bare.replace(entity, "")
    assert not any(ch in bare for ch in "<>&"), text


def test_damaged_audio_text():
    assert tt.damaged_audio("a.m4a") == (
        "❌ <b>音檔有損壞</b>　a.m4a\n為了避免逐字稿缺漏，這個檔案沒有轉錄。請換一個完整的檔案再傳。"
    )


def test_damaged_audio_escapes_the_file_name_and_has_no_internal_terms():
    text = tt.damaged_audio("a<b>.m4a")
    assert "a&lt;b&gt;.m4a" in text
    bare = text.replace("a&lt;b&gt;.m4a", "").replace("<b>", "").replace("</b>", "")
    assert not any(ch in bare for ch in "<>&"), text
    assert "Modal" not in bare and "雲端" not in bare


_SUMMARY_ARGS = ("a.m4a", 4158, 463, 15826, 2, "moss")


def test_summary_notice_when_the_damage_is_not_located():
    plain = tt.render_summary(*_SUMMARY_ARGS)
    damaged = tt.render_summary(*_SUMMARY_ARGS, audio_damaged=True)

    assert damaged == plain + "\n\n⚠️ 這個音檔可能有損壞，逐字稿可能缺一段。"
    assert tt.render_summary(*_SUMMARY_ARGS, audio_damaged=False) == plain


@pytest.mark.parametrize(
    "gaps, notice",
    [
        (
            [(12.3, 14.7), (30.7, 33.2)],
            "⚠️ 這個音檔有損壞，00:12～00:15、00:30～00:34 的聲音讀不到，逐字稿可能缺這幾段。",
        ),
        (
            [(12.3, 14.7), (30.7, 33.2), (49.1, 51.6)],
            "⚠️ 這個音檔有損壞，00:12～00:15、00:30～00:34、00:49～00:52 的聲音讀不到，逐字稿可能缺這幾段。",
        ),
        (
            [(12.3, 14.7), (30.7, 33.2), (49.1, 51.6), (70.0, 72.5), (3599.2, 3725.0)],
            "⚠️ 這個音檔有損壞，00:12～00:15、00:30～00:34、00:49～00:52 等 5 處的聲音讀不到，逐字稿可能缺這幾段。",
        ),
        (
            [(3599.2, 3725.0)],
            "⚠️ 這個音檔有損壞，59:59～01:02:05 的聲音讀不到，逐字稿可能缺這一段。",
        ),
    ],
    ids=["two", "three", "five", "past-an-hour"],
)
def test_summary_notice_lists_at_most_three_damaged_spans(gaps, notice):
    text = tt.render_summary(*_SUMMARY_ARGS, audio_damaged=gaps)

    assert text == tt.render_summary(*_SUMMARY_ARGS) + "\n\n" + notice
    assert not any(ch in notice for ch in "<>&")


def test_static_texts_have_no_html_special_chars():
    static = [tt.no_audio_track("x.mov").replace("x.mov", "")]
    for lang in ("zh", "en"):
        static += [tt.START_TEXT[lang], tt.HELP_TEXT[lang]]
        static += [desc for _, desc in tt.BOT_COMMANDS[lang]]
    for text in static:
        bare = text.replace("<b>", "").replace("</b>", "")
        assert not any(ch in bare for ch in "<>&"), text


def test_progress_shows_a_received_step_even_if_not_planned():
    lines = _render([("上傳中（5.00 MB）", 0), ("人聲分離", 4)], plan=tt.progress_plan(False)).splitlines()
    assert lines[-5:] == ["✓ 上傳 5.00 MB　0:04", "✓ 啟動 GPU", "✓ 轉檔", "→ 人聲分離", "· 語音辨識"]


def test_unplanned_step_keeps_fixed_order_and_times_the_step_before_it():
    lines = _render([("轉檔", 0), ("人聲分離", 5)], plan=tt.progress_plan(False)).splitlines()
    assert lines[-5:] == ["✓ 上傳", "✓ 啟動 GPU", "✓ 轉檔　0:05", "→ 人聲分離", "· 語音辨識"]


# --- Review round 1 ---


def test_progress_retry_clears_previous_part_count():
    events = _FULL_EVENTS + [
        ("語音辨識", 100), ("語音辨識 第 3／8 段", 160),
        ("轉檔", 200), ("人聲分離", 204), ("語音辨識", 280),  # rerun after a container crash
    ]
    assert _render(events).splitlines()[-1] == "→ 語音辨識"
    assert tt.progress_step_label(events) == "語音辨識"


def test_too_long_rounds_minutes_up_so_length_exceeds_limit():
    assert "長度 4 小時 1 分，上限 4 小時。" in tt.too_long("v.ogg", 14430, 14400)


def test_summary_lists_queue_wait_separately():
    text = tt.render_summary("a", 600, 60, 3000, 2, "moss", queue_sec=1200)
    assert "處理時間：1 分" in text.splitlines()
    assert "排隊：20 分" in text.splitlines()
    assert "排隊" not in tt.render_summary("a", 600, 60, 3000, 2, "moss", queue_sec=9)


def test_too_long_rounds_seconds_up_below_an_hour():
    assert "長度 30 分 1 秒，上限 30 分。" in tt.too_long("v.ogg", 1800.4, 1800)


def test_plain_recognition_event_clears_part_count():
    events = [("語音辨識", 0), ("語音辨識 第 3／8 段", 5), ("語音辨識", 9)]  # on the rerun the polling missed the first two steps
    assert _render(events).splitlines()[-1] == "→ 語音辨識"
    assert tt.progress_step_label(events) == "語音辨識"


# --- Container runs ---


def test_progress_events_with_run_render_the_same():
    events = [
        ("上傳中（12.34 MB）", 0, None), ("等待 GPU 啟動", 3, None),
        ("轉檔", 22, "r1"), ("人聲分離", 26, "r1"),
    ]
    assert _render(events) == _render(_FULL_EVENTS)


@pytest.mark.parametrize("runs", [("r1", "r2"), (None, None)])
def test_new_step_clears_part_count(runs):
    # With r1 → r2 the container reran; without runs it is a step change in one run
    events = [("語音辨識 第 3／8 段", 0, runs[0]), ("轉檔", 9, runs[1])]
    text = _render(events)
    assert text.splitlines()[-3:] == ["→ 轉檔", "· 人聲分離", "· 語音辨識"]
    assert "3／8" not in text
    assert tt.progress_step_label(events) == "轉檔"


def test_rerun_times_steps_with_the_new_run_only():
    events = [
        ("上傳中（5.00 MB）", 0), ("等待 GPU 啟動", 1),
        ("轉檔", 2, "r1"), ("人聲分離", 12, "r1"), ("語音辨識 第 1／9 段", 40, "r1"),
        # the container crashed and reran
        ("轉檔", 100, "r2"), ("人聲分離", 130, "r2"), ("語音辨識", 140, "r2"),
    ]
    assert _render(events).splitlines()[3:] == [
        "✓ 上傳 5.00 MB　0:01", "✓ 啟動 GPU　0:01", "✓ 轉檔　0:30", "✓ 人聲分離　0:10",
        "→ 語音辨識",
    ]


def test_rerun_during_vocal_separation_starts_a_new_run():
    first_run = [
        ("上傳中（5.00 MB）", 0), ("等待 GPU 啟動", 1), ("轉檔", 2, "r1"), ("人聲分離", 12, "r1"),
    ]
    # The container crashed during vocal separation and reran
    rerun = first_run + [("轉檔", 100, "r2")]
    assert tt.progress_step_label(rerun) == "轉檔"
    events = rerun + [("人聲分離", 130, "r2"), ("語音辨識", 140, "r2")]
    assert _render(events).splitlines()[3:] == [
        "✓ 上傳 5.00 MB　0:01", "✓ 啟動 GPU　0:01", "✓ 轉檔　0:30", "✓ 人聲分離　0:10",
        "→ 語音辨識",
    ]


# --- /start, /help and the command menus, both languages ---


def test_start_texts():
    assert tt.START_TEXT["zh"] == (
        "<b>嗨，我是語音轉文字機器人</b>\n"
        "\n"
        "傳語音訊息、音檔或影片給我，我會把逐字稿整理成 .txt 傳回來。\n"
        "\n"
        "<b>我會幫你</b>\n"
        "• 標註每一段的時間\n"
        "• 分出不同的說話者\n"
        "\n"
        "<b>指令</b>\n"
        "/status　目前狀態\n"
        "/stop　停止轉錄\n"
        "/help　使用說明\n"
        "/language　語言 / Language"
    )
    assert tt.START_TEXT["en"] == (
        "<b>Hi, I turn speech into text</b>\n"
        "\n"
        "Send me a voice message, an audio file or a video, and I will send back the transcript as a .txt file.\n"
        "\n"
        "<b>What you get</b>\n"
        "• Timestamps for every segment\n"
        "• Each speaker labelled\n"
        "\n"
        "<b>Commands</b>\n"
        "/status　Current status\n"
        "/stop　Stop a transcription\n"
        "/help　How to use\n"
        "/language　語言 / Language"
    )


def test_help_texts():
    assert tt.HELP_TEXT["zh"] == (
        "<b>使用說明</b>\n"
        "\n"
        "<b>怎麼傳</b>\n"
        "• 按住麥克風錄音，放開就送出\n"
        "• 或用迴紋針上傳音檔或影片（m4a、mp3、wav、ogg、mov、mp4…）\n"
        "\n"
        "處理完成後，我會傳回逐字稿 .txt。\n"
        "\n"
        "<b>指令</b>\n"
        "/status\n"
        "目前檔案、排隊件數與 GPU 狀態\n"
        "\n"
        "/stop\n"
        "選擇要停止的檔案\n"
        "輸入 /stop all 全部停止\n"
        "\n"
        "/language\n"
        "切換介面語言（繁體中文、English）"
    )
    assert tt.HELP_TEXT["en"] == (
        "<b>How to use</b>\n"
        "\n"
        "<b>Sending a recording</b>\n"
        "• Hold the microphone button to record, then release to send\n"
        "• Or tap the paperclip to upload an audio file or a video (m4a, mp3, wav, ogg, mov, mp4…)\n"
        "\n"
        "When it is done, I will send back the transcript as a .txt file.\n"
        "\n"
        "<b>Commands</b>\n"
        "/status\n"
        "Current file, queue and GPU status\n"
        "\n"
        "/stop\n"
        "Choose a file to stop\n"
        "Type /stop all to stop everything\n"
        "\n"
        "/language\n"
        "Switch between Traditional Chinese and English"
    )


def test_command_menus():
    assert tt.BOT_COMMANDS["zh"] == [
        ("start", "開始使用"),
        ("help", "使用說明"),
        ("status", "目前狀態與 GPU"),
        ("stop", "停止轉錄"),
        ("language", "語言 / Language"),
    ]
    assert tt.BOT_COMMANDS["en"] == [
        ("start", "Get started"),
        ("help", "How to use"),
        ("status", "Status and GPU"),
        ("stop", "Stop a transcription"),
        ("language", "語言 / Language"),
    ]


# --- English interface ---


@pytest.mark.parametrize(
    "sec, expected",
    [
        (59, "59 sec"),
        (60, "1 min"),
        (61, "1 min 1 sec"),
        (3599, "59 min 59 sec"),
        (3600, "1 hr"),
        (4158, "1 hr 9 min"),
    ],
)
def test_format_duration_en(sec, expected):
    assert tt.format_duration_en(sec) == expected


def _render_en(events, plan=None, duration=4158):
    return tt.render_progress("voice.ogg", plan or tt.progress_plan(True), events, duration, lang="en")


def test_english_progress_list_is_drawn_from_the_chinese_stage_texts():
    assert _render_en(_FULL_EVENTS) == (
        "<b>Transcribing</b>　voice.ogg\n"
        "Audio length: 1 hr 9 min\n"
        "\n"
        "✓ Upload 12.34 MB　0:03\n"
        "✓ GPU startup　0:19\n"
        "✓ Conversion　0:04\n"
        "→ Vocal separation\n"
        "· Speech recognition"
    )


def test_english_progress_keeps_an_unknown_stage_as_reported():
    lines = _render_en(_FULL_EVENTS[:3] + [("壓縮快取", 30)]).splitlines()
    assert "→ Conversion" in lines
    assert lines[-1] == "→ 壓縮快取"


def test_english_progress_bar_for_recognition_parts():
    lines = _render_en(_FULL_EVENTS + [("語音辨識 第 3／8 段", 100)]).splitlines()
    assert "✓ Vocal separation　1:14" in lines
    assert lines[-1] == "→ Speech recognition　▰▰▱▱▱▱▱▱ 3/8"


def test_english_progress_list_of_the_local_engine():
    text = _render_en(
        [("轉檔", 0), ("語音辨識 第 1／3 段", 4)], plan=tt.progress_plan(False, "local"), duration=200
    )
    assert text == (
        "<b>Transcribing</b>　voice.ogg\n"
        "Audio length: 3 min 20 sec\n"
        "\n"
        "✓ Conversion　0:04\n"
        "→ Speech recognition　▱▱▱ 1/3"
    )


def test_english_receiving_and_queued():
    assert tt.receiving("voice.ogg", "en") == (
        "<b>Receiving</b>　voice.ogg\nDownloading and checking the file…"
    )
    assert tt.queued("voice.ogg", 2, "en") == (
        "<b>Queued</b>　voice.ogg\n2 files ahead. This one starts automatically when its turn comes."
    )
    assert tt.queued("voice.ogg", 1, "en") == (
        "<b>Queued</b>　voice.ogg\n1 file ahead. This one starts automatically when its turn comes."
    )


def test_english_summary_full():
    assert tt.render_summary("voice.ogg", 4158, 463, 15826, 2, "MOSS", lang="en") == (
        "✅ <b>Transcription complete</b>　voice.ogg\n"
        "\n"
        "Audio length: 1 hr 9 min\n"
        "Processing time: 7 min 43 sec\n"
        "Characters: 15,826\n"
        "Speakers: 2\n"
        "Model: MOSS"
    )


def test_english_summary_queue_line_and_missing_details():
    lines = tt.render_summary("a", 600, 60, 3000, 2, "MOSS", queue_sec=1200, lang="en").splitlines()
    assert lines[lines.index("Processing time: 1 min") + 1] == "Queue wait: 20 min"

    text = tt.render_summary("a", None, 60, 3000, 0, "MOSS", queue_sec=9, lang="en")
    assert not any(label in text for label in ("Audio length", "Queue wait", "Speakers"))


@pytest.mark.parametrize(
    "audio_damaged, notice",
    [
        (True, "⚠️ This audio file may be damaged, so the transcript may be missing a part."),
        (
            [(31.2, 36.5)],
            "⚠️ This audio file is damaged. The audio at 00:31-00:37 could not be read, "
            "so the transcript may be missing that part.",
        ),
        (
            [(12.3, 14.7), (30.7, 33.2)],
            "⚠️ This audio file is damaged. The audio at 00:12-00:15, 00:30-00:34 could not be read, "
            "so the transcript may be missing those parts.",
        ),
        (
            [(12.3, 14.7), (30.7, 33.2), (49.1, 51.6), (70.0, 72.5), (3599.2, 3725.0)],
            "⚠️ This audio file is damaged. The audio at 00:12-00:15, 00:30-00:34, 00:49-00:52 "
            "and elsewhere (5 places in all) could not be read, "
            "so the transcript may be missing those parts.",
        ),
    ],
    ids=["unlocated", "one", "two", "five"],
)
def test_english_summary_damage_notice(audio_damaged, notice):
    text = tt.render_summary(*_SUMMARY_ARGS, audio_damaged=audio_damaged, lang="en")

    assert text == tt.render_summary(*_SUMMARY_ARGS, lang="en") + "\n\n" + notice


def test_transcript_caption_and_file_name_in_both_languages():
    assert tt.caption("voice.ogg", "en") == "Transcript: voice.ogg"
    assert tt.transcript_file_name("voice", "en") == "voice_transcript.txt"
    assert tt.transcript_file_name("voice") == "voice_逐字稿.txt"


def test_english_end_states():
    assert tt.cancelled("voice.ogg", "en") == "<b>Cancelled</b>　voice.ogg"
    assert tt.no_speech("voice.ogg", "en") == (
        "<b>No speech detected</b>　voice.ogg\n"
        "Check that the recording has someone speaking, or record again closer to the microphone."
    )
    assert tt.failed("voice.ogg", "en") == (
        "❌ <b>Transcription failed</b>　voice.ogg\n"
        "Something went wrong while processing the file. Please send it again later.\n"
        "If it keeps failing, check that the file plays normally."
    )
    assert tt.damaged_audio("a.m4a", "en") == (
        "❌ <b>Damaged audio file</b>　a.m4a\n"
        "To avoid a transcript with missing parts, this file was not transcribed. "
        "Please send a complete copy."
    )
    assert tt.too_long("voice.ogg", 18120, 14400, "en") == (
        "⚠️ <b>Audio too long</b>　voice.ogg\n"
        "Length 5 hr 2 min, limit 4 hr.\n"
        "Split it into shorter files and send them one at a time, or process it on the host with the CLI."
    )
    assert tt.no_audio_track("IMG_9269.mov", "en") == (
        "⚠️ <b>No usable audio track in the video</b>　IMG_9269.mov\n"
        "No sound that can be processed was found. Check that the video was recorded with sound."
    )


def test_english_rejections_before_download():
    assert tt.too_large(2100, 2000, tt.TOO_LARGE_SELF_HOSTED_HINT["en"], "en") == (
        "⚠️ <b>File too large</b> (about 2100 MB)\n"
        "It is over the current download limit of 2000 MB.\n"
        "Please process this file in CLI mode instead."
    )
    assert tt.too_large(25, 20, tt.TOO_LARGE_OFFICIAL_HINT["en"], "en") == (
        "⚠️ <b>File too large</b> (about 25 MB)\n"
        "It is over the current download limit of 20 MB.\n"
        "Compress it at a lower bitrate and send it again (for example opus or m4a at 32-64 kbps; "
        "a 1-hour recording is about 15-28 MB), process the original file in CLI mode, "
        "or self-host a Bot API server to lift the limit (see docker-compose.yml)."
    )
    assert tt.UNSUPPORTED_FILE["en"] == (
        "⚠️ <b>Unsupported file type</b>\n"
        "Send an audio file (m4a, mp3, ogg, flac, wav, opus, aac) or a video (mov, mp4, m4v, mkv, webm…)."
    )
    assert tt.UNKNOWN_FILE_TYPE["en"] == (
        "⚠️ <b>Unknown file type</b>\nPlease upload an audio file or a video."
    )
    assert tt.UNAUTHORIZED["en"] == "You do not have permission to use this bot."
    assert tt.NOT_READY["en"] == "The bot is still starting up. Please try again in a moment."


def test_too_large_hints_in_traditional_chinese():
    assert tt.TOO_LARGE_SELF_HOSTED_HINT["zh"] == "請改用 CLI 模式處理此檔案。"
    assert tt.TOO_LARGE_OFFICIAL_HINT["zh"] == (
        "以較低位元率壓縮後再傳（例如 32-64kbps 的 opus/m4a，1 小時錄音約 15-28MB），"
        "改用 CLI 模式直接處理原始檔，或自架 Bot API server 解除限制（見 docker-compose.yml）。"
    )


def test_english_stop_texts():
    assert tt.STOP_MENU["en"] == "<b>Which file should I stop?</b>"
    assert tt.stop_button("a.m4a", active=True, lang="en") == "a.m4a (transcribing)"
    assert tt.stop_button("b.m4a", active=False, lang="en") == "b.m4a (queued)"
    assert tt.STOP_ALL_BUTTON["en"] == "Stop all"
    assert tt.stop_sent("a.m4a", active=True, lang="en") == (
        "Stop requested: a.m4a\nThe file being transcribed will stop within a few seconds."
    )
    assert tt.stop_sent("b.m4a", active=False, lang="en") == "Stop requested: b.m4a"
    assert tt.stop_sent_all(3, "en") == (
        "Stop requested: all files (3)\nThe file being transcribed will stop within a few seconds."
    )
    assert tt.NOTHING_TO_STOP["en"] == "No file is being processed right now."
    assert tt.STOP_MENU_EXPIRED["en"] == "This menu has expired. Please send /stop again."
    assert tt.STOP_MENU_ALL_DONE["en"] == "Every file on this menu has already finished or been cancelled."
    assert tt.STOP_ENTRY_GONE["en"] == "This file has already finished or is no longer in the queue."


def test_english_status_layout():
    state = tt.status_state(
        "voice.ogg", active=True, step=tt.progress_step_label([("語音辨識 第 3／8 段", 0)], "en"), lang="en"
    )
    assert tt.render_status("MOSS", state, 2, "GPU: X\nRAM: R", lang="en") == (
        "<b>Status</b>\n\nModel: MOSS\nTranscribing: voice.ogg\nStep: Speech recognition 3/8\n"
        "Queued: 2 files\n\nGPU: X\nRAM: R"
    )
    assert tt.status_state("voice.ogg", True, None, "en") == "Transcribing: voice.ogg\nStep: Preparing"
    assert tt.status_state("voice.ogg", active=False, lang="en") == "Preparing: voice.ogg"
    assert tt.status_state(None, lang="en") == "Idle"
    assert "Queued: 1 file" in tt.render_status("MOSS", "s", 1, "g", lang="en").splitlines()
    assert "Queued: no other files" in tt.render_status("MOSS", "s", 0, "g", lang="en").splitlines()
    assert "Queued" not in tt.render_status("MOSS", "Idle", None, "g", lang="en")


def test_english_status_step_labels():
    stages = ["上傳中（12.34 MB）", "等待 GPU 啟動", "轉檔", "人聲分離", "語音辨識"]
    labels = ["Upload 12.34 MB", "GPU startup", "Conversion", "Vocal separation", "Speech recognition"]
    for stage, label in zip(stages, labels):
        assert tt.progress_step_label([(stage, 0)], "en") == label
    assert tt.progress_step_label([], "en") is None


def test_gpu_fixed_texts_in_both_languages():
    assert [tt.GPU_STARTING["zh"], tt.gpu_idle(2), tt.GPU_OFF["zh"], tt.gpu_query_failed("ConnectionError")] == [
        "GPU：啟動中", "GPU：閒置中（滿 2 分鐘自動關機）", "GPU：未開機（不計費）",
        "GPU：狀態查詢失敗（ConnectionError）",
    ]
    assert tt.gpu_snapshot_age(12) == "（12 秒前更新）"
    assert [
        tt.GPU_STARTING["en"], tt.gpu_idle(2, "en"), tt.GPU_OFF["en"], tt.gpu_query_failed("ConnectionError", "en"),
    ] == [
        "GPU: starting up", "GPU: idle (shuts down after 2 min idle)", "GPU: off (not billed)",
        "GPU: status check failed (ConnectionError)",
    ]
    assert tt.gpu_snapshot_age(12, "en") == " (updated 12 sec ago)"


def test_language_menu_and_result_texts():
    assert tt.LANGUAGE_MENU == "<b>語言 / Language</b>"
    assert tt.LANGUAGE_SET == {
        "zh": "介面語言已改為繁體中文。\n已經送出的檔案會沿用原本的語言。",
        "en": "Interface language set to English.\nFiles you have already sent keep their earlier language.",
    }
    assert tt.LANGUAGE_NOT_SAVED == {
        "zh": "⚠️ <b>語言設定沒有儲存</b>\n請稍後再試一次。",
        "en": "⚠️ <b>Language setting was not saved</b>\nPlease try again later.",
    }


def test_english_damage_marker_for_the_transcript():
    assert tt.DAMAGE_MARK_EN == " (this part of the audio is damaged and could not be transcribed)"


def test_english_fixed_texts_have_no_internal_terms():
    name = "x.m4a"
    texts = [
        tt.START_TEXT["en"], tt.HELP_TEXT["en"], *(desc for _, desc in tt.BOT_COMMANDS["en"]),
        tt.render_progress(name, tt.progress_plan(True), [], None, lang="en"),
        tt.render_progress(name, tt.progress_plan(True, "local"), [], None, lang="en"),
        tt.GPU_STARTING["en"], tt.gpu_idle(2, "en"), tt.GPU_OFF["en"], tt.gpu_query_failed("", "en"),
        tt.receiving(name, "en"), tt.queued(name, 2, "en"), tt.cancelled(name, "en"),
        tt.no_speech(name, "en"), tt.failed(name, "en"), tt.damaged_audio(name, "en"),
        tt.too_long(name, 18120, 14400, "en"), tt.no_audio_track(name, "en"),
        tt.too_large(25, 20, tt.TOO_LARGE_OFFICIAL_HINT["en"], "en"),
        tt.too_large(2100, 2000, tt.TOO_LARGE_SELF_HOSTED_HINT["en"], "en"),
        tt.UNSUPPORTED_FILE["en"], tt.UNKNOWN_FILE_TYPE["en"], tt.UNAUTHORIZED["en"], tt.NOT_READY["en"],
        tt.STOP_MENU["en"], tt.stop_button(name, True, "en"), tt.stop_button(name, False, "en"),
        tt.STOP_ALL_BUTTON["en"], tt.stop_sent(name, True, "en"), tt.stop_sent_all(3, "en"),
        tt.NOTHING_TO_STOP["en"], tt.STOP_MENU_EXPIRED["en"], tt.STOP_MENU_ALL_DONE["en"],
        tt.STOP_ENTRY_GONE["en"], tt.LANGUAGE_SET["en"], tt.LANGUAGE_NOT_SAVED["en"], tt.DAMAGE_MARK_EN,
    ]
    for text in texts:
        fixed = text.replace(name, "").lower()
        for term in ("modal", "cloud", "window", "local", "container", "sidecar"):
            assert term not in fixed, (term, text)
