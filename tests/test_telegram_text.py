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
    assert tt.title_line("🎙️", "轉錄中", "a<b>&c.m4a") == "🎙️ <b>轉錄中</b>　a&lt;b&gt;&amp;c.m4a"


def test_title_line_without_name_has_no_separator():
    assert tt.title_line("📊", "目前狀態") == "📊 <b>目前狀態</b>"


# --- Progress list ---

_FULL_EVENTS = [("上傳中（12.34 MB）", 0), ("等待 GPU 啟動", 3), ("轉檔", 22), ("人聲分離", 26)]


def _render(events, plan=None, duration=4158):
    return tt.render_progress("voice.ogg", plan or tt.progress_plan(True), events, duration)


def test_progress_full_list_up_to_vocal_separation():
    assert _render(_FULL_EVENTS) == (
        "🎙️ <b>轉錄中</b>　voice.ogg\n"
        "🎧 音檔長度：1 小時 9 分\n"
        "\n"
        "✅ 上傳 12.34 MB　0:03\n"
        "✅ 啟動 GPU　0:19\n"
        "✅ 轉檔　0:04\n"
        "⏳ 人聲分離\n"
        "▫️ 語音辨識"
    )


def test_progress_bar_for_recognition_parts():
    text = _render(_FULL_EVENTS + [("語音辨識 第 3／8 段", 100)])
    assert "✅ 人聲分離　1:14" in text.splitlines()
    assert text.splitlines()[-1] == "⏳ 語音辨識　▰▰▱▱▱▱▱▱ 3／8"


def test_progress_bar_scales_to_ten_cells():
    text = _render([("語音辨識 第 11／20 段", 0)])
    assert text.splitlines()[-1] == "⏳ 語音辨識　▰▰▰▰▰▱▱▱▱▱ 11／20"


def test_progress_unknown_stage_is_appended():
    lines = _render(_FULL_EVENTS[:3] + [("壓縮快取", 30)]).splitlines()
    assert "⏳ 轉檔" in lines and "▫️ 語音辨識" in lines
    assert lines[-1] == "⏳ 壓縮快取"


def test_progress_without_vocal_separation_or_duration():
    assert _render([("上傳中（5.00 MB）", 0)], plan=tt.progress_plan(False), duration=None) == (
        "🎙️ <b>轉錄中</b>　voice.ogg\n"
        "\n"
        "⏳ 上傳 5.00 MB\n"
        "▫️ 啟動 GPU\n"
        "▫️ 轉檔\n"
        "▫️ 語音辨識"
    )


def test_progress_skipped_steps_count_as_done_without_time():
    lines = _render([("上傳中（5.00 MB）", 0), ("人聲分離", 9)]).splitlines()
    assert lines[-5:] == ["✅ 上傳 5.00 MB　0:09", "✅ 啟動 GPU", "✅ 轉檔", "⏳ 人聲分離", "▫️ 語音辨識"]


def test_local_engine_list_has_no_upload_or_gpu_start():
    text = _render(
        [("轉檔", 0), ("語音辨識 第 1／3 段", 4)], plan=tt.progress_plan(False, "local"), duration=200
    )

    steps = text.split("\n\n", 1)[1].splitlines()
    assert steps == ["✅ 轉檔　0:04", "⏳ 語音辨識　▱▱▱ 1／3"]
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
    text = tt.render_summary("voice.ogg", 4158, 463, 15826, 2, "繁體中文", "moss")
    assert text == (
        "✅ <b>轉錄完成</b>　voice.ogg\n"
        "\n"
        "🎧 音檔長度：1 小時 9 分\n"
        "⏱️ 處理時間：7 分 43 秒\n"
        "📝 字數：15,826 字\n"
        "👥 語者：2 位\n"
        "🌐 語言：繁體中文\n"
        "🤖 模型：moss"
    )


def test_summary_missing_duration():
    text = tt.render_summary("a", None, 300, 1, 0, "", "moss")
    assert "⏱️ 處理時間：5 分" in text.splitlines()
    assert "音檔長度" not in text


def test_summary_omits_missing_speakers_and_language():
    text = tt.render_summary("a", 60, 30, 10, 0, "", "moss")
    assert "👥" not in text and "🌐" not in text
    assert "🤖 模型：moss" in text


# --- Other screens ---


def test_receiving_and_queued():
    assert tt.receiving("voice.ogg") == "📥 <b>接收中</b>　voice.ogg\n正在下載並檢查檔案…"
    assert tt.queued("voice.ogg", 2) == "⏳ <b>排隊中</b>　voice.ogg\n前面還有 2 件，輪到時會自動開始。"


def test_end_states():
    assert tt.cancelled("voice.ogg") == "⏹️ <b>已取消</b>　voice.ogg"
    assert tt.no_speech("voice.ogg") == (
        "🔇 <b>沒有偵測到語音</b>　voice.ogg\n請確認錄音裡有人聲，或靠近麥克風再錄一次。"
    )
    assert tt.failed("voice.ogg") == (
        "❌ <b>轉錄失敗</b>　voice.ogg\n處理時發生錯誤，請稍後再傳一次。\n"
        "💡 一直失敗的話，請確認檔案能正常播放。"
    )
    assert tt.too_long("voice.ogg", 18120, 14400) == (
        "⚠️ <b>音檔太長</b>　voice.ogg\n長度 5 小時 2 分，上限 4 小時。\n"
        "💡 請切成較短的檔案分次上傳，或在主機上用 CLI 處理。"
    )


def test_rejections_before_download():
    lines = tt.too_large(2100, 2000, "請改用 CLI 模式處理此檔案。").splitlines()
    assert lines[0] == "⚠️ <b>檔案太大</b>（約 2100 MB）"
    assert lines[1] == "超過目前 2000 MB 的下載上限。"
    assert lines[-1] == "💡 請改用 CLI 模式處理此檔案。"
    assert tt.UNSUPPORTED_FILE == (
        "⚠️ <b>不支援這種檔案</b>\n請傳音檔（m4a、mp3、ogg、flac、wav、opus、aac）或影片（mov、mp4、m4v、mkv、webm…）"
    )
    assert tt.UNKNOWN_FILE_TYPE == "⚠️ <b>認不出檔案類型</b>\n請上傳音檔或影片。"
    assert tt.UNAUTHORIZED == "🚫 你沒有使用這個 Bot 的權限。"
    assert tt.NOT_READY == "⏳ 系統還在啟動，請稍後再試。"


def test_stop_texts():
    assert tt.STOP_MENU == "⏹️ <b>要停止哪一個？</b>"
    assert tt.stop_button("a<b>.m4a", active=True) == "⏹ a<b>.m4a（轉錄中）"  # buttons do not parse HTML
    assert tt.stop_button("b.m4a", active=False) == "⏹ b.m4a（排隊中）"
    assert tt.stop_sent("a.m4a", active=True) == (
        "⏹️ 已送出停止：a.m4a\n轉錄中的檔案會在幾秒內停止。"
    )
    assert tt.stop_sent("b.m4a", active=False) == "⏹️ 已送出停止：b.m4a"
    assert tt.stop_sent_all(3) == "⏹️ 已送出停止：全部 3 件\n轉錄中的檔案會在幾秒內停止。"
    assert tt.NOTHING_TO_STOP == "ℹ️ 目前沒有在處理的檔案。"
    assert tt.STOP_MENU_EXPIRED == "ℹ️ 這個選單已過期，請重新輸入 /stop。"
    assert tt.STOP_MENU_ALL_DONE == "ℹ️ 這個選單上的檔案都已經完成或取消。"
    assert tt.STOP_ENTRY_GONE == "ℹ️ 這個檔案已經完成或不在佇列中。"


def test_status_layout():
    text = tt.render_status(
        engine="moss",
        state=tt.status_state("voice.ogg", active=True, step="語音辨識 3／8"),
        waiting=2,
        gpu_text="🖥️ GPU：X\n💾 RAM：R",
    )
    assert text == (
        "📊 <b>目前狀態</b>\n\n🤖 模型：moss\n🔴 轉錄中：voice.ogg\n⏳ 步驟：語音辨識 3／8\n"
        "📚 排隊：2 件\n\n🖥️ GPU：X\n💾 RAM：R"
    )
    assert tt.status_state("voice.ogg", True, "轉檔") == "🔴 轉錄中：voice.ogg\n⏳ 步驟：轉檔"
    assert tt.status_state("voice.ogg", True, None) == "🔴 轉錄中：voice.ogg\n⏳ 步驟：準備中"
    assert tt.status_state("v.ogg", active=False) == "🟡 準備中：v.ogg"
    assert tt.status_state(None) == "🟢 閒置中"
    idle = tt.render_status("moss", tt.status_state(None), None, "🖥️ GPU：X")
    assert "📚" not in idle and not idle.endswith("\n")
    assert "📚 排隊：沒有其他檔案" in tt.render_status("moss", "s", 0, "g")


@pytest.mark.parametrize(
    "state, waiting, gpu_text",
    [
        (tt.status_state(None), None, "🖥️ GPU：未開機（不計費）"),
        (tt.status_state("voice.ogg", active=False), 0, "🖥️ GPU：閒置中（滿 2 分鐘自動關機）"),
        (tt.status_state("voice.ogg", active=True, step="上傳 38 KB"), 0, "🖥️ GPU：啟動中"),
    ],
)
def test_status_has_no_blank_lines_when_the_gpu_block_is_one_line(state, waiting, gpu_text):
    lines = tt.render_status("MOSS", state, waiting, gpu_text).splitlines()

    assert lines[:2] == ["📊 <b>目前狀態</b>", "🤖 模型：MOSS"]
    assert lines[-1] == gpu_text
    assert "" not in lines


def test_dynamic_names_are_escaped():
    evil = "a<b>&c.m4a"
    for text in (
        tt.render_progress(evil, tt.progress_plan(True), [("轉檔", 0)], None),
        tt.render_summary(evil, 60, 30, 10, 0, "", "moss"),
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


_SUMMARY_ARGS = ("a.m4a", 4158, 463, 15826, 2, "繁體中文", "moss")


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
    static = [tt.START_TEXT, tt.HELP_TEXT, tt.no_audio_track("x.mov").replace("x.mov", "")]
    static += [desc for _, desc in tt.BOT_COMMANDS]
    for text in static:
        bare = text.replace("<b>", "").replace("</b>", "")
        assert not any(ch in bare for ch in "<>&"), text


def test_progress_shows_a_received_step_even_if_not_planned():
    lines = _render([("上傳中（5.00 MB）", 0), ("人聲分離", 4)], plan=tt.progress_plan(False)).splitlines()
    assert lines[-5:] == ["✅ 上傳 5.00 MB　0:04", "✅ 啟動 GPU", "✅ 轉檔", "⏳ 人聲分離", "▫️ 語音辨識"]


def test_unplanned_step_keeps_fixed_order_and_times_the_step_before_it():
    lines = _render([("轉檔", 0), ("人聲分離", 5)], plan=tt.progress_plan(False)).splitlines()
    assert lines[-5:] == ["✅ 上傳", "✅ 啟動 GPU", "✅ 轉檔　0:05", "⏳ 人聲分離", "▫️ 語音辨識"]


# --- Review round 1 ---


def test_progress_retry_clears_previous_part_count():
    events = _FULL_EVENTS + [
        ("語音辨識", 100), ("語音辨識 第 3／8 段", 160),
        ("轉檔", 200), ("人聲分離", 204), ("語音辨識", 280),  # rerun after a container crash
    ]
    assert _render(events).splitlines()[-1] == "⏳ 語音辨識"
    assert tt.progress_step_label(events) == "語音辨識"


def test_too_long_rounds_minutes_up_so_length_exceeds_limit():
    assert "長度 4 小時 1 分，上限 4 小時。" in tt.too_long("v.ogg", 14430, 14400)


def test_summary_lists_queue_wait_separately():
    text = tt.render_summary("a", 600, 60, 3000, 2, "繁體中文", "moss", queue_sec=1200)
    assert "⏱️ 處理時間：1 分" in text.splitlines()
    assert "⏳ 排隊：20 分" in text.splitlines()
    assert "排隊" not in tt.render_summary("a", 600, 60, 3000, 2, "", "moss", queue_sec=9)


def test_too_long_rounds_seconds_up_below_an_hour():
    assert "長度 30 分 1 秒，上限 30 分。" in tt.too_long("v.ogg", 1800.4, 1800)


def test_plain_recognition_event_clears_part_count():
    events = [("語音辨識", 0), ("語音辨識 第 3／8 段", 5), ("語音辨識", 9)]  # on the rerun the polling missed the first two steps
    assert _render(events).splitlines()[-1] == "⏳ 語音辨識"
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
    assert text.splitlines()[-3:] == ["⏳ 轉檔", "▫️ 人聲分離", "▫️ 語音辨識"]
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
        "✅ 上傳 5.00 MB　0:01", "✅ 啟動 GPU　0:01", "✅ 轉檔　0:30", "✅ 人聲分離　0:10",
        "⏳ 語音辨識",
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
        "✅ 上傳 5.00 MB　0:01", "✅ 啟動 GPU　0:01", "✅ 轉檔　0:30", "✅ 人聲分離　0:10",
        "⏳ 語音辨識",
    ]
