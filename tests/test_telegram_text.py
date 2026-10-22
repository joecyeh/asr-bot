"""Telegram 使用者文字（純函式）：定稿文字逐字比對。"""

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


# --- 進度清單 ---

_FULL_EVENTS = [("上傳中（12 MB）", 0), ("等待 GPU 啟動", 3), ("轉檔", 22), ("人聲分離", 26)]


def _render(events, plan=None, duration=4158):
    return tt.render_progress("voice.ogg", plan or tt.progress_plan(True), events, duration)


def test_progress_full_list_up_to_vocal_separation():
    assert _render(_FULL_EVENTS) == (
        "🎙️ <b>轉錄中</b>　voice.ogg\n"
        "🎧 音檔長度：1 小時 9 分\n"
        "\n"
        "✅ 上傳 12 MB　0:03\n"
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
    assert _render([("上傳中（5 MB）", 0)], plan=tt.progress_plan(False), duration=None) == (
        "🎙️ <b>轉錄中</b>　voice.ogg\n"
        "\n"
        "⏳ 上傳 5 MB\n"
        "▫️ 啟動 GPU\n"
        "▫️ 轉檔\n"
        "▫️ 語音辨識"
    )


def test_progress_skipped_steps_count_as_done_without_time():
    lines = _render([("上傳中（5 MB）", 0), ("人聲分離", 9)]).splitlines()
    assert lines[-5:] == ["✅ 上傳 5 MB　0:09", "✅ 啟動 GPU", "✅ 轉檔", "⏳ 人聲分離", "▫️ 語音辨識"]


def test_progress_step_label_for_status():
    assert tt.progress_step_label(_FULL_EVENTS) == "人聲分離"
    assert tt.progress_step_label(_FULL_EVENTS + [("語音辨識 第 3／8 段", 1)]) == "語音辨識 3／8"
    assert tt.progress_step_label([]) is None


def test_local_progress():
    assert tt.render_local_progress("voice.ogg", 4158) == (
        "🎙️ <b>轉錄中</b>　voice.ogg\n"
        "🎧 音檔長度：1 小時 9 分\n"
        "\n"
        "⏳ 辨識中，完成後會把逐字稿傳給你。"
    )
    assert "音檔長度" not in tt.render_local_progress("voice.ogg", None)


# --- 完成摘要 ---


def test_summary_full():
    text = tt.render_summary("voice.ogg", 4158, 463, 15826, 2, "繁體中文", "moss")
    assert text == (
        "✅ <b>轉錄完成</b>　voice.ogg\n"
        "\n"
        "🎧 音檔長度：1 小時 9 分\n"
        "⏱️ 處理時間：7 分 43 秒（9.0 倍速）\n"
        "📝 字數：15,826 字\n"
        "👥 語者：2 位\n"
        "🌐 語言：繁體中文\n"
        "🤖 模型：moss"
    )


def test_summary_speed_rounding_and_missing_duration():
    assert "⏱️ 處理時間：5 分（12 倍速）" in tt.render_summary("a", 3600, 300, 1, 0, "", "moss")
    text = tt.render_summary("a", None, 300, 1, 0, "", "moss")
    assert "⏱️ 處理時間：5 分" in text.splitlines()
    assert "音檔長度" not in text


def test_summary_omits_missing_speakers_and_language():
    text = tt.render_summary("a", 60, 30, 10, 0, "", "moss")
    assert "👥" not in text and "🌐" not in text
    assert "🤖 模型：moss" in text


# --- 其他畫面 ---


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
    assert tt.MODEL_UNAVAILABLE == (
        "❌ <b>模型目前無法使用</b>\n上次切換模型失敗，請用 /model 重新載入後再傳一次。"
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
    assert tt.UNSUPPORTED_FILE == "⚠️ <b>不支援這種檔案</b>\n請傳音訊檔：m4a、mp3、ogg、flac、wav、opus、aac"
    assert tt.UNKNOWN_FILE_TYPE == "⚠️ <b>認不出檔案類型</b>\n請上傳音訊檔案。"
    assert tt.UNAUTHORIZED == "🚫 你沒有使用這個 Bot 的權限。"
    assert tt.NOT_READY == "⏳ 系統還在啟動，請稍後再試。"


def test_model_texts():
    assert tt.model_menu("moss") == (
        "🤖 <b>辨識模型</b>\n目前使用：moss\n\n• <b>FireRed</b>：國語，最快、小聲段落最穩\n• <b>Breeze-26</b>：台灣國語／台語／中英夾雜，較慢\n• <b>MOSS</b>：自動分辨說話者\n💡 一般建議用 MOSS，適合多人對話；錄音很小聲時可以試試 FireRed。\n\n點按鈕切換："
    )
    assert tt.switching("breeze-26") == "⏳ 正在切換到 breeze-26…\n第一次使用要下載模型，可能需要幾分鐘。"
    assert tt.switched("breeze-26") == "✅ 已切換到 breeze-26"
    assert tt.already_active("moss") == "ℹ️ 目前已經是 moss"
    assert tt.switch_busy(2) == "⚠️ 還有 2 件在處理或排隊，全部完成後再切換。"
    assert tt.SWITCH_PREEMPTED == "⚠️ 有新音檔進來了，切換已取消；全部完成後再試。"
    assert tt.switch_failed("breeze-26", "moss") == "❌ 切換到 breeze-26 失敗，已改回 moss。"
    assert tt.switch_double_failed("breeze-26", "moss") == (
        "❌ 切換到 breeze-26 失敗，改回 moss 也失敗。\n"
        "目前無法轉錄，請用 /model 重試，或請管理員重新啟動 Bot。"
    )
    assert tt.unknown_model("whisper") == "⚠️ 沒有「whisper」這個模型\n可用：firered / breeze / moss"
    assert "&lt;x&gt;" in tt.unknown_model("<x>")


def test_stop_texts():
    assert tt.STOP_MENU == "⏹️ <b>要停止哪一個？</b>"
    assert tt.stop_button("a<b>.m4a", active=True) == "⏹ a<b>.m4a（轉錄中）"  # 按鈕不解析 HTML
    assert tt.stop_button("b.m4a", active=False) == "⏹ b.m4a（排隊中）"
    assert tt.stop_sent("a.m4a", active=True) == (
        "⏹️ 已送出停止：a.m4a\n轉錄中的檔案會在目前這一段結束後停止。"
    )
    assert tt.stop_sent("b.m4a", active=False) == "⏹️ 已送出停止：b.m4a"
    assert tt.stop_sent_all(3) == "⏹️ 已送出停止：全部 3 件\n轉錄中的檔案會在目前這一段結束後停止。"
    assert tt.NOTHING_TO_STOP == "ℹ️ 目前沒有在處理的檔案。"
    assert tt.STOP_MENU_EXPIRED == "ℹ️ 這個選單已過期，請重新輸入 /stop。"
    assert tt.STOP_MENU_ALL_DONE == "ℹ️ 這個選單上的檔案都已經完成或取消。"
    assert tt.STOP_ENTRY_GONE == "ℹ️ 這個檔案已經完成或不在佇列中。"


def test_status_layout():
    text = tt.render_status(
        engine="moss",
        model_note=None,
        state=tt.status_state("voice.ogg", active=True, step="語音辨識 3／8"),
        waiting=2,
        gpu_text="🖥️ GPU：X",
        ram_text="💾 RAM：R",
    )
    assert text == (
        "📊 <b>目前狀態</b>\n\n🤖 模型：moss\n🔴 轉錄中：voice.ogg（語音辨識 3／8）\n"
        "📚 排隊：2 件\n\n🖥️ GPU：X\n💾 RAM：R"
    )
    assert tt.status_state("v.ogg", active=False) == "🟡 準備中：v.ogg"
    assert tt.status_state(None) == "🟢 閒置中"
    idle = tt.render_status("moss", None, tt.status_state(None), None, "🖥️ GPU：X", "")
    assert "📚" not in idle and not idle.endswith("\n")
    assert "📚 排隊：沒有其他檔案" in tt.render_status("moss", None, "s", 0, "g", "")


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


def test_static_texts_have_no_html_special_chars():
    static = [tt.START_TEXT, tt.HELP_TEXT, *tt.MODEL_BUTTON_LABELS.values()]
    static += [desc for _, desc in tt.BOT_COMMANDS]
    for text in static:
        bare = text.replace("<b>", "").replace("</b>", "")
        assert not any(ch in bare for ch in "<>&"), text
    assert "/model 名稱" in tt.HELP_TEXT


def test_progress_shows_a_received_step_even_if_not_planned():
    lines = _render([("上傳中（5 MB）", 0), ("人聲分離", 4)], plan=tt.progress_plan(False)).splitlines()
    assert lines[-5:] == ["✅ 上傳 5 MB　0:04", "✅ 啟動 GPU", "✅ 轉檔", "⏳ 人聲分離", "▫️ 語音辨識"]


# --- 第 1 輪審查 ---


def test_progress_retry_clears_previous_part_count():
    events = _FULL_EVENTS + [
        ("語音辨識", 100), ("語音辨識 第 3／8 段", 160),
        ("轉檔", 200), ("人聲分離", 204), ("語音辨識", 280),  # 容器崩潰後重跑
    ]
    assert _render(events).splitlines()[-1] == "⏳ 語音辨識"
    assert tt.progress_step_label(events) == "語音辨識"


def test_summary_speed_rounds_before_choosing_format_and_hides_tiny_values():
    assert "（10 倍速）" in tt.render_summary("a", 996, 100, 1, 0, "", "moss")
    assert "⏱️ 處理時間：40 秒" in tt.render_summary("a", 1.5, 40, 1, 0, "", "moss").splitlines()


def test_too_long_rounds_minutes_up_so_length_exceeds_limit():
    assert "長度 4 小時 1 分，上限 4 小時。" in tt.too_long("v.ogg", 14430, 14400)


def test_unknown_model_truncates_long_input():
    text = tt.unknown_model("x" * 4000)
    assert "x" * 30 + "…" in text and len(text) < 100


def test_summary_lists_queue_wait_separately():
    text = tt.render_summary("a", 600, 60, 3000, 2, "繁體中文", "moss", queue_sec=1200)
    assert "⏱️ 處理時間：1 分（10 倍速）" in text.splitlines()
    assert "⏳ 排隊：20 分" in text.splitlines()
    assert "排隊" not in tt.render_summary("a", 600, 60, 3000, 2, "", "moss", queue_sec=9)


def test_too_long_rounds_seconds_up_below_an_hour():
    assert "長度 30 分 1 秒，上限 30 分。" in tt.too_long("v.ogg", 1800.4, 1800)


def test_plain_recognition_event_clears_part_count():
    events = [("語音辨識", 0), ("語音辨識 第 3／8 段", 5), ("語音辨識", 9)]  # 重跑時輪詢漏掉前兩步
    assert _render(events).splitlines()[-1] == "⏳ 語音辨識"
    assert tt.progress_step_label(events) == "語音辨識"
