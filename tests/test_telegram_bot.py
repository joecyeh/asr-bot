import asyncio
import re
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.telegram_bot as tb
import src.telegram_text as tt
from src.config import AppConfig


@pytest.fixture(autouse=True)
def _isolate_shutdown_flag(monkeypatch):
    """關機測試會把全域「關機中」旗標設起；每個測試前重設、結束後還原，避免順序相依。"""
    monkeypatch.setattr(tb, "_shutting_down", False)


@pytest.fixture(autouse=True)
def _no_invalid_html_sent():
    """每個測試結束時確認沒有送出不合法的 Telegram HTML（含被產品程式吞掉例外的路徑）。"""
    _html_violations.clear()
    yield
    assert not _html_violations, _html_violations


def test_resolve_local_file_path_translates_container_prefix(monkeypatch, tmp_path):
    shared = tmp_path / "tgapi"
    (shared / "token" / "documents").mkdir(parents=True)
    f = shared / "token" / "documents" / "file_1.m4a"
    f.write_bytes(b"audio")

    config = AppConfig()
    config.telegram_local_dir = str(shared)
    monkeypatch.setattr(tb, "_config", config)

    got = tb._resolve_local_file_path(
        "/var/lib/telegram-bot-api/token/documents/file_1.m4a"
    )
    assert got == str(f)

    # PTB get_file() 會把主機上不存在的絕對路徑包成完整 URL，也要能解析
    wrapped = (
        "http://localhost:8081/file/bottoken:AAA"
        "//var/lib/telegram-bot-api/token/documents/file_1.m4a"
    )
    assert tb._resolve_local_file_path(wrapped) == str(f)


def test_resolve_local_file_path_raises_when_mapping_broken(monkeypatch, tmp_path):
    """local mode 下映射到的檔案不存在 = 設定錯誤，應明確報錯而非 fallback。"""
    import pytest

    config = AppConfig()
    config.telegram_local_dir = str(tmp_path)
    monkeypatch.setattr(tb, "_config", config)

    with pytest.raises(FileNotFoundError):
        tb._resolve_local_file_path("/var/lib/telegram-bot-api/token/documents/nope.m4a")


def test_resolve_local_file_path_ignores_non_container_paths(monkeypatch, tmp_path):
    config = AppConfig()
    config.telegram_local_dir = str(tmp_path)
    monkeypatch.setattr(tb, "_config", config)

    assert tb._resolve_local_file_path("documents/relative.m4a") is None
    assert tb._resolve_local_file_path("/var/lib/telegram-bot-api-evil/x.m4a") is None
    assert tb._resolve_local_file_path("/etc/passwd") is None
    assert tb._resolve_local_file_path(None) is None


def test_resolve_local_file_path_none_without_local_dir(monkeypatch):
    config = AppConfig()
    monkeypatch.setattr(tb, "_config", config)
    assert tb._resolve_local_file_path("/var/lib/telegram-bot-api/x/y.m4a") is None


def test_cleanup_stale_temp_files(monkeypatch, tmp_path):
    import time

    import src.audio_utils as au

    monkeypatch.setattr(au.tempfile, "gettempdir", lambda: str(tmp_path))

    stale = tmp_path / "tg_audio_old.m4a"
    stale.write_bytes(b"x")
    os.utime(stale, (time.time() - 90000, time.time() - 90000))  # 25hr ago
    fresh = tmp_path / "transcript_new.txt"
    fresh.write_bytes(b"y")
    other = tmp_path / "unrelated.bin"
    other.write_bytes(b"z")

    au.cleanup_stale_temp_files(max_age_hours=24.0)

    assert not stale.exists()
    assert fresh.exists()  # 週期清理不動未超齡檔案（可能正在處理中）
    assert other.exists()


def test_cleanup_stale_temp_files_startup_removes_fresh(monkeypatch, tmp_path):
    """啟動清理（0 小時門檻）：殘檔再新也清——單一實例下必為上一輪殘留。"""
    import src.audio_utils as au

    monkeypatch.setattr(au.tempfile, "gettempdir", lambda: str(tmp_path))

    fresh_file = tmp_path / "vocmix_fresh.wav"
    fresh_file.write_bytes(b"x")
    fresh_dir = tmp_path / "asr_hq_fresh"
    fresh_dir.mkdir()
    (fresh_dir / "audio.wav").write_bytes(b"y")
    other = tmp_path / "unrelated.bin"
    other.write_bytes(b"z")

    au.cleanup_stale_temp_files(max_age_hours=0.0)

    assert not fresh_file.exists()
    assert not fresh_dir.exists()
    assert other.exists()


# =====================================================
# /model 指令
# =====================================================

_HTML_ENTITY = re.compile(r"&(lt|gt|amp|quot|#\d+|#x[0-9a-fA-F]+);")


def _assert_telegram_html(text):
    """bot 預設以 HTML 送出：只允許成對的 <b></b>，其他 < > 與不成實體的 & 會讓 Telegram 整則拒收。"""
    depth = 0
    for tag in re.findall(r"</?b>", text):
        depth += 1 if tag == "<b>" else -1
        assert depth in (0, 1), text  # 不巢狀、不先關後開
    assert depth == 0, text
    bare = text.replace("<b>", "").replace("</b>", "")
    assert "<" not in bare and ">" not in bare, text
    assert "&" not in _HTML_ENTITY.sub("", bare), text


# 假訊息收到的不合法 HTML；進度編輯等路徑會吞掉例外，所以不能只在當下拋錯
_html_violations = []


def _check_telegram_html(text):
    try:
        _assert_telegram_html(text)
    except AssertionError:
        _html_violations.append(text)


class _FakeSentMessage:
    """reply_text 回傳的訊息物件，記錄後續 edit_text 內容。"""

    def __init__(self):
        self.edits = []

    async def edit_text(self, text):
        _check_telegram_html(text)
        self.edits.append(text)
        return self


class _FakeMessage:
    def __init__(self):
        self.replies = []
        self.reply_markups = []
        self.sent = []

    async def reply_text(self, text, reply_markup=None):
        _check_telegram_html(text)
        self.replies.append(text)
        self.reply_markups.append(reply_markup)
        sent = _FakeSentMessage()
        self.sent.append(sent)
        return sent


class _FakeCallbackQuery:
    def __init__(self, data):
        self.data = data
        self.answers = []
        self.edits = []

    async def answer(self, text=None, show_alert=False):
        self.answers.append((text, show_alert))

    async def edit_message_text(self, text, **kwargs):
        _check_telegram_html(text)
        self.edits.append(text)
        return self


def _fake_update(user_id=42):
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id, full_name="Test User"),
        message=_FakeMessage(),
        callback_query=None,
    )


def _fake_callback_update(data, user_id=42):
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id, full_name="Test User"),
        message=None,
        callback_query=_FakeCallbackQuery(data),
    )


def _fake_context(args=None):
    return SimpleNamespace(args=args or [])


class _SpyModel:
    """記錄 close() 呼叫次數的假模型。"""

    def __init__(self):
        self.close_calls = 0

    def close(self):
        self.close_calls += 1


def test_cmd_model_rejects_unauthorized_user(monkeypatch):
    config = AppConfig()
    config.asr_engine = "firered"
    config.telegram_allowed_user_ids = frozenset({1})
    old_model = object()
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", old_model)

    update = _fake_update(user_id=999)
    asyncio.run(tb.cmd_model(update, _fake_context(["breeze"])))

    assert "🚫" in update.message.replies[0]
    assert config.asr_engine == "firered"  # 未切換
    assert tb._model is old_model  # 模型未被卸載


def test_cmd_model_without_args_shows_keyboard(monkeypatch):
    config = AppConfig()
    config.asr_engine = "firered"
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", object())

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context([])))

    reply = update.message.replies[0]
    assert "目前使用：firered" in reply

    markup = update.message.reply_markups[0]
    assert markup is not None
    callback_data = [
        btn.callback_data for row in markup.inline_keyboard for btn in row
    ]
    assert callback_data == ["model:firered", "model:breeze", "model:modal"]


def test_cmd_model_rejects_unknown_model(monkeypatch):
    config = AppConfig()
    config.asr_engine = "firered"
    old_model = object()
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", old_model)

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context(["whisper"])))

    assert "沒有「whisper」這個模型" in update.message.replies[0]
    assert config.asr_engine == "firered"
    assert tb._model is old_model


def test_cmd_model_noop_when_already_active(monkeypatch):
    config = AppConfig()
    config.asr_engine = "firered"
    old_model = object()
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", old_model)

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context(["firered"])))

    assert "目前已經是" in update.message.replies[0]
    assert tb._model is old_model


def test_cmd_model_switches_model_and_closes_old(monkeypatch):
    """切換須：先 close() 舊模型（收 sidecar／釋放 VRAM）→ 載入新模型。"""
    config = AppConfig()
    config.asr_engine = "firered"
    old_model = _SpyModel()
    new_model = object()
    load_calls = []

    def fake_load_model(cfg):
        load_calls.append(cfg.asr_engine)
        return new_model

    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", old_model)
    monkeypatch.setattr(tb, "_model_released_for_idle", True)
    monkeypatch.setattr(tb, "load_model", fake_load_model)

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context(["breeze"])))

    assert old_model.close_calls == 1
    assert load_calls == ["breeze"]
    assert config.asr_engine == "breeze"
    assert tb._model is new_model
    # 新模型剛載好，閒置釋放旗標必須歸零，否則下一輪 idle 檢查會誤判
    assert tb._model_released_for_idle is False
    assert any("✅" in e for e in update.message.sent[0].edits)


def test_cmd_model_rolls_back_on_load_failure(monkeypatch):
    config = AppConfig()
    config.asr_engine = "firered"
    rollback_model = object()
    load_calls = []

    def fake_load_model(cfg):
        load_calls.append(cfg.asr_engine)
        if cfg.asr_engine == "breeze":
            raise RuntimeError("模擬載入失敗")
        return rollback_model

    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", _SpyModel())
    monkeypatch.setattr(tb, "load_model", fake_load_model)

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context(["breeze"])))

    assert load_calls == ["breeze", "firered"]
    assert config.asr_engine == "firered"  # 已還原
    assert tb._model is rollback_model
    edits = update.message.sent[0].edits
    assert any("❌" in e and "已改回" in e for e in edits)


def test_cmd_model_close_failure_does_not_block_switch(monkeypatch):
    """舊模型 close() 拋例外不得中斷切換（目標是換上新模型）。"""
    config = AppConfig()
    config.asr_engine = "firered"
    new_model = object()

    class _BrokenModel:
        def close(self):
            raise RuntimeError("sidecar 收屍失敗")

    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", _BrokenModel())
    monkeypatch.setattr(tb, "load_model", lambda cfg: new_model)

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context(["breeze"])))

    assert config.asr_engine == "breeze"
    assert tb._model is new_model
    assert any("✅" in e for e in update.message.sent[0].edits)


def test_cmd_model_rejected_while_transcribing(monkeypatch):
    """有音檔處理中／排隊中時拒絕切換：切換會默默排隊等鎖且改變佇列檔案的引擎。"""
    config = AppConfig()
    config.asr_engine = "breeze"
    old_model = object()
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", old_model)
    monkeypatch.setattr(tb, "_processing_audio_count", 2)
    monkeypatch.setattr(
        tb, "load_model",
        lambda cfg: (_ for _ in ()).throw(AssertionError("不應嘗試載入")),
    )

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context(["firered"])))

    assert "在處理或排隊" in update.message.replies[0]
    assert config.asr_engine == "breeze"  # 未切換
    assert tb._model is old_model  # 模型未被卸載


def test_switch_model_cancels_if_audio_arrives_before_lock(monkeypatch):
    """busy 檢查通過後、取得鎖前有音檔進入（TOCTOU）：鎖內重查要取消切換。"""
    config = AppConfig()
    config.asr_engine = "breeze"
    old_model = object()
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", old_model)
    monkeypatch.setattr(tb, "_processing_audio_count", 1)  # 模擬搶先進入的音檔
    monkeypatch.setattr(
        tb, "load_model",
        lambda cfg: (_ for _ in ()).throw(AssertionError("不應嘗試載入")),
    )
    edits = []

    async def edit(text):
        edits.append(text)

    asyncio.run(tb._switch_model("firered", edit))

    assert any("切換已取消" in e for e in edits)
    assert config.asr_engine == "breeze"
    assert tb._model is old_model


def test_switch_model_rollback_restores_idle_flags(monkeypatch):
    """回退成功也要重設閒置釋放狀態機，否則 idle loop 從此失效。"""
    config = AppConfig()
    config.asr_engine = "firered"
    rollback_model = object()

    def fake_load_model(cfg):
        if cfg.asr_engine == "breeze":
            raise RuntimeError("模擬載入失敗")
        return rollback_model

    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", object())
    monkeypatch.setattr(tb, "_model_released_for_idle", True)
    monkeypatch.setattr(tb, "load_model", fake_load_model)
    edits = []

    async def edit(text):
        edits.append(text)

    asyncio.run(tb._switch_model("breeze", edit))

    assert tb._model is rollback_model
    assert tb._model_released_for_idle is False
    assert any("已改回" in e for e in edits)


def test_switch_model_rollback_edit_failure_not_misreported(monkeypatch):
    """回退成功但 Telegram edit 失敗：不得誤報「回退也失敗」，模型狀態要正確。"""
    config = AppConfig()
    config.asr_engine = "firered"
    rollback_model = object()

    def fake_load_model(cfg):
        if cfg.asr_engine == "breeze":
            raise RuntimeError("模擬載入失敗")
        return rollback_model

    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", object())
    monkeypatch.setattr(tb, "load_model", fake_load_model)

    async def edit(text):
        raise RuntimeError("Telegram 暫時異常")

    asyncio.run(tb._switch_model("breeze", edit))  # 不得拋例外

    assert tb._model is rollback_model  # 回退確實成功
    assert config.asr_engine == "firered"


def test_cmd_model_reloads_current_engine_when_model_missing(monkeypatch):
    """雙重失敗後 _model=None：/model <目前引擎> 應觸發重載而非回「已是」。"""
    config = AppConfig()
    config.asr_engine = "firered"
    reloaded = object()
    load_calls = []

    def fake_load_model(cfg):
        load_calls.append(cfg.asr_engine)
        return reloaded

    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", None)
    monkeypatch.setattr(tb, "load_model", fake_load_model)

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context(["firered"])))

    assert load_calls == ["firered"]
    assert tb._model is reloaded


def test_process_audio_queues_during_switch_and_reports_missing_model(monkeypatch, tmp_path):
    """切換期間（_model=None）上傳不得被「系統尚未就緒」退件；
    進入席位後模型仍為 None（雙重失敗）才明確告知。"""
    from src.transcriber import TranscriptResult

    class _File:
        file_path = None

        async def download_to_drive(self, path):
            with open(path, "wb") as f:
                f.write(b"audio")

    class _Bot:
        async def get_file(self, file_id, **kwargs):
            return _File()

    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    async def scenario():
        monkeypatch.setattr(tb, "_model", None)  # 切換失敗後的狀態
        monkeypatch.setattr(tb, "_config", AppConfig())
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_queue_notice_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_processing_audio_count", 0)
        monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)
        monkeypatch.setattr(tb, "_probe_duration_sec", lambda path: 5.0)

        update = SimpleNamespace(
            message=_FakeMessage(),
            effective_user=SimpleNamespace(id=42),
        )
        context = SimpleNamespace(bot=_Bot())
        await tb._process_audio(
            update, context, file_id="f", file_name="a.m4a", file_size=5
        )

        # 不是「系統尚未就緒」退件，而是入列後在席位內明確回報
        assert all("還在啟動" not in r for r in update.message.replies)
        assert update.message.sent[0].edits[-1] == tt.MODEL_UNAVAILABLE
        assert not tb._transcription_queue  # 佇列有清乾淨

    asyncio.run(scenario())


def test_model_callback_rejected_while_queue_nonempty(monkeypatch):
    config = AppConfig()
    config.asr_engine = "breeze"
    old_model = object()
    queue = tb.deque([tb._QueuedTranscription(display_name="a.m4a")])
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", old_model)
    monkeypatch.setattr(tb, "_transcription_queue", queue)

    update = _fake_callback_update("model:firered")
    asyncio.run(tb.handle_model_callback(update, _fake_context()))

    assert any("在處理或排隊" in e for e in update.callback_query.edits)
    assert config.asr_engine == "breeze"
    assert tb._model is old_model


# =====================================================
# /stop 指令
# =====================================================

def test_cmd_stop_without_jobs_reports_idle(monkeypatch):
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque())

    update = _fake_update()
    asyncio.run(tb.cmd_stop(update, _fake_context([])))

    assert update.message.replies[0] == tt.NOTHING_TO_STOP


def test_cmd_stop_shows_keyboard_with_states(monkeypatch):
    """按鈕逐件列出：隊首轉錄中、其餘排隊中，多件時多一顆全部停止。"""
    e1 = tb._QueuedTranscription(display_name="a.m4a")
    e2 = tb._QueuedTranscription(display_name="b.m4a")
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([e1, e2]))
    monkeypatch.setattr(tb, "_active_transcription_name", "a.m4a")

    update = _fake_update()
    asyncio.run(tb.cmd_stop(update, _fake_context([])))

    markup = update.message.reply_markups[0]
    labels = [btn.text for row in markup.inline_keyboard for btn in row]
    data = [btn.callback_data for row in markup.inline_keyboard for btn in row]
    assert labels[0] == "⏹ a.m4a（轉錄中）"
    assert labels[1] == "⏹ b.m4a（排隊中）"
    assert labels[2] == "⏹ 全部停止"
    n = tb._STOP_MENU_NONCE
    assert data == [
        f"stop:{n}:{e1.seq}", f"stop:{n}:{e2.seq}", f"stop:{n}:all:{e2.seq}"
    ]


def test_stop_callback_cancels_single_entry(monkeypatch):
    e1 = tb._QueuedTranscription(display_name="a.m4a")
    e2 = tb._QueuedTranscription(display_name="b.m4a")
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([e1, e2]))
    monkeypatch.setattr(tb, "_active_transcription_name", None)

    update = _fake_callback_update(f"stop:{tb._STOP_MENU_NONCE}:{e2.seq}")
    asyncio.run(tb.handle_stop_callback(update, _fake_context()))

    assert e2.cancel_event.is_set()
    assert not e1.cancel_event.is_set()
    assert any("已送出停止：b.m4a" in e for e in update.callback_query.edits)


def test_cmd_stop_all_cancels_everything(monkeypatch):
    entries = [
        tb._QueuedTranscription(display_name=f"{i}.m4a") for i in range(3)
    ]
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque(entries))

    update = _fake_update()
    asyncio.run(tb.cmd_stop(update, _fake_context(["all"])))

    assert all(e.cancel_event.is_set() for e in entries)
    assert "全部 3 件" in update.message.replies[0]


def test_stop_callback_rejects_unauthorized_user(monkeypatch):
    config = AppConfig()
    config.telegram_allowed_user_ids = frozenset({1})
    entry = tb._QueuedTranscription(display_name="a.m4a")
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([entry]))

    update = _fake_callback_update(
        f"stop:{tb._STOP_MENU_NONCE}:{entry.seq}", user_id=999
    )
    asyncio.run(tb.handle_stop_callback(update, _fake_context()))

    text, show_alert = update.callback_query.answers[0]
    assert "🚫" in text
    assert show_alert is True
    assert not entry.cancel_event.is_set()


def test_stop_callback_stale_nonce_rejected(monkeypatch):
    """重啟前殘留的舊按鈕（nonce 不符）：不得操作，提示重新 /stop。"""
    entry = tb._QueuedTranscription(display_name="a.m4a")
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([entry]))

    update = _fake_callback_update(f"stop:deadbeef:{entry.seq}")
    asyncio.run(tb.handle_stop_callback(update, _fake_context()))

    assert not entry.cancel_event.is_set()
    assert any("已過期" in e for e in update.callback_query.edits)


def test_stop_callback_all_respects_menu_generation(monkeypatch):
    """舊選單的「全部停止」只取消選單產生當下的工作，不誤殺後續入列的。"""
    e1 = tb._QueuedTranscription(display_name="a.m4a")
    e2 = tb._QueuedTranscription(display_name="b.m4a")
    e3 = tb._QueuedTranscription(display_name="later.m4a")  # 選單之後才入列
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([e1, e2, e3]))

    # 模擬選單在只有 e1、e2 時產生（max_seq = e2.seq）
    update = _fake_callback_update(f"stop:{tb._STOP_MENU_NONCE}:all:{e2.seq}")
    asyncio.run(tb.handle_stop_callback(update, _fake_context()))

    assert e1.cancel_event.is_set()
    assert e2.cancel_event.is_set()
    assert not e3.cancel_event.is_set()
    assert any("全部 2 件" in e for e in update.callback_query.edits)


def test_process_audio_cancel_during_last_segment_discards_result(
    monkeypatch, tmp_path
):
    """最後一段推論中按 /stop：worker 沒有下一個檢查點會正常跑完，
    結果發布前的最終檢查必須攔下，不得回傳逐字稿。"""
    from src.transcriber import TranscriptResult

    class _File:
        file_path = None

        async def download_to_drive(self, path):
            with open(path, "wb") as f:
                f.write(b"audio")

    class _Bot:
        async def get_file(self, file_id, **kwargs):
            return _File()

    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    def fake_transcribe(model, path, config, cancel_event=None):
        # 模擬最後一段轉錄期間使用者按 /stop：event 設起但轉錄已完成
        cancel_event.set()
        return TranscriptResult(text="不該被回傳的逐字稿", language="zh")

    async def scenario():
        monkeypatch.setattr(tb, "_model", object())
        monkeypatch.setattr(tb, "_config", AppConfig())
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_queue_notice_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_processing_audio_count", 0)
        monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)
        monkeypatch.setattr(tb, "_probe_duration_sec", lambda path: 5.0)
        monkeypatch.setattr(tb, "transcribe_file", fake_transcribe)

        update = SimpleNamespace(
            message=_FakeMessage(),
            effective_user=SimpleNamespace(id=42),
        )
        context = SimpleNamespace(bot=_Bot())
        await tb._process_audio(
            update, context, file_id="f", file_name="a.m4a", file_size=5
        )

        assert any("已取消" in e for e in update.message.sent[0].edits)
        # _FakeMessage 沒有 reply_document：若誤走回傳路徑會直接 AttributeError
        assert all(
            "轉錄完成" not in e for e in update.message.sent[0].edits
        )

    asyncio.run(scenario())


def test_process_audio_cancelled_during_download_skips_transcription(
    monkeypatch, tmp_path
):
    """下載期間被 /stop：不得進轉錄席位，回報「已取消」。"""

    class _File:
        file_path = None

        async def download_to_drive(self, path):
            with open(path, "wb") as f:
                f.write(b"audio")
            # 模擬下載期間使用者按下 /stop（entry 已在佇列中）
            tb._transcription_queue[0].cancel_event.set()

    class _Bot:
        async def get_file(self, file_id, **kwargs):
            return _File()

    async def scenario():
        monkeypatch.setattr(tb, "_model", object())
        monkeypatch.setattr(tb, "_config", AppConfig())
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_queue_notice_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_processing_audio_count", 0)
        monkeypatch.setattr(tb, "_probe_duration_sec", lambda path: 5.0)
        monkeypatch.setattr(
            tb, "transcribe_file",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("不應轉錄")),
        )

        update = SimpleNamespace(
            message=_FakeMessage(),
            effective_user=SimpleNamespace(id=42),
        )
        context = SimpleNamespace(bot=_Bot())
        await tb._process_audio(
            update, context, file_id="f", file_name="a.m4a", file_size=5
        )

        assert any("已取消" in e for e in update.message.sent[0].edits)
        assert not tb._transcription_queue

    asyncio.run(scenario())


# =====================================================
# /model inline keyboard callback
# =====================================================

def test_model_callback_rejects_unauthorized_user(monkeypatch):
    config = AppConfig()
    config.asr_engine = "firered"
    config.telegram_allowed_user_ids = frozenset({1})
    old_model = object()
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", old_model)

    update = _fake_callback_update("model:breeze", user_id=999)
    asyncio.run(tb.handle_model_callback(update, _fake_context()))

    text, show_alert = update.callback_query.answers[0]
    assert "🚫" in text
    assert show_alert is True
    assert config.asr_engine == "firered"
    assert tb._model is old_model
    assert update.callback_query.edits == []  # 未進入切換流程


def test_model_callback_switches_model(monkeypatch):
    config = AppConfig()
    config.asr_engine = "firered"
    new_model = object()

    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", _SpyModel())
    monkeypatch.setattr(tb, "load_model", lambda cfg: new_model)

    update = _fake_callback_update("model:breeze")
    asyncio.run(tb.handle_model_callback(update, _fake_context()))

    assert config.asr_engine == "breeze"
    assert tb._model is new_model
    edits = update.callback_query.edits
    assert any("⏳" in e for e in edits)  # 先顯示切換中
    assert any("✅" in e for e in edits)  # 完成後更新結果


def test_model_callback_rejects_unknown_model(monkeypatch):
    config = AppConfig()
    config.asr_engine = "firered"
    old_model = object()
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", old_model)

    update = _fake_callback_update("model:whisper")
    asyncio.run(tb.handle_model_callback(update, _fake_context()))

    assert any("沒有「whisper」這個模型" in e for e in update.callback_query.edits)
    assert config.asr_engine == "firered"
    assert tb._model is old_model


def test_model_callback_noop_when_already_active(monkeypatch):
    config = AppConfig()
    config.asr_engine = "firered"
    old_model = object()
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", old_model)

    update = _fake_callback_update("model:firered")
    asyncio.run(tb.handle_model_callback(update, _fake_context()))

    assert any("目前已經是" in e for e in update.callback_query.edits)
    assert tb._model is old_model


def test_display_file_name_strips_paths_controls_and_truncates():
    assert tb._display_file_name(r"C:\audio\meeting.m4a") == "meeting.m4a"
    assert tb._display_file_name("folder/a\n  b.mp3") == "a b.mp3"
    assert tb._display_file_name(None) == "voice.ogg"
    assert tb._display_file_name("x" * 121).endswith("...")
    assert len(tb._display_file_name("x" * 121)) == 120


def test_queue_notices_are_sent_in_fifo_position_order(monkeypatch):
    """第一則 Telegram API 回覆很慢時，後面的 2/3 也不得搶先顯示。"""

    async def scenario():
        monkeypatch.setattr(tb, "_queue_notice_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())

        entries = [
            tb._enqueue_transcription(name)[0]
            for name in ("A.m4a", "B.m4a", "C.m4a")
        ]
        calls = []
        texts = {}
        first_started = asyncio.Event()
        release_first = asyncio.Event()

        class _Message:
            def __init__(self, name):
                self.name = name

            async def reply_text(self, text):
                calls.append(self.name)
                texts[self.name] = text
                if self.name == "A":
                    first_started.set()
                    await release_first.wait()
                return SimpleNamespace(edit_text=None)

        updates = [
            SimpleNamespace(message=_Message(name))
            for name in ("A", "B", "C")
        ]

        first = asyncio.create_task(tb._send_queue_notice(updates[0], entries[0]))
        await first_started.wait()
        second = asyncio.create_task(tb._send_queue_notice(updates[1], entries[1]))
        third = asyncio.create_task(tb._send_queue_notice(updates[2], entries[2]))
        await asyncio.sleep(0)
        assert calls == ["A"]

        release_first.set()
        await asyncio.gather(first, second, third)
        assert calls == ["A", "B", "C"]
        assert texts["A"] == "📥 <b>接收中</b>　A.m4a\n正在下載並檢查檔案…"
        assert "前面還有 1 件" in texts["B"]
        assert "前面還有 2 件" in texts["C"]

    asyncio.run(scenario())


def test_transcription_queue_uses_receive_order_not_ready_order(monkeypatch):
    """B/C 即使比 A 先完成下載，也必須按收到 update 的 A/B/C 順序轉錄。"""

    class _StatusMessage:
        def __init__(self):
            self.edits = []

        async def edit_text(self, text):
            self.edits.append(text)

    async def scenario():
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_active_transcription_name", None)

        entries = []
        ahead_values = []
        for name in ("A.m4a", "B.m4a", "C.m4a"):
            entry, ahead = tb._enqueue_transcription(name)
            entries.append(entry)
            ahead_values.append(ahead)
        assert ahead_values == [0, 1, 2]
        assert entries[0].turn.is_set()
        assert not entries[1].turn.is_set()
        assert not entries[2].turn.is_set()

        order = []
        messages = [_StatusMessage() for _ in range(3)]
        entered = [asyncio.Event() for _ in range(3)]
        release = [asyncio.Event() for _ in range(3)]

        async def run_one(index):
            status = tb._TranscriptionStatus(messages[index], "ABC"[index] + ".m4a")
            async with tb._transcription_slot(status, entries[index]):
                order.append(index)
                entered[index].set()
                await release[index].wait()

        # 模擬 B/C 小檔先下載好、先抵達 slot。
        tasks = [
            asyncio.create_task(run_one(1)),
            asyncio.create_task(run_one(2)),
        ]
        await asyncio.sleep(0)
        assert not entered[1].is_set()
        assert not entered[2].is_set()

        tasks.append(asyncio.create_task(run_one(0)))
        await entered[0].wait()
        assert tb._active_transcription_name == "A.m4a"
        assert messages[0].edits == [tt.render_local_progress("A.m4a", None)]

        release[0].set()
        await entered[1].wait()
        assert tb._active_transcription_name == "B.m4a"
        assert messages[1].edits == [tt.render_local_progress("B.m4a", None)]

        release[1].set()
        await entered[2].wait()
        assert tb._active_transcription_name == "C.m4a"
        assert messages[2].edits == [tt.render_local_progress("C.m4a", None)]

        release[2].set()
        await asyncio.gather(*tasks)
        assert order == [0, 1, 2]
        assert not tb._transcription_queue
        assert tb._active_transcription_name is None
        assert not tb._transcribe_lock.locked()

    asyncio.run(scenario())


def test_transcription_slot_notice_failure_still_processes_audio(monkeypatch):
    """轉錄狀態 edit 失敗是非核心 UI 錯誤，不得丟棄已下載的音檔。"""

    class _StatusMessage:
        async def edit_text(self, text):
            raise RuntimeError("telegram unavailable")

    async def scenario():
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_active_transcription_name", None)
        entry, _ = tb._enqueue_transcription("meeting.m4a")

        entered = False
        async with tb._transcription_slot(
            tb._TranscriptionStatus(_StatusMessage(), "meeting.m4a"), entry
        ):
            entered = True
            assert tb._transcribe_lock.locked()

        assert entered
        assert not tb._transcription_queue
        assert tb._active_transcription_name is None
        assert not tb._transcribe_lock.locked()

    asyncio.run(scenario())


def test_failed_head_before_transcription_wakes_next_entry(monkeypatch):
    """下載/格式檢查失敗的隊首移除後，後一件不可永久卡住。"""
    async def scenario():
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_active_transcription_name", None)
        first, _ = tb._enqueue_transcription("bad.m4a")
        second, _ = tb._enqueue_transcription("good.m4a")
        assert not second.turn.is_set()

        tb._finish_queue_entry(first)
        assert second.turn.is_set()
        assert list(tb._transcription_queue) == [second]

    asyncio.run(scenario())


def test_transcription_slot_cancelled_while_waiting_removes_entry(monkeypatch):
    """等待 FIFO 輪次時取消 handler，必須移除自己且不可阻塞後續。"""

    class _StatusMessage:
        async def edit_text(self, text):
            pass

    async def scenario():
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_active_transcription_name", None)
        first, _ = tb._enqueue_transcription("first.m4a")
        second, _ = tb._enqueue_transcription("second.m4a")

        async def queued_job():
            async with tb._transcription_slot(
                tb._TranscriptionStatus(_StatusMessage(), "second.m4a"), second
            ):
                raise AssertionError("取消後不得進入轉錄")

        task = asyncio.create_task(queued_job())
        await asyncio.sleep(0)
        task.cancel()
        import pytest

        with pytest.raises(asyncio.CancelledError):
            await task
        assert list(tb._transcription_queue) == [first]
        tb._finish_queue_entry(first)
        assert not tb._transcription_queue
        assert not tb._transcribe_lock.locked()

    asyncio.run(scenario())


def test_process_audio_splits_processing_time_from_queue_wait(monkeypatch):
    """處理時間從輪到這一件算；排隊只算檔案備妥後等轉錄鎖的時間，下載不算排隊。"""
    from src.transcriber import TranscriptResult

    class _File:
        file_path = None

        async def download_to_drive(self, path):
            with open(path, "wb") as f:
                f.write(b"audio")

    class _Bot:
        # **kwargs：生產碼會帶 read_timeout 等 PTB 參數，假物件要照單全收
        async def get_file(self, file_id, **kwargs):
            # 大檔下載逾時修正的回歸防護：拿掉 read_timeout 這個測試要爆
            assert kwargs.get("read_timeout") == 180
            return _File()

    class _Message:
        def __init__(self):
            self.sent = _FakeSentMessage()
            self.documents = []
            self.replies = []

        async def reply_text(self, text, **kwargs):
            self.replies.append(text)
            return self.sent

        async def reply_document(self, document, filename, caption):
            _check_telegram_html(caption)
            document.read()
            self.documents.append(filename)

    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    async def scenario():
        clock = [100.0]
        monkeypatch.setattr(tb, "monotonic", lambda: clock[0])
        monkeypatch.setattr(tb, "_model", object())
        monkeypatch.setattr(tb, "_config", AppConfig())
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_queue_notice_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_active_transcription_name", None)
        monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)
        monkeypatch.setattr(tb, "_probe_duration_sec", lambda path: 12.0)
        monkeypatch.setattr(
            tb,
            "transcribe_file",
            # 順帶模擬引擎全域值在轉錄之後被改掉：完成訊息要標「席位內快照」
            lambda *args: (
                clock.__setitem__(0, 225.4)
                or setattr(tb._config, "asr_engine", "breeze")
                or TranscriptResult(
                    text="逐字稿",
                    language="zh",
                    formatted_text="[Speaker 1] [00:00 - 00:05]  逐字稿",
                )
            ),
        )

        original_download = _File.download_to_drive
        downloaded = asyncio.Event()

        async def download_then_advance(self, path):
            await original_download(self, path)
            clock[0] = 150.0
            downloaded.set()

        monkeypatch.setattr(_File, "download_to_drive", download_then_advance)

        update = SimpleNamespace(
            message=_Message(),
            effective_user=SimpleNamespace(id=42),
        )
        context = SimpleNamespace(bot=_Bot())
        first_entry, _ = tb._enqueue_transcription("first.m4a")
        await tb._transcribe_lock.acquire()  # 模擬 first_entry 正在轉錄
        process_task = asyncio.create_task(
            tb._process_audio(
                update,
                context,
                file_id="file-id",
                file_name="meeting.m4a",
                file_size=5,
            )
        )
        # 等下載完成（帶真實 timeout：介面不符等回歸會讓下載永遠不發生，
        # 這裡要明確失敗而非 100% CPU 永久空轉）
        await asyncio.wait_for(downloaded.wait(), timeout=5)

        assert "前面還有 1 件" in update.message.replies[0]
        clock[0] = 200.0  # 排隊等待 50 秒後才輪到
        tb._transcribe_lock.release()
        tb._finish_queue_entry(first_entry)
        await process_task

        assert update.message.documents == ["meeting_逐字稿.txt"]
        assert update.message.sent.edits[0] == tt.render_local_progress("meeting.m4a", 12.0)
        # 處理時間從輪到它開始算（200 → 225.4）；排隊只算下載完到輪到（150 → 200），下載 100 → 150 不算
        assert "⏱️ 處理時間：25 秒（0.5 倍速）" in update.message.sent.edits[-1]
        assert "⏳ 排隊：50 秒" in update.message.sent.edits[-1]
        # 引擎標註用席位內快照（firered），不受轉錄後的全域值（breeze）影響
        assert "🤖 模型：firered" in update.message.sent.edits[-1]
        # 字數只算辨識文字，不含時間戳／語者標籤
        assert "📝 字數：3 字" in update.message.sent.edits[-1]
        assert not tb._transcription_queue

    asyncio.run(scenario())


def test_cancelled_handler_keeps_gpu_slot_until_worker_finishes(monkeypatch):
    """to_thread 無法被取消；handler 即使重複取消也要等 worker 結束才交棒。"""
    from src.transcriber import TranscriptResult

    class _StatusMessage:
        async def edit_text(self, text):
            pass

    async def scenario():
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_active_transcription_name", None)
        monkeypatch.setattr(tb, "_model", object())
        monkeypatch.setattr(tb, "_config", AppConfig())

        worker_started = asyncio.Event()
        release_worker = asyncio.Event()
        worker_finished = asyncio.Event()
        second_entered = asyncio.Event()
        order = []

        async def blocking_to_thread(func, *args, **kwargs):
            worker_started.set()
            await release_worker.wait()
            order.append("worker-finished")
            worker_finished.set()
            return TranscriptResult(text="done")

        monkeypatch.setattr(tb.asyncio, "to_thread", blocking_to_thread)

        first_entry, _ = tb._enqueue_transcription("first.m4a")

        async def first_job():
            async with tb._transcription_slot(
                tb._TranscriptionStatus(_StatusMessage(), "first.m4a"), first_entry
            ):
                await tb._run_transcription_worker("first.m4a")

        second_entry = None

        async def second_job():
            async with tb._transcription_slot(
                tb._TranscriptionStatus(_StatusMessage(), "second.m4a"), second_entry
            ):
                order.append("second-entered")
                second_entered.set()

        first = asyncio.create_task(first_job())
        await worker_started.wait()
        first.cancel()
        await asyncio.sleep(0)
        first.cancel()  # 模擬 shutdown 的重複 cancellation

        second_entry, _ = tb._enqueue_transcription("second.m4a")
        second = asyncio.create_task(second_job())
        await asyncio.sleep(0)
        assert not first.done()
        assert not second_entered.is_set()
        assert tb._transcribe_lock.locked()

        release_worker.set()
        import pytest

        with pytest.raises(asyncio.CancelledError):
            await first
        await second

        assert worker_finished.is_set()
        assert order == ["worker-finished", "second-entered"]
        assert not tb._transcription_queue
        assert tb._active_transcription_name is None
        assert not tb._transcribe_lock.locked()

    asyncio.run(scenario())


def test_transcription_worker_error_propagates_without_leaking_task(monkeypatch):
    """未取消時 worker 的原始錯誤要正常傳出，不能被 shield 吞掉。"""
    import pytest

    async def failing_to_thread(func, *args, **kwargs):
        raise RuntimeError("model failed")

    async def scenario():
        monkeypatch.setattr(tb.asyncio, "to_thread", failing_to_thread)
        with pytest.raises(RuntimeError, match="model failed"):
            await tb._run_transcription_worker("broken.m4a")

    asyncio.run(scenario())


def test_cancelled_handler_logs_late_worker_error(monkeypatch):
    """handler 取消後 worker 才失敗時，仍要留下模型錯誤供診斷。"""
    import pytest

    class _Logger:
        def __init__(self):
            self.errors = []

        def error(self, message, **kwargs):
            self.errors.append((message, kwargs))

    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()
        logger = _Logger()

        async def late_failure(func, *args, **kwargs):
            started.set()
            await release.wait()
            raise RuntimeError("late model failure")

        monkeypatch.setattr(tb.asyncio, "to_thread", late_failure)
        monkeypatch.setattr(tb, "_get_logger", lambda: logger)

        task = asyncio.create_task(tb._run_transcription_worker("broken.m4a"))
        await started.wait()
        task.cancel()
        release.set()

        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(logger.errors) == 1
        assert "背景轉錄仍以錯誤結束" in logger.errors[0][0]
        assert logger.errors[0][1]["exc_info"] is True

    asyncio.run(scenario())


def test_probe_duration_parses_ffprobe_output(monkeypatch):
    def fake_run(*args, **kwargs):
        return SimpleNamespace(stdout="12.345\n", returncode=0)

    monkeypatch.setattr(tb.subprocess, "run", fake_run)
    assert tb._probe_duration_sec("dummy.wav") == 12.345


def test_probe_duration_returns_none_on_error(monkeypatch):
    def fake_run(*args, **kwargs):
        raise FileNotFoundError("no ffprobe")

    monkeypatch.setattr(tb.subprocess, "run", fake_run)
    assert tb._probe_duration_sec("dummy.wav") is None


def test_probe_duration_returns_none_on_garbage_output(monkeypatch):
    def fake_run(*args, **kwargs):
        return SimpleNamespace(stdout="", returncode=1)

    monkeypatch.setattr(tb.subprocess, "run", fake_run)
    assert tb._probe_duration_sec("dummy.wav") is None


def test_gpu_status_text_parses_nvidia_smi(monkeypatch):
    class FakeProc:
        returncode = 0
        stdout = "NVIDIA GeForce RTX 4060, 3700, 8188, 42, 55\n"

    monkeypatch.setattr(tb.subprocess, "run", lambda *a, **k: FakeProc())
    text = tb._gpu_status_text()
    assert "RTX 4060" in text
    assert "3.6 / 8.0 GB" in text
    assert "42%" in text
    assert "55°C" in text


def test_gpu_status_text_handles_missing_nvidia_smi(monkeypatch):
    def raise_fnf(*a, **k):
        raise FileNotFoundError

    monkeypatch.setattr(tb.subprocess, "run", raise_fnf)
    assert "找不到 nvidia-smi" in tb._gpu_status_text()


def test_cmd_status_shows_active_file_and_waiting_count(monkeypatch):
    """轉錄中要顯示目前檔名，並只把其餘 entry 算成等待件數。"""

    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    async def scenario():
        queue = tb.deque()
        for name in ("active.m4a", "next.mp3", "last.wav"):
            queue.append(tb._QueuedTranscription(name))

        monkeypatch.setattr(tb, "_config", AppConfig())
        monkeypatch.setattr(tb, "_transcription_queue", queue)
        monkeypatch.setattr(tb, "_active_transcription_name", "active.m4a")
        monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)
        monkeypatch.setattr(tb, "_gpu_status_text", lambda: "GPU OK")
        monkeypatch.setattr(tb, "_ram_status_text", lambda: "RAM OK")

        update = _fake_update()
        await tb.cmd_status(update, None)
        text = update.message.replies[-1]
        assert "🔴 轉錄中" in text
        assert "🔴 轉錄中：active.m4a" in text
        assert "📚 排隊：2 件" in text
        assert "GPU OK" in text
        assert "RAM OK" in text

    asyncio.run(scenario())


def test_cmd_status_shows_head_file_during_download(monkeypatch):
    """隊首尚在下載/檢查時要顯示準備中的檔名，而不是誤報閒置。"""

    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    async def scenario():
        queue = tb.deque(
            [
                tb._QueuedTranscription("downloading.m4a"),
                tb._QueuedTranscription("queued.mp3"),
            ]
        )
        monkeypatch.setattr(tb, "_config", AppConfig())
        monkeypatch.setattr(tb, "_transcription_queue", queue)
        monkeypatch.setattr(tb, "_active_transcription_name", None)
        monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)
        monkeypatch.setattr(tb, "_gpu_status_text", lambda: "GPU OK")
        monkeypatch.setattr(tb, "_ram_status_text", lambda: "")

        update = _fake_update()
        await tb.cmd_status(update, None)
        text = update.message.replies[-1]
        assert "🟡 準備中" in text
        assert "🟡 準備中：downloading.m4a" in text
        assert "📚 排隊：1 件" in text

    asyncio.run(scenario())


def test_idle_release_closes_model_only_while_holding_transcription_lock(monkeypatch):
    """逾時且完全無工作時才關 sidecar，close 全程必須受 GPU lock 保護。"""

    class _Model:
        def __init__(self):
            self.close_calls = 0

        def close(self):
            assert tb._transcribe_lock.locked()
            self.close_calls += 1

    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    async def scenario():
        model = _Model()
        monkeypatch.setattr(
            tb, "_config", AppConfig(firered_idle_timeout_sec=1200.0)
        )
        monkeypatch.setattr(tb, "_model", model)
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_processing_audio_count", 0)
        monkeypatch.setattr(tb, "_last_audio_activity_at", 100.0)
        monkeypatch.setattr(tb, "_model_released_for_idle", False)
        monkeypatch.setattr(tb, "monotonic", lambda: 1301.0)
        monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)

        assert await tb._release_model_if_idle()
        assert model.close_calls == 1
        assert tb._model_released_for_idle
        assert not tb._transcribe_lock.locked()

        # 已釋放後不可每次巡檢都重複 close。
        assert not await tb._release_model_if_idle()
        assert model.close_calls == 1

    asyncio.run(scenario())


def test_idle_release_skips_any_processing_or_queued_audio(monkeypatch):
    """下載、前處理、排隊、轉錄或回傳中的任何音檔都必須阻止 idle 釋放。"""

    class _Model:
        def __init__(self):
            self.close_calls = 0

        def close(self):
            self.close_calls += 1

    async def scenario():
        model = _Model()
        monkeypatch.setattr(
            tb, "_config", AppConfig(firered_idle_timeout_sec=1200.0)
        )
        monkeypatch.setattr(tb, "_model", model)
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_processing_audio_count", 1)
        monkeypatch.setattr(tb, "_last_audio_activity_at", 0.0)
        monkeypatch.setattr(tb, "_model_released_for_idle", False)
        monkeypatch.setattr(tb, "monotonic", lambda: 9999.0)

        assert not await tb._release_model_if_idle()

        monkeypatch.setattr(tb, "_processing_audio_count", 0)
        tb._transcription_queue.append(tb._QueuedTranscription("queued.m4a"))
        assert not await tb._release_model_if_idle()
        assert model.close_calls == 0

    asyncio.run(scenario())


def test_idle_release_rechecks_for_new_audio_after_waiting_for_lock(monkeypatch):
    """巡檢等 lock 時若有新音檔進來，拿到 lock 後不得依舊關閉模型。"""

    class _Model:
        def __init__(self):
            self.close_calls = 0

        def close(self):
            self.close_calls += 1

    async def scenario():
        model = _Model()
        lock = asyncio.Lock()
        await lock.acquire()
        monkeypatch.setattr(
            tb, "_config", AppConfig(firered_idle_timeout_sec=1200.0)
        )
        monkeypatch.setattr(tb, "_model", model)
        monkeypatch.setattr(tb, "_transcribe_lock", lock)
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_processing_audio_count", 0)
        monkeypatch.setattr(tb, "_last_audio_activity_at", 0.0)
        monkeypatch.setattr(tb, "_model_released_for_idle", False)
        monkeypatch.setattr(tb, "monotonic", lambda: 9999.0)

        release_task = asyncio.create_task(tb._release_model_if_idle())
        await asyncio.sleep(0)
        assert not release_task.done()

        # 模擬巡檢等待期間，新 handler 已收到並開始處理音檔。
        monkeypatch.setattr(tb, "_processing_audio_count", 1)
        lock.release()
        assert not await release_task
        assert model.close_calls == 0
        assert not lock.locked()

    asyncio.run(scenario())


def test_duration_limit_message_rejects_overlong():
    """5 小時檔要被擋,訊息含實際時長與上限。"""
    from src.config import AppConfig
    import src.telegram_bot as tb

    msg = tb._duration_limit_message("voice.ogg", 18120.0, AppConfig())
    assert msg == (
        "⚠️ <b>音檔太長</b>　voice.ogg\n長度 5 小時 2 分，上限 4 小時。\n"
        "💡 請切成較短的檔案分次上傳，或在主機上用 CLI 處理。"
    )


def test_duration_limit_message_passes_normal_and_unknown():
    """1 小時放行;探測不到時長(None)也放行。"""
    from src.config import AppConfig
    import src.telegram_bot as tb

    config = AppConfig()
    assert tb._duration_limit_message("a", 3600.0, config) is None
    assert tb._duration_limit_message("a", None, config) is None
    assert tb._duration_limit_message("a", 14400.0, config) is None  # 剛好等於上限


def test_duration_limit_message_respects_config(monkeypatch):
    from src.config import AppConfig
    import src.telegram_bot as tb

    config = AppConfig(max_audio_duration_sec=60.0)
    assert tb._duration_limit_message("a", 61.0, config) is not None
    assert tb._duration_limit_message("a", 59.0, config) is None


def test_handlers_ignore_updates_without_message_or_user():
    """channel_post 等非私訊 update(message/effective_user 為 None)不得炸例外。"""
    import src.telegram_bot as tb

    class _Upd:
        message = None
        effective_user = None

    for handler in (tb.handle_voice, tb.handle_audio, tb.handle_document):
        asyncio.run(handler(_Upd(), None))  # 不得拋 AttributeError


def test_process_audio_reports_error_when_processing_msg_fails(monkeypatch):
    """收件提示失敗時要回報錯誤，且不可留下堵住後續的 queue entry。"""
    import src.telegram_bot as tb
    from src.config import AppConfig

    monkeypatch.setattr(tb, "_model", object())
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_queue_notice_lock", asyncio.Lock())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque())

    class _Msg:
        def __init__(self):
            self.replies = []

        async def reply_text(self, text, **kw):
            if not self.replies:
                self.replies.append("<failed>")
                raise RuntimeError("flood control")
            self.replies.append(text)

    class _User:
        id = 1

    class _Upd:
        message = _Msg()
        effective_user = _User()

    upd = _Upd()
    asyncio.run(tb._process_audio(upd, None, "fid"))  # 不得往外拋
    assert any("❌" in r for r in upd.message.replies)
    assert not tb._transcription_queue


def test_create_bot_registers_global_error_handler(monkeypatch):
    """create_bot 必須註冊全域 error handler,漏網例外才會進自家日誌。"""
    import src.telegram_bot as tb
    from src.config import AppConfig

    monkeypatch.setattr(tb, "cleanup_stale_temp_files", lambda **k: None)
    monkeypatch.setattr(
        tb,
        "_transcription_queue",
        tb.deque([tb._QueuedTranscription("stale.m4a")]),
    )
    monkeypatch.setattr(tb, "_active_transcription_name", "stale.m4a")
    app = tb.create_bot(model=object(), config=AppConfig(telegram_bot_token="123:abc"))
    assert len(app.error_handlers) >= 1
    assert not tb._transcription_queue
    assert tb._active_transcription_name is None


def test_model_keyboard_marks_current_engine(monkeypatch):
    """/model 按鈕要標出目前使用中的引擎，不必先看訊息文字。"""
    config = AppConfig()
    config.asr_engine = "modal"
    monkeypatch.setattr(tb, "_config", config)

    labels = [btn.text for row in tb._model_keyboard().inline_keyboard for btn in row]

    assert [lbl.startswith("✅ ") for lbl in labels] == [False, False, True]
    assert labels[2] == "✅ MOSS"


def test_cmd_status_reports_idle_released_model(monkeypatch):
    """閒置釋放後 /status 的 VRAM 會接近 0，要說明模型已釋放而不是讓人以為壞了。"""

    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    async def scenario():
        monkeypatch.setattr(tb, "_config", AppConfig())
        monkeypatch.setattr(tb, "_model", object())
        monkeypatch.setattr(tb, "_model_released_for_idle", True)
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_active_transcription_name", None)
        monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)
        monkeypatch.setattr(tb, "_gpu_status_text", lambda: "GPU OK")
        monkeypatch.setattr(tb, "_ram_status_text", lambda: "")

        update = _fake_update()
        await tb.cmd_status(update, None)
        text = update.message.replies[-1]
        assert "🟢 閒置" in text
        assert "💤 模型已閒置釋放" in text

        # 切換雙重失敗（_model=None）：要明講目前傳檔會被退回
        monkeypatch.setattr(tb, "_model", None)
        monkeypatch.setattr(tb, "_model_released_for_idle", False)
        await tb.cmd_status(update, None)
        text = update.message.replies[-1]
        assert "⚠️ 模型不可用" in text
        assert "💤" not in text

    asyncio.run(scenario())


# =====================================================
# 遠端引擎（Modal）：進度顯示、結束訊息互斥、關機取消、每日掃除
# =====================================================

class _DocMessage(_FakeMessage):
    """可接收逐字稿檔案的使用者訊息替身。"""

    def __init__(self):
        super().__init__()
        self.documents = []

    async def reply_document(self, document, filename, caption=None):
        _check_telegram_html(caption)
        self.documents.append(filename)
        self.captions = getattr(self, "captions", []) + [caption]


class _RemoteModel:
    """有 transcribe_remote 的假遠端引擎（bot 只看這個屬性判斷是不是遠端）。"""

    def transcribe_remote(self, file_path, cancel_event=None, on_progress=None):
        raise AssertionError("bot 經 transcribe_file 分派，不直接呼叫")


def _run_audio(
    monkeypatch, model, fake_transcribe, after=None, message=None, config=None,
    file_name="a.m4a", probe=True,
):
    """以真的 worker thread 跑一次 _process_audio，回傳使用者訊息替身。"""

    class _File:
        file_path = None

        async def download_to_drive(self, path):
            with open(path, "wb") as f:
                f.write(b"audio")

    class _Bot:
        async def get_file(self, file_id, **kwargs):
            return _File()

    async def scenario():
        monkeypatch.setattr(tb, "_model", model)
        monkeypatch.setattr(tb, "_config", config or AppConfig())
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_queue_notice_lock", asyncio.Lock())
        monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
        monkeypatch.setattr(tb, "_processing_audio_count", 0)
        if probe:
            monkeypatch.setattr(tb, "_probe_duration_sec", lambda path: 5.0)
        monkeypatch.setattr(tb, "transcribe_file", fake_transcribe)
        update = SimpleNamespace(
            message=message or _DocMessage(),
            effective_user=SimpleNamespace(id=42),
        )
        await tb._process_audio(
            update, SimpleNamespace(bot=_Bot()), file_id="f", file_name=file_name, file_size=5
        )
        if after is not None:
            await after()
        return update.message

    return asyncio.run(scenario())


def _send_stage(on_progress, text):
    """從 worker thread 送出階段，並等 bot 排好的編輯完成（不靠計時）。"""
    future = on_progress(text)
    if future is not None:
        future.result(timeout=5)


def test_local_engine_gets_no_progress_callback_and_one_status_line(monkeypatch):
    from src.transcriber import TranscriptResult

    received = {}

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        received["on_progress"] = on_progress
        return TranscriptResult(text="你好", formatted_text="你好", language="zh")

    message = _run_audio(monkeypatch, object(), fake_transcribe)

    assert received["on_progress"] is None
    edits = message.sent[0].edits
    assert sum(e.startswith("🎙️ <b>轉錄中</b>") for e in edits) == 1
    assert message.documents == ["a_逐字稿.txt"]


def test_remote_engine_shows_each_new_stage_once(monkeypatch):
    from src.transcriber import TranscriptResult

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        for stage in ("人聲分離", "人聲分離", "語音辨識 第 1／2 段"):
            _send_stage(on_progress, stage)
        return TranscriptResult(text="你好", formatted_text="你好", language="zh")

    message = _run_audio(monkeypatch, _RemoteModel(), fake_transcribe)

    edits = message.sent[0].edits
    separation = [e for e in edits if "⏳ 人聲分離" in e]
    window = [e for e in edits if "⏳ 語音辨識" in e]
    assert len(separation) == 1 and len(window) == 1
    assert separation[0].startswith("🎙️ <b>轉錄中</b>　a.m4a")
    assert window[0].startswith("🎙️ <b>轉錄中</b>　a.m4a")
    assert "✅ 人聲分離" in window[0] and "1／2" in window[0]


class _GatedMessage:
    """處理中訊息替身：含 gated_text 的編輯要等 gate 才完成。"""

    def __init__(self, gate, gated_text):
        self.gate, self.gated_text = gate, gated_text
        self.edits = []

    async def edit_text(self, text):
        if self.gated_text in text:
            await self.gate.wait()
        self.edits.append(text)
        return self


def test_end_message_waits_for_in_flight_stage_edit_and_blocks_later_ones():
    async def scenario():
        gate = asyncio.Event()
        message = _GatedMessage(gate, "⏳ 人聲分離")
        status = tb._TranscriptionStatus(message, "a.m4a")
        await status.begin(remote=True, enable_vocal_separation=True)

        in_flight = asyncio.create_task(status.stage("人聲分離"))
        await asyncio.sleep(0)  # 階段編輯已拿到鎖、卡在 gate
        ending = asyncio.create_task(status.finish("✅ 轉錄完成"))
        await asyncio.sleep(0)
        gate.set()
        await asyncio.gather(in_flight, ending)
        await status.stage("語音辨識 第 2／2 段")  # 結束之後才到的階段

        assert message.edits[-1] == "✅ 轉錄完成"
        assert not any("2／2" in e for e in message.edits)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "ending, expected",
    [
        ("result", "<b>轉錄完成</b>"),
        ("cancelled", "<b>已取消</b>"),
        ("error", "<b>轉錄失敗</b>"),
        ("empty", "<b>沒有偵測到語音</b>"),
    ],
)
def test_late_stage_never_overwrites_any_end_message(monkeypatch, ending, expected):
    from src.transcriber import TranscriptionCancelled, TranscriptResult

    captured = {}

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        captured["on_progress"] = on_progress
        _send_stage(on_progress, "人聲分離")
        if ending == "cancelled":
            raise TranscriptionCancelled("stop")
        if ending == "error":
            raise RuntimeError("遠端轉錄失敗：boom")
        if ending == "empty":
            return TranscriptResult()
        return TranscriptResult(text="你好", formatted_text="你好", language="zh")

    async def late_stage():
        future = captured["on_progress"]("語音辨識 第 2／2 段")
        await asyncio.wrap_future(future)

    message = _run_audio(monkeypatch, _RemoteModel(), fake_transcribe, after=late_stage)

    edits = message.sent[0].edits
    assert expected in edits[-1]
    assert not any("2／2" in e for e in edits)


class _FlakyStageMessage(_FakeSentMessage):
    """處理中訊息替身：階段編輯一律失敗（Telegram 暫時出錯），其他編輯正常。"""

    async def edit_text(self, text):
        if "⏳ 人聲分離" in text:
            raise RuntimeError("telegram 429")
        return await super().edit_text(text)


class _FlakyDocMessage(_DocMessage):
    async def reply_text(self, text, reply_markup=None):
        self.replies.append(text)
        sent = _FlakyStageMessage()
        self.sent.append(sent)
        return sent


def test_failed_stage_edit_still_delivers_transcript(monkeypatch):
    from src.transcriber import TranscriptResult

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        _send_stage(on_progress, "人聲分離")
        return TranscriptResult(text="你好", formatted_text="你好", language="zh")

    message = _run_audio(
        monkeypatch, _RemoteModel(), fake_transcribe, message=_FlakyDocMessage()
    )

    assert message.documents == ["a_逐字稿.txt"]


def test_idle_release_ignores_remote_engine_without_close(monkeypatch):
    config = AppConfig()
    config.firered_idle_timeout_sec = 60.0
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", _RemoteModel())
    monkeypatch.setattr(tb, "_model_released_for_idle", False)
    monkeypatch.setattr(tb, "_processing_audio_count", 0)
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
    monkeypatch.setattr(tb, "_last_audio_activity_at", tb.monotonic() - 3600)

    async def scenario():
        monkeypatch.setattr(tb, "_transcribe_lock", asyncio.Lock())
        return await tb._release_model_if_idle()

    assert asyncio.run(scenario()) is False
    assert tb._model_released_for_idle is False


def test_modal_engine_display_name_and_completion_tag(monkeypatch):
    from src.transcriber import TranscriptResult

    assert tb._engine_display("modal") == "moss"
    assert tb._engine_display("moss") == "moss（本機）"

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        return TranscriptResult(text="你好", formatted_text="你好", language="zh")

    message = _run_audio(
        monkeypatch, _RemoteModel(), fake_transcribe, config=AppConfig(asr_engine="modal")
    )

    done = message.sent[0].edits[-1]
    assert "模型：moss" in done
    assert "Modal" not in done and "雲端" not in done


def _record_loads(monkeypatch, engine):
    config = AppConfig()
    config.asr_engine = engine
    load_calls = []

    def fake_load_model(cfg):
        load_calls.append(cfg.asr_engine)
        return object()

    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", _SpyModel())
    monkeypatch.setattr(tb, "load_model", fake_load_model)
    return config, load_calls


def test_cmd_model_moss_switches_to_remote_engine(monkeypatch):
    config, load_calls = _record_loads(monkeypatch, "firered")

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context(["moss"])))

    assert load_calls == ["modal"]
    assert config.asr_engine == "modal"
    assert "Modal" not in update.message.replies[0]


def test_model_callback_moss_from_old_keyboard_switches_to_remote_engine(monkeypatch):
    config, load_calls = _record_loads(monkeypatch, "firered")

    asyncio.run(tb.handle_model_callback(_fake_callback_update("model:moss"), _fake_context()))

    assert load_calls == ["modal"]
    assert config.asr_engine == "modal"


def test_cmd_model_moss_is_noop_when_remote_engine_active(monkeypatch):
    _, load_calls = _record_loads(monkeypatch, "modal")

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context(["moss"])))

    assert update.message.replies[0] == "ℹ️ 目前已經是 moss"
    assert load_calls == []


def test_user_facing_model_lists_hide_remote_engine_name(monkeypatch):
    """使用者只看到一個 moss；說明文字、選單與錯誤訊息都不提 modal、Modal、雲端。"""
    config = AppConfig()
    config.asr_engine = "firered"
    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", object())

    unknown = _fake_update()
    asyncio.run(tb.cmd_model(unknown, _fake_context(["whisper"])))
    start = _fake_update()
    asyncio.run(tb.cmd_start(start, _fake_context()))
    help_ = _fake_update()
    asyncio.run(tb.cmd_help(help_, _fake_context()))
    model_desc = dict(tb.BOT_COMMANDS)["model"]
    buttons = [btn.text for row in tb._model_keyboard().inline_keyboard for btn in row]

    texts = [unknown.message.replies[0], start.message.replies[0], help_.message.replies[0],
             model_desc]
    for text in (unknown.message.replies[0], help_.message.replies[0], model_desc):
        assert "firered / breeze / moss" in text
    assert "分出不同的說話者（moss 模型）" in start.message.replies[0]
    for text in texts + buttons:
        assert "modal" not in text.lower() and "雲端" not in text


def test_cmd_model_modal_rolls_back_when_remote_unavailable(monkeypatch):
    config = AppConfig()
    config.asr_engine = "moss"
    rollback_model = object()
    load_calls = []

    def fake_load_model(cfg):
        load_calls.append(cfg.asr_engine)
        if cfg.asr_engine == "modal":
            raise RuntimeError("Modal 上找不到轉錄 function，請先執行 modal deploy")
        return rollback_model

    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", _SpyModel())
    monkeypatch.setattr(tb, "load_model", fake_load_model)

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context(["modal"])))

    assert load_calls == ["modal", "moss"]
    assert config.asr_engine == "moss"
    assert any("已改回" in e for e in update.message.sent[0].edits)


def test_shutdown_sets_cancel_flag_before_waiting_for_worker(monkeypatch):
    import threading

    from src.transcriber import TranscriptResult

    started = threading.Event()
    observed = {}

    def fake_transcribe(model, path, config, cancel_event=None):
        started.set()
        observed["flag_seen"] = cancel_event.wait(timeout=1)
        return TranscriptResult()

    monkeypatch.setattr(tb, "_model", object())
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "transcribe_file", fake_transcribe)
    cancel_event = threading.Event()

    async def scenario():
        task = asyncio.create_task(tb._run_transcription_worker("x.wav", cancel_event))
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert cancel_event.is_set()
    assert observed["flag_seen"] is True


class _UploadsBackend:
    """只實作掃除會用到的 ModalBackend 介面。"""

    def __init__(self):
        self.listing = []
        self.removed = []

    def verify_deployed(self):
        pass

    def list_uploads(self):
        return list(self.listing)

    def remove_upload(self, path):
        self.removed.append(path)


def test_daily_cleanup_also_sweeps_remote_uploads(monkeypatch):
    from src.modal_remote import RemoteTranscriber

    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test")
    now, hour = 1_800_000_000.0, 3600.0
    backend = _UploadsBackend()
    engine = RemoteTranscriber(
        AppConfig(asr_engine="modal"), backend=backend, wall_clock=lambda: now
    )
    backend.listing = [("old-job", now - 25 * hour), ("new-job", now - 1 * hour)]
    local_sweeps = []
    monkeypatch.setattr(tb, "_model", engine)
    monkeypatch.setattr(tb, "cleanup_stale_temp_files", lambda hours: local_sweeps.append(hours))

    tb._daily_cleanup_once()

    assert local_sweeps == [24.0]
    assert backend.removed == ["old-job"]


def test_daily_cleanup_survives_remote_sweep_failure(monkeypatch):
    class _Broken:
        def cleanup_stale_uploads(self, max_age_hours):
            raise RuntimeError("modal down")

    monkeypatch.setattr(tb, "_model", _Broken())
    monkeypatch.setattr(tb, "cleanup_stale_temp_files", lambda hours: None)

    tb._daily_cleanup_once()


def test_application_stop_cancels_every_job_before_waiting_for_handlers(monkeypatch):
    """PTB 的 stop() 會等處理中的 handler 自己結束（不取消）；取消必須在那之前。"""
    from telegram.ext import Application

    app = tb.create_bot(model=object(), config=AppConfig(telegram_bot_token="123:abc"))
    running = tb._QueuedTranscription(display_name="running.m4a")
    waiting = tb._QueuedTranscription(display_name="waiting.m4a")
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([running, waiting]))
    seen = {}

    async def framework_stop(self):
        seen["flags_when_waiting"] = (running.cancel_event.is_set(), waiting.cancel_event.is_set())

    monkeypatch.setattr(Application, "stop", framework_stop)

    asyncio.run(app.stop())

    assert seen["flags_when_waiting"] == (True, True)


def test_audio_arriving_after_shutdown_began_is_cancelled(monkeypatch):
    """框架關機時仍會處理已收進 update_queue 的訊息；那些新工作也要直接標成取消。"""
    from telegram.ext import Application

    app = tb.create_bot(model=object(), config=AppConfig(telegram_bot_token="123:abc"))
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
    seen = {}

    async def framework_stop(self):
        entry, _ = tb._enqueue_transcription("late.m4a")  # 關機途中才派送的音訊
        seen["late_cancelled"] = entry.cancel_event.is_set()

    monkeypatch.setattr(Application, "stop", framework_stop)

    asyncio.run(app.stop())

    assert seen["late_cancelled"] is True


# --- 批次 8：/status 的遠端 GPU 列 ---


class _GpuStatusModel:
    """有 remote_gpu_status 的假遠端模型；回傳固定狀態或拋出指定例外。"""

    def __init__(self, status=None, error=None):
        self._status, self._error = status, error

    def remote_gpu_status(self):
        if self._error is not None:
            raise self._error
        return self._status


def _status_reply(monkeypatch, model, engine="modal"):
    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(tb, "_config", AppConfig(asr_engine=engine))
    monkeypatch.setattr(tb, "_model", model)
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque())
    monkeypatch.setattr(tb, "_active_transcription_name", None)
    monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)
    # 遠端引擎時不該讀本機 RAM：讀了就會在回覆裡看到這個記號
    monkeypatch.setattr(tb, "_ram_status_text", lambda: "💾 RAM：本機")
    update = _fake_update()
    asyncio.run(tb.cmd_status(update, None))
    return update.message.replies[-1]


def test_cmd_status_shows_remote_gpu_snapshot_with_age(monkeypatch):
    from src.modal_remote import RemoteGpuStatus

    status = RemoteGpuStatus(
        "snapshot", csv_row="NVIDIA L40S, 2048, 46068, 37, 41", age_sec=12, ram_used_mb=6144
    )
    text = _status_reply(monkeypatch, _GpuStatusModel(status))

    assert text.splitlines()[:3] == ["📊 <b>目前狀態</b>", "", "🤖 模型：moss"]
    assert "🖥️ GPU：NVIDIA L40S（12 秒前更新）" in text
    assert "2.0 / 45.0 GB" in text and "37%" in text and "41°C" in text
    # RAM 也是跑這個音檔的那台（容器配置 16 GB），不是 bot 主機
    assert text.splitlines()[-1] == "💾 RAM：6.0 / 16.0 GB（38%）"
    assert "本機" not in text
    assert "雲端" not in text and "Modal" not in text


def test_cmd_status_remote_snapshot_without_ram_has_no_ram_line(monkeypatch):
    from src.modal_remote import RemoteGpuStatus

    status = RemoteGpuStatus("snapshot", csv_row="NVIDIA L40S, 2048, 46068, 37, 41", age_sec=3)
    text = _status_reply(monkeypatch, _GpuStatusModel(status))

    assert "🖥️ GPU：NVIDIA L40S（3 秒前更新）" in text.splitlines()
    assert "💾" not in text


@pytest.mark.parametrize(
    "kind, containers, expected",
    [
        ("starting", None, "🖥️ GPU：啟動中"),
        ("idle", 1, "🖥️ GPU：待命中（閒置 2 分鐘後自動關機）"),
        ("idle", 0, "🖥️ GPU：未開機（不計費）"),
    ],
)
def test_cmd_status_remote_gpu_fixed_texts(monkeypatch, kind, containers, expected):
    from src.modal_remote import RemoteGpuStatus

    text = _status_reply(monkeypatch, _GpuStatusModel(RemoteGpuStatus(kind, containers=containers)))

    assert expected in text.splitlines()
    assert "💾" not in text  # 沒有在跑這個音檔的電腦，就沒有 RAM 可看


def test_cmd_status_remote_gpu_query_failure_still_replies(monkeypatch):
    text = _status_reply(monkeypatch, _GpuStatusModel(error=ConnectionError("down")))

    assert "🖥️ GPU：狀態查詢失敗（ConnectionError）" in text
    assert "💾" not in text


@pytest.mark.parametrize("engine", ["modal", "Modal"])
def test_cmd_status_remote_engine_without_ready_model_skips_local_gpu(monkeypatch, engine):
    """切換載入中或切換失敗後：引擎是遠端但模型還不能查，不能拿本機顯卡充數。"""
    local_queries = []
    monkeypatch.setattr(tb, "query_nvidia_smi", lambda timeout_sec: local_queries.append(1))

    text = _status_reply(monkeypatch, None, engine=engine)

    assert "🖥️ GPU：未就緒" in text.splitlines()
    assert local_queries == []
    assert "💾" not in text


# --- telegram-ui-polish：版型與 HTML ---


def test_create_bot_sends_html_by_default():
    app = tb.create_bot(model=object(), config=AppConfig(telegram_bot_token="123:abc"))
    assert app.bot.defaults.parse_mode == "HTML"


def test_completion_summary_and_caption(monkeypatch):
    from src.asr_base import ASRSegment
    from src.transcriber import TranscriptResult

    clock = [1000.0]
    monkeypatch.setattr(tb, "monotonic", lambda: clock[0])

    def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
        clock[0] += 463
        return TranscriptResult(
            text="字" * 15826,
            formatted_text="…",
            language="zh",
            time_stamps=[
                ASRSegment(text="a", start_time=0, end_time=1, speaker="Speaker 1"),
                ASRSegment(text="b", start_time=1, end_time=2, speaker="Speaker 2"),
                ASRSegment(text="c", start_time=2, end_time=3, speaker="Speaker 1"),
            ],
        )

    monkeypatch.setattr(tb, "_probe_duration_sec", lambda path: 4158.0)
    message = _run_audio(
        monkeypatch, _RemoteModel(), fake_transcribe, config=AppConfig(asr_engine="modal"),
        probe=False,
    )

    assert message.sent[0].edits[-1] == (
        "✅ <b>轉錄完成</b>　a.m4a\n\n"
        "🎧 音檔長度：1 小時 9 分\n"
        "⏱️ 處理時間：7 分 43 秒（9.0 倍速）\n"
        "📝 字數：15,826 字\n"
        "👥 語者：2 位\n"
        "🌐 語言：繁體中文\n"
        "🤖 模型：moss"
    )
    assert message.captions == ["📄 逐字稿：a.m4a"]


def test_malicious_file_name_is_escaped_in_progress_completion_and_cancel(monkeypatch):
    from src.transcriber import TranscriptionCancelled, TranscriptResult

    evil = "a<b>&c.m4a"
    for ending in ("result", "cancelled"):
        def fake_transcribe(model, path, config, cancel_event=None, on_progress=None):
            _send_stage(on_progress, "人聲分離")
            if ending == "cancelled":
                raise TranscriptionCancelled("stop")
            return TranscriptResult(text="你好", formatted_text="你好", language="zh")

        message = _run_audio(monkeypatch, _RemoteModel(), fake_transcribe, file_name=evil)

        edits = message.sent[0].edits
        assert edits and all(evil not in e for e in edits)
        assert all("a&lt;b&gt;&amp;c.m4a" in e for e in edits[-2:])
        if ending == "result":
            assert message.captions == ["📄 逐字稿：a&lt;b&gt;&amp;c.m4a"]


def test_stop_result_escapes_file_name(monkeypatch):
    entry = tb._QueuedTranscription(display_name="a<b>&c.m4a")
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([entry]))
    monkeypatch.setattr(tb, "_active_transcription_name", "a<b>&c.m4a")

    update = _fake_callback_update(f"stop:{tb._STOP_MENU_NONCE}:{entry.seq}")
    asyncio.run(tb.handle_stop_callback(update, _fake_context()))

    assert update.callback_query.edits[-1] == (
        "⏹️ 已送出停止：a&lt;b&gt;&amp;c.m4a\n轉錄中的檔案會在目前這一段結束後停止。"
    )


def test_unknown_model_name_is_escaped(monkeypatch):
    _record_loads(monkeypatch, "modal")

    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context(["<x>"])))

    assert update.message.replies[0] == "⚠️ 沒有「&lt;x&gt;」這個模型\n可用：firered / breeze / moss"


def test_start_help_and_command_menu_texts(monkeypatch):
    monkeypatch.setattr(tb, "_config", AppConfig())
    start, help_ = _fake_update(), _fake_update()
    asyncio.run(tb.cmd_start(start, _fake_context()))
    asyncio.run(tb.cmd_help(help_, _fake_context()))

    assert start.message.replies == [tt.START_TEXT]
    assert help_.message.replies == [tt.HELP_TEXT]
    assert tb.BOT_COMMANDS == [
        ("start", "開始使用"),
        ("help", "使用說明"),
        ("status", "目前狀態與 GPU"),
        ("model", "查看或切換模型（firered / breeze / moss）"),
        ("stop", "停止轉錄"),
    ]


def test_cmd_status_full_layout_with_current_step(monkeypatch):
    from src.modal_remote import RemoteGpuStatus

    status_obj = tb._TranscriptionStatus(_FakeSentMessage(), "voice.ogg")

    async def scenario():
        await status_obj.begin(remote=True, enable_vocal_separation=True)
        await status_obj.stage("語音辨識 第 3／8 段")

    asyncio.run(scenario())
    queue = tb.deque(tb._QueuedTranscription(display_name=n) for n in ("voice.ogg", "b", "c"))
    gpu = RemoteGpuStatus(
        "snapshot", csv_row="NVIDIA L40S, 18636, 46068, 87, 41", age_sec=12, ram_used_mb=6144
    )

    async def immediate_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(tb, "_config", AppConfig(asr_engine="modal"))
    monkeypatch.setattr(tb, "_model", _GpuStatusModel(gpu))
    monkeypatch.setattr(tb, "_transcription_queue", queue)
    monkeypatch.setattr(tb, "_active_transcription_name", "voice.ogg")
    monkeypatch.setattr(tb, "_active_status", status_obj)
    monkeypatch.setattr(tb.asyncio, "to_thread", immediate_to_thread)
    monkeypatch.setattr(tb, "_ram_status_text", lambda: "💾 RAM：本機")  # 遠端引擎不該用到
    update = _fake_update()
    asyncio.run(tb.cmd_status(update, None))

    assert update.message.replies[-1] == (
        "📊 <b>目前狀態</b>\n\n"
        "🤖 模型：moss\n"
        "🔴 轉錄中：voice.ogg（語音辨識 3／8）\n"
        "📚 排隊：2 件\n\n"
        "🖥️ GPU：NVIDIA L40S（12 秒前更新）\n"
        "📈 VRAM：18.2 / 45.0 GB（40%）\n"
        "⚙️ 使用率：87%｜🌡️ 溫度：41°C\n"
        "💾 RAM：6.0 / 16.0 GB（38%）"
    )


def test_cmd_model_menu_and_switch_texts(monkeypatch):
    config, _ = _record_loads(monkeypatch, "modal")

    menu = _fake_update()
    asyncio.run(tb.cmd_model(menu, _fake_context([])))
    labels = [b.text for row in menu.message.reply_markups[0].inline_keyboard for b in row]
    switch = _fake_update()
    asyncio.run(tb.cmd_model(switch, _fake_context(["breeze"])))

    assert menu.message.replies[0] == (
        "🤖 <b>辨識模型</b>\n目前使用：moss\n\n• <b>FireRed</b>：國語，最快、小聲段落最穩\n• <b>Breeze-26</b>：台灣國語／台語／中英夾雜，較慢\n• <b>MOSS</b>：自動分辨說話者\n💡 一般建議用 MOSS，適合多人對話；錄音很小聲時可以試試 FireRed。\n\n點按鈕切換："
    )
    assert labels == ["FireRed", "Breeze-26", "✅ MOSS"]
    assert len(menu.message.reply_markups[0].inline_keyboard) == 1  # 三顆排成一列
    assert switch.message.replies[0] == (
        "⏳ 正在切換到 breeze-26…\n第一次使用要下載模型，可能需要幾分鐘。"
    )
    assert switch.message.sent[0].edits[-1] == "✅ 已切換到 breeze-26"


def test_cmd_model_double_failure_text(monkeypatch):
    config = AppConfig(asr_engine="modal")

    def failing_load(cfg):
        raise RuntimeError("boom")

    monkeypatch.setattr(tb, "_config", config)
    monkeypatch.setattr(tb, "_model", _SpyModel())
    monkeypatch.setattr(tb, "load_model", failing_load)
    update = _fake_update()
    asyncio.run(tb.cmd_model(update, _fake_context(["breeze"])))

    assert update.message.sent[0].edits[-1] == (
        "❌ 切換到 breeze-26 失敗，改回 moss 也失敗。\n"
        "目前無法轉錄，請用 /model 重試，或請管理員重新啟動 Bot。"
    )


def test_stop_menu_title(monkeypatch):
    e1 = tb._QueuedTranscription(display_name="a.m4a")
    monkeypatch.setattr(tb, "_config", AppConfig())
    monkeypatch.setattr(tb, "_transcription_queue", tb.deque([e1]))
    monkeypatch.setattr(tb, "_active_transcription_name", "a.m4a")
    update = _fake_update()
    asyncio.run(tb.cmd_stop(update, _fake_context([])))

    assert update.message.replies[0] == "⏹️ <b>要停止哪一個？</b>"


def test_rejections_before_download(monkeypatch):
    config = AppConfig(telegram_api_base_url="http://local:8081")
    monkeypatch.setattr(tb, "_config", config)
    big = _fake_update()
    asyncio.run(tb._process_audio(big, SimpleNamespace(), "f", "big.m4a", 2100 * 1024 * 1024))
    lines = big.message.replies[0].splitlines()
    assert lines[0] == "⚠️ <b>檔案太大</b>（約 2100 MB）"
    assert lines[1] == "超過目前 2000 MB 的下載上限。"
    assert lines[-1].startswith("💡") and "CLI" in lines[-1]

    monkeypatch.setattr(tb, "_config", None)
    not_ready = _fake_update()
    asyncio.run(tb._process_audio(not_ready, SimpleNamespace(), "f", "a.m4a", 5))
    assert not_ready.message.replies == ["⏳ 系統還在啟動，請稍後再試。"]


def test_unsupported_and_unknown_documents(monkeypatch):
    monkeypatch.setattr(tb, "_config", AppConfig())
    pdf = _fake_update()
    pdf.message.document = SimpleNamespace(file_name="notes.pdf", file_id="f", file_size=1)
    asyncio.run(tb.handle_document(pdf, _fake_context()))
    nameless = _fake_update()
    nameless.message.document = SimpleNamespace(file_name=None, file_id="f", file_size=1)
    asyncio.run(tb.handle_document(nameless, _fake_context()))

    assert pdf.message.replies == [
        "⚠️ <b>不支援這種檔案</b>\n請傳音訊檔：m4a、mp3、ogg、flac、wav、opus、aac"
    ]
    assert nameless.message.replies == ["⚠️ <b>認不出檔案類型</b>\n請上傳音訊檔案。"]


def test_unauthorized_popup_is_plain_text(monkeypatch):
    config = AppConfig()
    config.telegram_allowed_user_ids = frozenset({1})
    monkeypatch.setattr(tb, "_config", config)
    update = _fake_callback_update("model:breeze", user_id=999)
    asyncio.run(tb.handle_model_callback(update, _fake_context()))

    assert update.callback_query.answers[0] == ("🚫 你沒有使用這個 Bot 的權限。", True)


def test_stage_time_is_taken_before_waiting_for_the_previous_edit(monkeypatch):
    """前一筆 Telegram 編輯卡住時，後一個階段的時間仍記在它發生的那一刻。"""
    clock = [0.0]
    monkeypatch.setattr(tb, "monotonic", lambda: clock[0])

    async def scenario():
        gate = asyncio.Event()
        message = _GatedMessage(gate, "⏳ 上傳")
        status = tb._TranscriptionStatus(message, "a.m4a")
        await status.begin(remote=True, enable_vocal_separation=False)
        first = asyncio.create_task(status.stage("上傳中（1 MB）"))
        await asyncio.sleep(0)  # 第一筆編輯拿到鎖、卡在 gate
        clock[0] = 0.2
        second = asyncio.create_task(status.stage("等待 GPU 啟動"))
        await asyncio.sleep(0)
        clock[0] = 3.0  # Telegram 回得很慢
        gate.set()
        await asyncio.gather(first, second)
        return message.edits[-1]

    assert "✅ 上傳 1 MB　0:00" in asyncio.run(scenario()).splitlines()


def test_html_validator_rejects_stray_brackets():
    # 測試輔助本身：確保它真的會擋，否則所有走過假訊息的測試都等於沒驗
    _assert_telegram_html("✅ <b>完成</b>　a&lt;b&gt;&amp;c")
    for bad in ("/model <名稱>", "a & b", "<i>x</i>", "✅ <b>完成", "</b>x<b>", "<b><b>x</b></b>"):
        with pytest.raises(AssertionError):
            _assert_telegram_html(bad)


def test_cmd_status_engine_switch_during_query_does_not_mix_machines(monkeypatch):
    """查遠端 GPU 的途中 /model 切到本機：整塊硬體資訊仍來自同一台，不會接上本機 RAM。"""
    from src.modal_remote import RemoteGpuStatus

    class _SwitchingModel:
        def remote_gpu_status(self):
            tb._model = None  # /model firered 在查詢途中落地
            tb._config.asr_engine = "firered"
            return RemoteGpuStatus(
                "snapshot", csv_row="NVIDIA L40S, 2048, 46068, 37, 41", age_sec=1, ram_used_mb=6144
            )

    text = _status_reply(monkeypatch, _SwitchingModel())

    assert [line for line in text.splitlines() if line.startswith("💾")] == [
        "💾 RAM：6.0 / 16.0 GB（38%）"
    ]


def test_local_ram_line_uses_meminfo_used_and_total(monkeypatch):
    monkeypatch.setattr(tb, "read_meminfo_mb", lambda: (5222, 15974))

    assert tb._ram_status_text() == "💾 RAM：5.1 / 15.6 GB（33%）"
