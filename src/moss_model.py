"""
MOSS-Transcribe-Diarize 模型模組（sidecar client）。

One MOSS inference gives the transcript, speaker labels and timestamps together
(format [start][Sxx]text[end]). It takes the whole file and handles segmentation itself:

- 8GB VRAM 塞不下上游宣稱的 90 分鐘單次推論（KV cache 每秒音訊約 12.5 個
  token 線性成長），長檔依 VAD 靜音切成 ≤ moss_window_sec 的視窗逐一送入
- 相鄰視窗重疊 _OVERLAP_SEC：各視窗的 [Sxx] 編號互相獨立，用重疊區的
  時間對位把它們對回全域的「Speaker N」
- 視窗推論 CUDA OOM 時視窗長度減半、重排後續視窗再試
- /stop：轉錄中的視窗透過 sidecar /cancel 中止（hf 每個 token 檢查一次、
  fast 每 16 個 token 一次），不必等整窗跑完
- 輸出經 OpenCC s2twp 轉台灣正體；沿用 transcriber 的幻覺迴圈過濾

sidecar 生命週期與請求錯誤分類由 SidecarModel 基底處理（Python 3.12 +
transformers 5 與主環境不相容，故模型跑在獨立環境 envs/venv_moss）。
"""

import math
import os
import re
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass

from opencc import OpenCC

from .asr_base import ASRResult, ASRSegment
from .audio_utils import cleanup_temp_files
from .config import AppConfig
from .sidecar_client import SidecarModel
from .transcriber import (
    TranscriptionCancelled,
    _check_cancelled,
    _is_hallucination_loop,
    _join_texts,
)

_SIDECAR_SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "sidecar",
    "moss_server.py",
)

# 相鄰視窗重疊秒數（語者對位用）；視窗切點兩側各留的靜音緩衝
_OVERLAP_SEC = 30.0
_EDGE_PAD_SEC = 1.0
# OOM 縮窗的下限：再小重疊區就佔掉大半內容
_MIN_WINDOW_SEC = 60.0
# 輸出 token 上限需涵蓋短應答的時間戳與語者標籤：教練課 5 分鐘原音
# 實際需 3760 tokens，舊的 10/sec + 512 會在約 4:45 截斷。
# 保留迴圈輸出的有限上限，同時讓密集對話可正常生成 EOS。
_MAX_NEW_TOKENS_PER_SEC = 16
_MAX_NEW_TOKENS_BASE = 512
# 請求逾時：實測 RTX 4060 約 50 token/s（RTF ≈ 0.2），取 3 倍音長且不低於 15 分鐘
_MIN_REQUEST_TIMEOUT_SEC = 900
_REQUEST_TIMEOUT_RATIO = 3.0
# /release 會等進行中的推論結束（一般在兩個檔案之間呼叫，實際幾乎立即）
_RELEASE_TIMEOUT_SEC = 120

# 模型輸出格式：[start][Sxx]文字[end]，段落間直接相連（可能夾空白／換行）
_SEGMENT_RE = re.compile(
    r"\[(\d+(?:\.\d+)?)\]\s*\[(S\d+)\](.*?)\[(\d+(?:\.\d+)?)\]", re.DOTALL
)


class MossWindowTooLarge(RuntimeError):
    """單一視窗推論 CUDA OOM（sidecar 回 503 + oom）。"""


@dataclass
class _LocalSegment:
    """單一視窗內的段落：絕對時間、視窗本地語者標籤（S01…）。"""

    start: float
    end: float
    speaker: str
    text: str


def parse_moss_output(raw: str) -> list[tuple[float, float, str, str]]:
    """解析模型原始輸出為 (start, end, speaker, text)；不合格式的片段略過。"""
    out = []
    for m in _SEGMENT_RE.finditer(raw or ""):
        start, end = float(m.group(1)), float(m.group(4))
        text = m.group(3).strip()
        if end < start or not text:
            continue
        out.append((start, end, m.group(2), text))
    return out


def plan_windows(
    speech,
    start_sec: float,
    end_sec: float,
    window_sec: float,
    overlap_sec: float = _OVERLAP_SEC,
) -> list[tuple[float, float]]:
    """
    依 VAD 語音段規劃視窗 [(start, end), …]，只涵蓋 start_sec 之後的語音。

    - 每窗（含與前窗的重疊區）不超過 window_sec
    - 切點取相鄰語音段之間的靜音中點；首尾各留 _EDGE_PAD_SEC 緩衝
    - 後一窗起點 = 前一窗終點 − overlap_sec（語者對位用）
    - 單一語音段若超過半個視窗先均分拆開，確保任何視窗都放得下
    """
    segs: list[tuple[float, float]] = []
    for s in speech:
        s_start, s_end = max(s.start_sec, start_sec), min(s.end_sec, end_sec)
        if s_end <= s_start:
            continue
        n = max(1, math.ceil((s_end - s_start) / (window_sec / 2)))
        step = (s_end - s_start) / n
        segs.extend((s_start + k * step, s_start + (k + 1) * step) for k in range(n))
    if not segs:
        return []

    windows = []
    i = 0
    k = 0  # 起點修剪用：第一個結束於 win_start 之後的語音段（單調前進）
    win_start = max(start_sec, segs[0][0] - _EDGE_PAD_SEC)
    while i < len(segs):
        # 起點修剪：跳過起點到第一段語音（含重疊區內的前窗段落）之間的靜音
        while segs[k][1] <= win_start:
            k += 1
        win_start = max(win_start, segs[k][0] - _EDGE_PAD_SEC)
        if segs[i][1] - win_start > window_sec:
            # 重疊區與本段之間的靜音長到塞不進一窗：放棄重疊，從本段起頭
            #（沒人在這段靜音說話，重疊區本來就對不到語者）
            win_start = max(start_sec, segs[i][0] - _EDGE_PAD_SEC)
        j = i
        while j + 1 < len(segs) and segs[j + 1][1] - win_start <= window_sec:
            j += 1
        if j == len(segs) - 1:
            windows.append((win_start, min(end_sec, segs[j][1] + _EDGE_PAD_SEC)))
            break
        gap_mid = (segs[j][1] + segs[j + 1][0]) / 2
        win_end = min(gap_mid, segs[j][1] + _EDGE_PAD_SEC)
        windows.append((win_start, win_end))
        win_start = max(start_sec, win_end - overlap_sec)
        i = j + 1
    return windows


def map_speakers(
    prev: list[ASRSegment],
    new: list[_LocalSegment],
    cut_sec: float,
    next_id: int,
) -> tuple[dict[str, str], int]:
    """
    把本視窗的本地語者標籤對回全域「Speaker N」。

    只看 cut_sec（前窗終點）之前的重疊區：本地標籤與既有全域標籤
    依時間重疊秒數投票，取最多者；重疊區內沒出現的本地標籤配新編號。
    回傳 (本地→全域對照, 下一個可用編號)。
    """
    votes: dict[tuple[str, str], float] = {}
    for n in new:
        if n.start >= cut_sec:
            continue
        for p in prev:
            overlap = min(n.end, p.end_time) - max(n.start, p.start_time)
            if overlap > 0:
                key = (n.speaker, p.speaker)
                votes[key] = votes.get(key, 0.0) + overlap

    mapping: dict[str, str] = {}
    for local in dict.fromkeys(n.speaker for n in new):  # 依出現順序去重
        cands = {g: v for (l, g), v in votes.items() if l == local}
        if cands:
            mapping[local] = max(cands, key=cands.get)
        else:
            mapping[local] = f"Speaker {next_id}"
            next_id += 1
    return mapping, next_id


class MossModel(SidecarModel):
    """MOSS-Transcribe-Diarize sidecar 封裝。"""

    _display_name = "MOSS"
    _log_filename = "moss_sidecar.log"
    _port_env_name = "MOSS_PORT"
    # 冷快取載入 transformers + 1.8GB 權重實測 <30s；上限放寬
    _startup_timeout_sec = 300

    def __init__(self, config: AppConfig):
        self._cc = OpenCC("s2twp")
        super().__init__(config, config.moss_port)

    def _check_prerequisites(self) -> None:
        cfg = self._config
        for path, desc in [
            (cfg.moss_python, "MOSS_PYTHON（sidecar Python 直譯器）"),
            (cfg.moss_model_dir, "MOSS_MODEL_DIR（模型權重）"),
        ]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{desc} 不存在：{path}")

    def _sidecar_command(self) -> list[str]:
        cfg = self._config
        return [
            cfg.moss_python,
            _SIDECAR_SCRIPT,
            "--port", str(cfg.moss_port),
            "--model-dir", cfg.moss_model_dir,
            "--attn", cfg.moss_attn,
            "--decode", cfg.moss_decode,
            "--vram-margin-mib", str(cfg.moss_vram_margin_mib),
        ]

    def _on_ready(self, info: dict) -> None:
        self._logger.info(
            f"MOSS sidecar 就緒（device={info.get('device')}，"
            f"attn={info.get('attn')}，decode={info.get('decode')}）✓"
        )

    def release_gpu(self) -> None:
        """
        Demucs 前讓出 VRAM 但不殺 sidecar：POST /release 丟掉預配置 cache 與編譯結果，
        權重留在 GPU（約 2 GB，與 Demucs 約 1 GB 共存）。省下每檔的行程重啟與權重載入；
        fast 路徑下次請求只需重新編譯約 3 秒。sidecar 沒在跑就不動作；/release 失敗則退回 close()。
        """
        self._join_background_start()
        if not (self._proc and self._proc.poll() is None):
            return
        try:
            # 會等進行中的推論結束，逾時給寬
            self._post_json("/release", {}, timeout=_RELEASE_TIMEOUT_SEC)
        except Exception as e:
            self._logger.warning(f"MOSS /release 失敗，改為關閉 sidecar：{e}")
            self.close()

    def _make_http_error(self, code: int, body: dict, reason) -> RuntimeError:
        if body.get("oom"):
            return MossWindowTooLarge(body.get("error", ""))
        return super()._make_http_error(code, body, reason)

    # ---- 取消 ----

    @contextmanager
    def _cancel_watch(self, req_id: str, cancel_event):
        """
        請求進行期間監看 cancel_event；一設起就對 sidecar 送 /cancel。

        監看執行緒只做「等旗標→送一次 /cancel」，請求結束後由 done
        收掉。/cancel 若早於 /transcribe 抵達或晚於其結束都無害
        （sidecar 只比對 req_id）。
        """
        if cancel_event is None:
            yield
            return
        done = threading.Event()

        def watch():
            while not done.is_set():
                if cancel_event.wait(0.5):
                    try:
                        self._post_json("/cancel", {"req_id": req_id}, timeout=5)
                    except Exception as e:
                        # 送不到就讓視窗跑完，transcriber 的檢查點仍會停
                        self._logger.warning(f"送出 /cancel 失敗：{e}")
                    return

        t = threading.Thread(target=watch, daemon=True, name="moss-cancel-watch")
        t.start()
        try:
            yield
        finally:
            done.set()
            t.join(timeout=2)

    # ---- 單一視窗 ----

    def _request(self, wav_path: str, duration_sec: float, cancel_event) -> tuple[str, bool]:
        """送一個視窗給 sidecar；回傳（原始輸出, 是否被取消）。"""
        self._ensure_alive()
        req_id = uuid.uuid4().hex
        payload = {
            "path": os.path.abspath(wav_path),
            "req_id": req_id,
            "max_new_tokens": int(duration_sec * _MAX_NEW_TOKENS_PER_SEC) + _MAX_NEW_TOKENS_BASE,
        }
        timeout = max(_MIN_REQUEST_TIMEOUT_SEC, duration_sec * _REQUEST_TIMEOUT_RATIO)
        with self._cancel_watch(req_id, cancel_event):
            resp = self._request_with_recovery(
                lambda: self._post_json("/transcribe", payload, timeout)
            )
        return resp.get("text", ""), bool(resp.get("cancelled"))

    def _transcribe_window(
        self, wav_path: str, start_sec: float, end_sec: float, cancel_event
    ) -> list[_LocalSegment]:
        """擷取 [start, end) 送 sidecar，回傳絕對時間、本地標籤的段落。"""
        from .vad import extract_segment

        seg_wav = extract_segment(
            wav_path, start_sec, end_sec, pre_pad_sec=0.0, post_pad_sec=0.0
        )
        try:
            raw, cancelled = self._request(seg_wav, end_sec - start_sec, cancel_event)
        finally:
            cleanup_temp_files(seg_wav)
        if cancelled:
            raise TranscriptionCancelled()

        out = []
        for start, end, speaker, text in parse_moss_output(raw):
            text = self._cc.convert(text).strip()
            if not text:
                continue
            if _is_hallucination_loop(text):
                self._logger.warning(f"MOSS 段落疑似幻覺迴圈，已捨棄：{text[:30]}…")
                continue
            out.append(_LocalSegment(start + start_sec, end + start_sec, speaker, text))
        return out

    # ---- 整檔 ----

    def transcribe_long(
        self, wav_path: str, cancel_event=None, speech=None, on_progress=None
    ) -> list[ASRSegment]:
        """
        整檔轉錄：VAD 規劃視窗 → 逐窗送 sidecar → 跨窗對齊語者編號。

        speech：呼叫端已對同一檔案、同一組正式 VAD 參數算好的語音段落
        （人聲分離品質檢查的結果），給了就不再跑一次 VAD。
        on_progress: optional progress callback, given "語音辨識 第 k／n 段" as each
        window starts; a failing callback only logs a warning.
        回傳依時間排序、帶全域語者標籤（Speaker N）的段落；無語音回空列表。
        """
        import torchaudio

        from .vad import detect_speech_segments

        cfg = self._config
        info = torchaudio.info(wav_path)
        total_sec = info.num_frames / info.sample_rate
        if speech is None:
            vad_started = time.perf_counter()
            speech = detect_speech_segments(
                wav_path,
                threshold=cfg.vad_threshold,
                min_speech_duration_ms=cfg.vad_min_speech_duration_ms,
                min_silence_duration_ms=cfg.vad_min_silence_duration_ms,
                merge_gap_sec=cfg.vad_merge_gap_sec,
                max_segment_duration_sec=cfg.vad_max_segment_duration_sec,
            )
            self._logger.info(f"MOSS VAD 耗時：{time.perf_counter() - vad_started:.2f}s")
        _check_cancelled(cancel_event)

        window_sec = cfg.moss_window_sec
        windows = deque(plan_windows(speech, 0.0, total_sec, window_sec))
        if not windows:
            self._logger.warning("VAD 未偵測到語音，跳過 MOSS 轉錄")
            return []

        result: list[ASRSegment] = []
        next_id = 1
        prev_end: float | None = None
        done = 0
        while windows:
            _check_cancelled(cancel_event)
            w_start, w_end = windows.popleft()
            k, n = done + 1, done + 1 + len(windows)
            label = f"MOSS 視窗 {k}/{n}"
            self._logger.info(
                f"正在轉錄 {label} "
                f"({w_start:.1f}s - {w_end:.1f}s, 長度 {w_end - w_start:.1f}s)"
            )
            if on_progress is not None:
                try:
                    # 給使用者看的文字不用內部術語；日誌維持「MOSS 視窗」
                    on_progress(f"語音辨識 第 {k}／{n} 段")
                except Exception as e:
                    self._logger.warning(f"進度回呼失敗（不影響轉錄）：{e}")
            try:
                started = time.perf_counter()
                local = self._transcribe_window(wav_path, w_start, w_end, cancel_event)
            except MossWindowTooLarge as e:
                if window_sec / 2 < _MIN_WINDOW_SEC:
                    raise RuntimeError(
                        f"MOSS 視窗已縮至下限 {window_sec:.0f}s 仍 CUDA OOM：{e}"
                    ) from e
                window_sec /= 2
                self._logger.warning(
                    f"MOSS 視窗 CUDA OOM，縮小為 {window_sec:.0f}s 重排後續視窗"
                    "（可調低 MOSS_WINDOW_SEC 避免重試）"
                )
                windows = deque(plan_windows(speech, w_start, total_sec, window_sec))
                continue

            elapsed = time.perf_counter() - started
            self._logger.info(
                f"MOSS 視窗完成：耗時 {elapsed:.1f}s，"
                f"RTF={elapsed / (w_end - w_start):.3f}（越低越快）"
            )
            cut = prev_end if prev_end is not None else -math.inf
            mapping, next_id = map_speakers(result, local, cut, next_id)
            for seg in local:
                # 重疊區以中點歸屬：中點在前窗終點之前的段落前窗已收錄
                if (seg.start + seg.end) / 2 < cut:
                    continue
                result.append(
                    ASRSegment(
                        text=seg.text,
                        start_time=seg.start,
                        end_time=seg.end,
                        speaker=mapping[seg.speaker],
                    )
                )
            prev_end = w_end
            done += 1

        return result

    # ---- ASRModelBase ----

    def transcribe(
        self,
        audio: str,
        language=None,
        return_time_stamps: bool = False,
    ) -> list[ASRResult]:
        """整檔轉錄（同 transcribe_long），以 ASRResult 形式回傳。"""
        segments = self.transcribe_long(audio)
        return [
            ASRResult(
                text=_join_texts([s.text for s in segments]),
                language="zh",
                time_stamps=segments if return_time_stamps and segments else None,
            )
        ]


def load_moss_model(config: AppConfig) -> MossModel:
    """啟動 sidecar 並回傳 MOSS 模型封裝。"""
    return MossModel(config)
