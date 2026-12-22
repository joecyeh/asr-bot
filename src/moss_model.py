"""
MOSS-Transcribe-Diarize model module (sidecar client).

One MOSS inference gives the transcript, speaker labels and timestamps together
(format [start][Sxx]text[end]). It takes the whole file and handles segmentation itself:

- 8GB of VRAM cannot hold the 90-minute single inference upstream claims (the KV cache
  grows linearly, about 12.5 tokens per second of audio), so long files are cut at VAD
  silences into windows of ≤ moss_window_sec and sent one by one
- Adjacent windows overlap by _OVERLAP_SEC: each window numbers its [Sxx] on its own,
  and matching times in the overlap maps them back to the global "Speaker N"
- On a CUDA OOM during a window, the window length is halved and the remaining windows
  are planned again and retried
- /stop: the window being transcribed is stopped through the sidecar's /cancel (hf
  checks on every token, fast every 16 tokens), without waiting for the whole window
- The output is converted to Taiwan Traditional Chinese with OpenCC s2twp; the
  transcriber's hallucination loop filter applies

The SidecarModel base handles the sidecar lifecycle and request error classes (torch
2.8 with flash-attn and transformers 5 do not fit the main environment, so the model
runs in its own environment, envs/venv_moss).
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

from . import gpu_status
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

# Overlap between adjacent windows in seconds (for speaker matching); silence padding
# kept on each side of a window cut
_OVERLAP_SEC = 30.0
_EDGE_PAD_SEC = 1.0
# Lower bound when shrinking windows on OOM: any smaller and the overlap takes up most
# of the content
_MIN_WINDOW_SEC = 60.0
# The output token limit must cover the timestamps and speaker labels of short replies:
# 5 minutes of original audio from a dense conversation needed 3760 tokens, and the old
# 10/sec + 512 cut off at about 4:45. A finite limit still stops looping output, while
# dense conversation can reach EOS normally.
_MAX_NEW_TOKENS_PER_SEC = 16
_MAX_NEW_TOKENS_BASE = 512
# Request timeout: an RTX 4060 measured about 50 token/s (RTF ≈ 0.2); use 3x the audio
# length, at least 15 minutes
_MIN_REQUEST_TIMEOUT_SEC = 900
_REQUEST_TIMEOUT_RATIO = 3.0
# /release waits for any inference in progress to end (normally called between two
# files, so in practice almost at once)
_RELEASE_TIMEOUT_SEC = 120
# The nvidia-smi query of the local engine's startup check
_GPU_CHECK_TIMEOUT_SEC = 10

# Model output format: [start][Sxx]text[end], segments back to back (possibly with
# spaces / newlines between them)
_SEGMENT_RE = re.compile(
    r"\[(\d+(?:\.\d+)?)\]\s*\[(S\d+)\](.*?)\[(\d+(?:\.\d+)?)\]", re.DOTALL
)


class MossWindowTooLarge(RuntimeError):
    """CUDA OOM while inferring one window (the sidecar returns 503 + oom)."""


@dataclass
class _LocalSegment:
    """A segment within one window: absolute times, window-local speaker label (S01…)."""

    start: float
    end: float
    speaker: str
    text: str


def parse_moss_output(raw: str) -> list[tuple[float, float, str, str]]:
    """Parse the model's raw output into (start, end, speaker, text); malformed pieces are skipped."""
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
    Plan windows [(start, end), …] from the VAD speech segments, covering only speech
    after start_sec.

    - Each window (its overlap with the previous one included) is at most window_sec
    - Cuts fall at the middle of the silence between adjacent speech segments; each end
      keeps _EDGE_PAD_SEC of padding
    - The next window starts at the previous window's end − overlap_sec (for speaker
      matching)
    - A speech segment longer than half a window is first split evenly, so any window
      can hold it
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
    k = 0  # for trimming the start: the first speech segment ending after win_start (only moves forward)
    win_start = max(start_sec, segs[0][0] - _EDGE_PAD_SEC)
    while i < len(segs):
        # Trim the start: skip the silence between the start and the first speech (the
        # previous window's segments in the overlap included)
        while segs[k][1] <= win_start:
            k += 1
        win_start = max(win_start, segs[k][0] - _EDGE_PAD_SEC)
        if segs[i][1] - win_start > window_sec:
            # The silence between the overlap and this segment is too long to fit in one
            # window: drop the overlap and start at this segment (nobody speaks in that
            # silence, so the overlap could not match speakers anyway)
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
    Map this window's local speaker labels back to the global "Speaker N".

    Only the overlap before cut_sec (the previous window's end) counts: local labels
    vote for existing global labels by seconds of overlap in time, and the most votes
    win; a local label that does not appear in the overlap gets a new number.
    Returns (local → global mapping, next free number).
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
    for local in dict.fromkeys(n.speaker for n in new):  # deduplicate in order of appearance
        cands = {g: v for (l, g), v in votes.items() if l == local}
        if cands:
            mapping[local] = max(cands, key=cands.get)
        else:
            mapping[local] = f"Speaker {next_id}"
            next_id += 1
    return mapping, next_id


class MossModel(SidecarModel):
    """MOSS-Transcribe-Diarize sidecar wrapper."""

    _display_name = "MOSS"
    _log_filename = "moss_sidecar.log"
    _port_env_name = "MOSS_PORT"
    # Loading transformers + 1.8GB of weights from a cold cache measured <30s; the limit
    # is generous
    _startup_timeout_sec = 300

    def __init__(self, config: AppConfig):
        self._cc = OpenCC("s2twp")
        super().__init__(config, config.moss_port)

    def _check_prerequisites(self) -> None:
        cfg = self._config
        # The GPU and Demucs checks are for ASR_ENGINE=local only: the GPU container
        # always has a GPU, and its image holds the Demucs environment
        local = cfg.asr_engine == "local"
        if local:
            try:
                gpu_status.query_nvidia_smi(timeout_sec=_GPU_CHECK_TIMEOUT_SEC)
            except Exception as e:
                raise RuntimeError(
                    "ASR_ENGINE=local needs an NVIDIA GPU, but nvidia-smi found none "
                    f"({type(e).__name__}: {e}). Check the driver, or the GPU access of "
                    "the container (docker-compose.local-gpu.yml)."
                ) from e
        # config.json, not the folder: a download that broke off leaves an empty folder
        required = [
            (cfg.moss_python, "MOSS_PYTHON (sidecar Python interpreter) does not exist"),
            (
                os.path.join(cfg.moss_model_dir, "config.json"),
                "MOSS_MODEL_DIR (model weights) is missing or incomplete, no",
            ),
        ]
        if local and cfg.enable_vocal_separation:
            # Without this check every file would silently go on without vocal
            # enhancement: the pipeline falls back to the original audio when Demucs fails
            required.append((
                cfg.diar_python,
                "DIAR_PYTHON (Demucs Python interpreter, needed by ENABLE_VOCAL_SEPARATION=true) does not exist",
            ))
        hint = ". Run scripts/setup_local_gpu.py to build the environments and download the weights" if local else ""
        for path, problem in required:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{problem}: {path}{hint}")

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
        # The sidecar falls back to the CPU when CUDA is unavailable, where an hour of
        # audio takes so long that it looks hung: treat it as a failed start
        device = str(info.get("device"))
        if not device.startswith("cuda"):
            raise RuntimeError(
                f"MOSS sidecar runs on {device}, not on a CUDA GPU; refusing to transcribe on the CPU"
            )
        self._logger.info(
            f"MOSS sidecar ready (device={info.get('device')}, "
            f"attn={info.get('attn')}, decode={info.get('decode')}) ✓"
        )

    def release_gpu(self, cancel_event=None) -> None:
        """
        Give back VRAM before Demucs without killing the sidecar: POST /release drops the
        preallocated cache and compiled results, while the weights stay on the GPU (about
        2 GB, alongside Demucs's ~1 GB). This saves a process restart and weight load per
        file; the fast path's next request only recompiles for about 3 seconds. Does
        nothing when the sidecar is not running; if /release fails, falls back to close().

        A sidecar still loading in the background is waited for first; once cancel_event
        is set that wait ends with TranscriptionCancelled and nothing is released.
        """
        self._join_background_start(cancel_event)
        if not (self._proc and self._proc.poll() is None):
            return
        try:
            # Waits for any inference in progress to end, so the timeout is generous
            self._post_json("/release", {}, timeout=_RELEASE_TIMEOUT_SEC)
        except Exception as e:
            self._logger.warning(f"MOSS /release failed; closing the sidecar instead: {e}")
            self.close()

    def _make_http_error(self, code: int, body: dict, reason) -> RuntimeError:
        if body.get("oom"):
            return MossWindowTooLarge(body.get("error", ""))
        return super()._make_http_error(code, body, reason)

    # ---- Cancellation ----

    @contextmanager
    def _cancel_watch(self, req_id: str, cancel_event):
        """
        Watch cancel_event while the request runs; once it is set, send /cancel to the
        sidecar.

        The watcher thread only waits for the flag and sends /cancel once; done ends it
        after the request. A /cancel that arrives before /transcribe or after it ends
        is harmless (the sidecar only matches req_id).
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
                        # If it cannot be sent, let the window finish; the transcriber's
                        # checkpoint still stops it
                        self._logger.warning(f"Sending /cancel failed: {e}")
                    return

        t = threading.Thread(target=watch, daemon=True, name="moss-cancel-watch")
        t.start()
        try:
            yield
        finally:
            done.set()
            t.join(timeout=2)

    # ---- Single window ----

    def _request(self, wav_path: str, duration_sec: float, cancel_event) -> tuple[str, bool]:
        """Send one window to the sidecar; returns (raw output, whether it was cancelled)."""
        # /stop while the sidecar still loads: do not wait for it. The load goes on and
        # serves the next file
        self._ensure_alive(cancel_event)
        req_id = uuid.uuid4().hex
        payload = {
            "path": os.path.abspath(wav_path),
            "req_id": req_id,
            "max_new_tokens": int(duration_sec * _MAX_NEW_TOKENS_PER_SEC) + _MAX_NEW_TOKENS_BASE,
        }
        timeout = max(_MIN_REQUEST_TIMEOUT_SEC, duration_sec * _REQUEST_TIMEOUT_RATIO)
        with self._cancel_watch(req_id, cancel_event):
            resp = self._request_with_recovery(
                lambda: self._post_json("/transcribe", payload, timeout), cancel_event
            )
        return resp.get("text", ""), bool(resp.get("cancelled"))

    def _transcribe_window(
        self, wav_path: str, start_sec: float, end_sec: float, cancel_event
    ) -> list[_LocalSegment]:
        """Extract [start, end) and send it to the sidecar; returns segments with absolute times and local labels."""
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
                self._logger.warning(f"Dropped a MOSS segment that looks like a hallucination loop: {text[:30]}…")
                continue
            out.append(_LocalSegment(start + start_sec, end + start_sec, speaker, text))
        return out

    # ---- Whole file ----

    def transcribe_long(
        self, wav_path: str, cancel_event=None, speech=None, on_progress=None
    ) -> list[ASRSegment]:
        """
        Whole-file transcription: plan windows from VAD → send each window to the
        sidecar → align speaker numbers across windows.

        speech: speech segments the caller already found for the same file with the
        same production VAD settings (from the separation quality check); when given,
        VAD does not run again.
        on_progress: optional progress callback, given "語音辨識 第 k／n 段" as each
        window starts; a failing callback only logs a warning.
        Returns segments sorted by time with global speaker labels (Speaker N); an
        empty list when there is no speech.
        """
        import soundfile as sf

        from .vad import detect_speech_segments

        cfg = self._config
        info = sf.info(wav_path)
        total_sec = info.frames / info.samplerate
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
            self._logger.info(f"MOSS VAD took {time.perf_counter() - vad_started:.2f}s")
        _check_cancelled(cancel_event)

        window_sec = cfg.moss_window_sec
        windows = deque(plan_windows(speech, 0.0, total_sec, window_sec))
        if not windows:
            self._logger.warning("VAD found no speech; skipping MOSS transcription")
            return []

        result: list[ASRSegment] = []
        next_id = 1
        prev_end: float | None = None
        done = 0
        while windows:
            _check_cancelled(cancel_event)
            w_start, w_end = windows.popleft()
            k, n = done + 1, done + 1 + len(windows)
            label = f"MOSS window {k}/{n}"
            self._logger.info(
                f"Transcribing {label} "
                f"({w_start:.1f}s - {w_end:.1f}s, length {w_end - w_start:.1f}s)"
            )
            if on_progress is not None:
                try:
                    # Text users see avoids internal terms; the log keeps "MOSS window"
                    on_progress(f"語音辨識 第 {k}／{n} 段")
                except Exception as e:
                    self._logger.warning(f"Progress callback failed (transcription continues): {e}")
            try:
                started = time.perf_counter()
                local = self._transcribe_window(wav_path, w_start, w_end, cancel_event)
            except MossWindowTooLarge as e:
                if window_sec / 2 < _MIN_WINDOW_SEC:
                    raise RuntimeError(
                        f"MOSS window is at its {window_sec:.0f}s minimum and still hits CUDA OOM: {e}"
                    ) from e
                window_sec /= 2
                self._logger.warning(
                    f"MOSS window hit CUDA OOM; shrinking to {window_sec:.0f}s and planning the remaining windows again"
                    " (lower MOSS_WINDOW_SEC to avoid the retry)"
                )
                windows = deque(plan_windows(speech, w_start, total_sec, window_sec))
                continue

            elapsed = time.perf_counter() - started
            self._logger.info(
                f"MOSS window done in {elapsed:.1f}s, "
                f"RTF={elapsed / (w_end - w_start):.3f} (lower is faster)"
            )
            cut = prev_end if prev_end is not None else -math.inf
            mapping, next_id = map_speakers(result, local, cut, next_id)
            for seg in local:
                # Overlap segments go by their midpoint: one whose midpoint is before the
                # previous window's end was already taken by that window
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
        """Whole-file transcription (like transcribe_long), returned as ASRResult."""
        segments = self.transcribe_long(audio)
        return [
            ASRResult(
                text=_join_texts([s.text for s in segments]),
                language="zh",
                time_stamps=segments if return_time_stamps and segments else None,
            )
        ]


def load_moss_model(config: AppConfig) -> MossModel:
    """Start the sidecar and return the MOSS model wrapper."""
    return MossModel(config)
