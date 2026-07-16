"""
VAD（Voice Activity Detection）模組。

使用 Silero VAD 偵測音訊中的語音段落，過濾靜音與噪音。
"""

import os
import tempfile
from dataclasses import dataclass

import torch
import torchaudio
from silero_vad import load_silero_vad, get_speech_timestamps

from .logger import get_logger

logger = get_logger(__name__)

# Silero VAD 要求的取樣率
_VAD_SAMPLE_RATE = 16_000

# 模組層級快取：Bot 模式下每則音訊不必重新載入 VAD 模型
_vad_model = None


def _get_vad_model():
    global _vad_model
    if _vad_model is None:
        _vad_model = load_silero_vad()
    return _vad_model


@dataclass
class SpeechSegment:
    """語音段落。"""

    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


def detect_speech_segments(
    wav_path: str,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 250,
    merge_gap_sec: float = 0.35,
    max_segment_duration_sec: float = 20.0,
) -> list[SpeechSegment]:
    """
    偵測音訊中的語音段落。

    Args:
        wav_path: WAV 檔案路徑（需為 16kHz mono）。
        threshold: 語音判定門檻（0~1），人聲偏小的錄音建議調低（如 0.3）。
        min_speech_duration_ms: 最短語音長度（毫秒），短於此的視為噪音。
        min_silence_duration_ms: 最短靜音長度（毫秒），短於此不斷句。
        merge_gap_sec: 合併間距（秒），兩段語音間隔小於此值則合併。
        max_segment_duration_sec: 單一段落允許的最長秒數，超過則強制拆段。

    Returns:
        list[SpeechSegment]: 語音段落列表。
    """
    logger.info(f"正在執行 VAD 語音偵測：{wav_path}")

    # 載入音訊
    waveform, sample_rate = torchaudio.load(wav_path)

    # 確保 mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # 確保 16kHz
    if sample_rate != _VAD_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sample_rate, _VAD_SAMPLE_RATE)
        waveform = resampler(waveform)
        sample_rate = _VAD_SAMPLE_RATE

    waveform = waveform.squeeze()

    # 載入 Silero VAD 模型（模組層級快取）
    vad_model = _get_vad_model()

    # 偵測語音時間戳。
    # max_speech_duration_s：超過上限的連續語音由 Silero 在上限前「最後一個
    # >100ms 的靜音」處切開，找不到靜音才在上限前硬切——避免固定秒數盲切
    # 把字剁在中間（_split_long_segments 僅作為硬切情況的保險絲）。
    max_speech_duration_s = (
        max_segment_duration_sec if max_segment_duration_sec > 0 else float("inf")
    )
    timestamps = get_speech_timestamps(
        waveform,
        vad_model,
        sampling_rate=sample_rate,
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        max_speech_duration_s=max_speech_duration_s,
    )

    if not timestamps:
        logger.warning("VAD 未偵測到任何語音段落")
        return []

    # 轉換為秒
    segments = [
        SpeechSegment(
            start_sec=ts["start"] / sample_rate,
            end_sec=ts["end"] / sample_rate,
        )
        for ts in timestamps
    ]

    merged = _merge_speech_segments(
        segments,
        merge_gap_sec=merge_gap_sec,
        max_segment_duration_sec=max_segment_duration_sec,
    )

    total_speech = sum(s.duration_sec for s in merged)
    total_audio = waveform.shape[0] / sample_rate

    logger.info(
        f"VAD 偵測完成：{len(merged)} 個語音段落，"
        f"語音 {total_speech:.1f}s / 總長 {total_audio:.1f}s "
        f"（跳過 {total_audio - total_speech:.1f}s 靜音）"
    )

    return merged


def _merge_speech_segments(
    segments: list[SpeechSegment],
    merge_gap_sec: float,
    max_segment_duration_sec: float,
) -> list[SpeechSegment]:
    """
    合併相鄰過近的段落，並限制單一段落的最長時間。

    這樣可以保留自然停頓的合併效果，同時避免生成過長片段，
    導致逐字稿只出現少數巨大時間區塊。
    """
    if not segments:
        return []

    merged = [segments[0]]

    # <=0 一律視為「無長度上限」，與 _split_long_segments 的語意一致
    no_duration_limit = max_segment_duration_sec <= 0

    for seg in segments[1:]:
        prev = merged[-1]
        gap_sec = seg.start_sec - prev.end_sec
        merged_duration = seg.end_sec - prev.start_sec

        if gap_sec <= merge_gap_sec and (
            no_duration_limit or merged_duration <= max_segment_duration_sec
        ):
            merged[-1] = SpeechSegment(
                start_sec=prev.start_sec,
                end_sec=seg.end_sec,
            )
            continue

        merged.append(seg)

    return _split_long_segments(merged, max_segment_duration_sec)


def _split_long_segments(
    segments: list[SpeechSegment],
    max_segment_duration_sec: float,
) -> list[SpeechSegment]:
    """將過長段落按固定上限切開，避免單段過大。"""
    if max_segment_duration_sec <= 0:
        return segments

    result = []
    for seg in segments:
        if seg.duration_sec <= max_segment_duration_sec:
            result.append(seg)
            continue

        start_sec = seg.start_sec
        while start_sec < seg.end_sec:
            end_sec = min(start_sec + max_segment_duration_sec, seg.end_sec)
            result.append(SpeechSegment(start_sec=start_sec, end_sec=end_sec))
            start_sec = end_sec

    return result


def extract_segment(
    wav_path: str,
    start_sec: float,
    end_sec: float,
    pad_sec: float = 0.4,
    pre_pad_sec: float | None = None,
    post_pad_sec: float | None = None,
    normalize: bool = False,
) -> str:
    """
    從 WAV 檔案擷取指定時間範圍的音訊段落，並加上前後緩衝。

    Args:
        wav_path: 原始 WAV 檔案路徑。
        start_sec: 開始秒數。
        end_sec: 結束秒數。
        pad_sec: 前後額外保留的緩衝時間（秒），未指定細部 padding 時使用。
        pre_pad_sec: 開始前的緩衝時間（秒）。
        post_pad_sec: 結束後的緩衝時間（秒）。
        normalize: 是否做峰值增益正規化（小聲段重試用，放大至 0.9 峰值）。

    Returns:
        str: 暫存 WAV 檔案路徑。
    """
    info = torchaudio.info(wav_path)
    sample_rate = info.sample_rate
    total_frames = info.num_frames

    if pre_pad_sec is None:
        pre_pad_sec = pad_sec
    if post_pad_sec is None:
        post_pad_sec = pad_sec

    # 計算加入 padding 後的 frames，並確保不超出邊界
    start_frame = int(max(0, start_sec - pre_pad_sec) * sample_rate)
    end_frame = int(min(total_frames, (end_sec + post_pad_sec) * sample_rate))

    # 只讀取需要的區段，避免長音檔逐段重複全檔解碼
    segment, _ = torchaudio.load(
        wav_path,
        frame_offset=start_frame,
        num_frames=max(0, end_frame - start_frame),
    )

    if normalize:
        # 峰值增益：極小聲段落重試時放大訊號（線性增益不改變訊噪比，
        # 但可避免模型對過低絕對音量直接放棄）
        peak = segment.abs().max()
        if peak > 1e-6:
            segment = segment * min(0.9 / peak.item(), 50.0)

    # 存為暫存檔（失敗時不殘留空檔）
    temp_fd, temp_path = tempfile.mkstemp(suffix=".wav", prefix="vad_seg_")
    os.close(temp_fd)
    try:
        torchaudio.save(temp_path, segment, sample_rate)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise

    return temp_path
