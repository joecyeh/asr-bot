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
    min_speech_duration_ms: int = 500,
    min_silence_duration_ms: int = 300,
    merge_gap_sec: float = 1.0,
) -> list[SpeechSegment]:
    """
    偵測音訊中的語音段落。

    Args:
        wav_path: WAV 檔案路徑（需為 16kHz mono）。
        min_speech_duration_ms: 最短語音長度（毫秒），短於此的視為噪音。
        min_silence_duration_ms: 最短靜音長度（毫秒），短於此不斷句。
        merge_gap_sec: 合併間距（秒），兩段語音間隔小於此值則合併。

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

    # 載入 Silero VAD 模型
    vad_model = load_silero_vad()

    # 偵測語音時間戳
    timestamps = get_speech_timestamps(
        waveform,
        vad_model,
        sampling_rate=sample_rate,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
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

    # 合併相鄰過近的段落
    merged = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        if seg.start_sec - prev.end_sec <= merge_gap_sec:
            # 合併：延伸前一段的結束時間
            merged[-1] = SpeechSegment(
                start_sec=prev.start_sec,
                end_sec=seg.end_sec,
            )
        else:
            merged.append(seg)

    total_speech = sum(s.duration_sec for s in merged)
    total_audio = waveform.shape[0] / sample_rate

    logger.info(
        f"VAD 偵測完成：{len(merged)} 個語音段落，"
        f"語音 {total_speech:.1f}s / 總長 {total_audio:.1f}s "
        f"（跳過 {total_audio - total_speech:.1f}s 靜音）"
    )

    return merged


def extract_segment(
    wav_path: str,
    start_sec: float,
    end_sec: float,
    pad_sec: float = 0.4,
) -> str:
    """
    從 WAV 檔案擷取指定時間範圍的音訊段落，並加上前後緩衝。

    Args:
        wav_path: 原始 WAV 檔案路徑。
        start_sec: 開始秒數。
        end_sec: 結束秒數。
        pad_sec: 前後額外保留的緩衝時間（秒），避免 VAD 切太緊導致漏字。

    Returns:
        str: 暫存 WAV 檔案路徑。
    """
    waveform, sample_rate = torchaudio.load(wav_path)
    total_frames = waveform.shape[1]

    # 計算加入 padding 後的 frames，並確保不超出邊界
    start_frame = int(max(0, start_sec - pad_sec) * sample_rate)
    end_frame = int(min(total_frames, (end_sec + pad_sec) * sample_rate))

    # 裁切
    segment = waveform[:, start_frame:end_frame]

    # 存為暫存檔
    temp_fd, temp_path = tempfile.mkstemp(suffix=".wav", prefix="vad_seg_")
    os.close(temp_fd)
    torchaudio.save(temp_path, segment, sample_rate)

    return temp_path
