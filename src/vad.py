"""
VAD (Voice Activity Detection) module.

Uses Silero VAD to find the speech segments in audio, filtering out silence and noise.
"""

import os
import tempfile
from dataclasses import dataclass

import soundfile as sf
import torch
import torchaudio
from silero_vad import load_silero_vad, get_speech_timestamps

from .logger import get_logger

logger = get_logger(__name__)

# Sample rate Silero VAD requires
_VAD_SAMPLE_RATE = 16_000

# Module-level cache: a warm container does not reload the VAD model for every audio file
_vad_model = None


def _get_vad_model():
    global _vad_model
    if _vad_model is None:
        _vad_model = load_silero_vad()
    return _vad_model


def _read_wav(wav_path: str, start: int = 0, frames: int = -1) -> tuple[torch.Tensor, int]:
    """
    Read frames of a WAV file (all of it by default) as a float32 tensor shaped
    [channels, frames], with its sample rate.

    soundfile reads only the range asked for and needs no FFmpeg libraries.
    """
    data, sample_rate = sf.read(wav_path, start=start, frames=frames, dtype="float32", always_2d=True)
    return torch.from_numpy(data).T.contiguous(), sample_rate


@dataclass
class SpeechSegment:
    """A speech segment."""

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
    Detect the speech segments in audio.

    Args:
        wav_path: Path of the WAV file (must be 16kHz mono).
        threshold: Speech threshold (0~1); lower it for quiet voices (e.g. 0.3).
        min_speech_duration_ms: Shortest speech (ms); anything shorter counts as noise.
        min_silence_duration_ms: Shortest silence (ms); shorter ones do not split speech.
        merge_gap_sec: Merge gap (seconds); speech segments closer than this are merged.
        max_segment_duration_sec: Longest allowed segment in seconds; longer ones are
            split.

    Returns:
        list[SpeechSegment]: The speech segments.
    """
    logger.info(f"Running VAD speech detection: {wav_path}")

    # Load the audio
    waveform, sample_rate = _read_wav(wav_path)

    # Make sure it is mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Make sure it is 16kHz
    if sample_rate != _VAD_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sample_rate, _VAD_SAMPLE_RATE)
        waveform = resampler(waveform)
        sample_rate = _VAD_SAMPLE_RATE

    waveform = waveform.squeeze()

    # Load the Silero VAD model (module-level cache)
    vad_model = _get_vad_model()

    # Detect the speech timestamps.
    # max_speech_duration_s: Silero splits continuous speech longer than the limit at the
    # last silence over 100ms before the limit, and cuts hard before the limit only when
    # there is none, so a blind fixed-length cut does not chop a word in half
    # (_split_long_segments is only a fuse for the hard-cut case).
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
        logger.warning("VAD found no speech segments")
        return []

    # Convert to seconds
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
        f"VAD done: {len(merged)} speech segment(s), "
        f"speech {total_speech:.1f}s / total {total_audio:.1f}s "
        f"(skipping {total_audio - total_speech:.1f}s of silence)"
    )

    return merged


def _merge_speech_segments(
    segments: list[SpeechSegment],
    merge_gap_sec: float,
    max_segment_duration_sec: float,
) -> list[SpeechSegment]:
    """
    Merge segments that are too close together and cap the length of a single segment.

    This keeps the merging across natural pauses while avoiding overly long pieces,
    which would leave the transcript with only a few huge time blocks.
    """
    if not segments:
        return []

    merged = [segments[0]]

    # <=0 always means no length limit, the same as in _split_long_segments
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
    """Cut overly long segments at the fixed limit so no single segment is too large."""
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
    Extract the given time range of a WAV file as an audio segment, with padding
    before and after.

    Args:
        wav_path: Path of the source WAV file.
        start_sec: Start in seconds.
        end_sec: End in seconds.
        pad_sec: Extra padding kept before and after (seconds), used when the
            separate paddings are not given.
        pre_pad_sec: Padding before the start (seconds).
        post_pad_sec: Padding after the end (seconds).
        normalize: Whether to apply peak gain normalization (for retrying quiet
            segments; scales to a 0.9 peak).

    Returns:
        str: Path of the temporary WAV file.
    """
    info = sf.info(wav_path)
    sample_rate = info.samplerate
    total_frames = info.frames

    if pre_pad_sec is None:
        pre_pad_sec = pad_sec
    if post_pad_sec is None:
        post_pad_sec = pad_sec

    # Frames with the padding added, kept within bounds
    start_frame = int(max(0, start_sec - pre_pad_sec) * sample_rate)
    end_frame = int(min(total_frames, (end_sec + post_pad_sec) * sample_rate))

    # Read only the needed range so a long file is not decoded in full for every segment
    segment, _ = _read_wav(wav_path, start=start_frame, frames=max(0, end_frame - start_frame))

    if normalize:
        # Peak gain: amplify very quiet segments on retry (a linear gain does not change
        # the signal-to-noise ratio, but keeps the model from giving up on a very low
        # absolute volume)
        peak = segment.abs().max()
        if peak > 1e-6:
            segment = segment * min(0.9 / peak.item(), 50.0)

    # Save to a temp file (no empty file is left behind on failure, Ctrl-C included)
    temp_fd, temp_path = tempfile.mkstemp(suffix=".wav", prefix="vad_seg_")
    os.close(temp_fd)
    try:
        sf.write(temp_path, segment.T.numpy(), sample_rate, subtype="PCM_16")
    except BaseException:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise

    return temp_path
