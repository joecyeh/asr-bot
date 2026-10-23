import os
import sys

import torch
import torchaudio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.vad as vad
from src.vad import SpeechSegment, _merge_speech_segments


def test_merge_speech_segments_respects_gap_and_duration_limits():
    segments = [
        SpeechSegment(0.0, 6.0),
        SpeechSegment(6.2, 12.0),
        SpeechSegment(12.25, 18.0),
        SpeechSegment(18.1, 24.0),
    ]

    merged = _merge_speech_segments(
        segments,
        merge_gap_sec=0.35,
        max_segment_duration_sec=20.0,
    )

    assert merged == [
        SpeechSegment(0.0, 18.0),
        SpeechSegment(18.1, 24.0),
    ]


def test_merge_speech_segments_splits_single_overlong_segment():
    segments = [SpeechSegment(44.0, 147.0)]

    merged = _merge_speech_segments(
        segments,
        merge_gap_sec=0.35,
        max_segment_duration_sec=20.0,
    )

    assert merged == [
        SpeechSegment(44.0, 64.0),
        SpeechSegment(64.0, 84.0),
        SpeechSegment(84.0, 104.0),
        SpeechSegment(104.0, 124.0),
        SpeechSegment(124.0, 144.0),
        SpeechSegment(144.0, 147.0),
    ]


def test_detect_speech_segments_passes_threshold(monkeypatch, tmp_path):
    wav_path = str(tmp_path / "one_sec.wav")
    torchaudio.save(wav_path, torch.zeros(1, 16_000), 16_000)

    captured = {}

    def fake_get_speech_timestamps(waveform, model, **kwargs):
        captured.update(kwargs)
        return [{"start": 0, "end": 16_000}]

    monkeypatch.setattr(vad, "load_silero_vad", lambda: None)
    monkeypatch.setattr(vad, "get_speech_timestamps", fake_get_speech_timestamps)

    segments = vad.detect_speech_segments(
        wav_path, threshold=0.3, max_segment_duration_sec=20.0
    )

    assert captured["threshold"] == 0.3
    # Over-long segments are split by Silero at silences, not cut hard at a fixed length
    assert captured["max_speech_duration_s"] == 20.0
    assert segments == [SpeechSegment(0.0, 1.0)]


def test_extract_segment_reads_partial_range(tmp_path):
    # A 3-second wav with increasing sample values: the first sample cut out equals its start frame
    sr = 16_000
    waveform = torch.arange(3 * sr, dtype=torch.float32).unsqueeze(0) / (3 * sr)
    wav_path = str(tmp_path / "ramp.wav")
    torchaudio.save(wav_path, waveform, sr)

    seg_path = vad.extract_segment(wav_path, start_sec=1.0, end_sec=2.0, pad_sec=0.0)
    try:
        segment, seg_sr = torchaudio.load(seg_path)
        assert seg_sr == sr
        assert segment.shape[1] == sr  # exactly 1 second
        # The start should be the sample at 1.0s (allowing for wav quantization error)
        expected_first = (1.0 * sr) / (3 * sr)
        assert abs(segment[0, 0].item() - expected_first) < 1e-3
    finally:
        os.remove(seg_path)
