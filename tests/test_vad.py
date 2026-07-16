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

    segments = vad.detect_speech_segments(wav_path, threshold=0.3)

    assert captured["threshold"] == 0.3
    assert segments == [SpeechSegment(0.0, 1.0)]
