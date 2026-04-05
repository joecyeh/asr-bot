import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
