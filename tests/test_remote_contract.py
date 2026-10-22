import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.asr_base import ASRSegment
from src.remote_contract import segments_from_json, segments_to_json


def test_segments_round_trip_keeps_text_times_and_speaker():
    segments = [
        ASRSegment(text="你好", start_time=0.0, end_time=1.5, speaker="Speaker 1"),
        ASRSegment(text="嗯", start_time=1.5, end_time=2, speaker="Speaker 2"),
        ASRSegment(text="好", start_time=3.25, end_time=4.0, speaker="Speaker 1"),
    ]

    payload = segments_to_json(segments)

    json.dumps(payload)
    assert all(set(item) == {"text", "start", "end", "speaker"} for item in payload)
    assert all(isinstance(item["start"], float) and isinstance(item["end"], float) for item in payload)
    assert segments_from_json(payload) == segments
