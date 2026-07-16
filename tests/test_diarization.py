import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.diarization import SpeakerSegment, _merge_adjacent_same_speaker, run_diarization


def test_merge_adjacent_same_speaker_merges_micro_segments():
    segs = [
        SpeakerSegment("Speaker 1", 0.0, 5.0),
        SpeakerSegment("Speaker 1", 5.2, 5.5),   # 同語者微段,gap 0.2 → 合併
        SpeakerSegment("Speaker 2", 5.6, 8.0),   # 換語者 → 不合併
        SpeakerSegment("Speaker 2", 9.5, 12.0),  # gap 1.5 > 0.6 → 不合併
    ]
    merged = _merge_adjacent_same_speaker(segs)
    assert len(merged) == 3
    assert merged[0] == SpeakerSegment("Speaker 1", 0.0, 5.5)
    assert merged[1].speaker == "Speaker 2"


def test_merge_respects_max_duration():
    segs = [
        SpeakerSegment("Speaker 1", 0.0, 19.0),
        SpeakerSegment("Speaker 1", 19.2, 25.0),  # 合併後 25s > 20s → 不合併
    ]
    merged = _merge_adjacent_same_speaker(segs)
    assert len(merged) == 2


def test_run_diarization_parses_runner_json(monkeypatch, tmp_path):
    import src.diarization as diar

    fake_python = tmp_path / "python"
    fake_python.write_text("")

    class FakeProc:
        returncode = 0
        stdout = 'noise\n{"turns": [{"speaker": "Speaker 1", "start": 0.5, "end": 3.0}]}\n'
        stderr = ""

    monkeypatch.setattr(diar.subprocess, "run", lambda *a, **k: FakeProc())
    segs = run_diarization("x.wav", hf_token="tok", diar_python=str(fake_python))
    assert segs == [SpeakerSegment("Speaker 1", 0.5, 3.0)]


def test_run_diarization_requires_token_and_python(tmp_path):
    with pytest.raises(ValueError, match="Token"):
        run_diarization("x.wav", hf_token="", diar_python="/usr/bin/python3")
    with pytest.raises(ValueError, match="DIAR_PYTHON"):
        run_diarization("x.wav", hf_token="tok", diar_python=str(tmp_path / "nope"))


def test_run_diarization_raises_on_runner_failure(monkeypatch, tmp_path):
    import src.diarization as diar

    fake_python = tmp_path / "python"
    fake_python.write_text("")

    class FakeProc:
        returncode = 1
        stdout = ""
        stderr = "CUDA error: something"

    monkeypatch.setattr(diar.subprocess, "run", lambda *a, **k: FakeProc())
    with pytest.raises(RuntimeError, match="語者分離子行程失敗"):
        run_diarization("x.wav", hf_token="tok", diar_python=str(fake_python))
