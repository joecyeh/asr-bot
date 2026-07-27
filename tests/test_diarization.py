import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.diarization import (
    SpeakerSegment,
    _merge_adjacent_same_speaker,
    _split_overlong,
    run_diarization,
)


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


def test_split_overlong_single_600s_segment():
    """單段 600s → 30 段 × 20s,繼承語者,時間軸連續無縫。"""
    out = _split_overlong([SpeakerSegment("Speaker 1", 0.0, 600.0)], 20.0)
    assert len(out) == 30
    assert all(s.speaker == "Speaker 1" for s in out)
    assert all(abs(s.duration_sec - 20.0) < 1e-6 for s in out)
    assert out[0].start_sec == 0.0
    assert out[-1].end_sec == 600.0
    for a, b in zip(out, out[1:]):
        assert a.end_sec == b.start_sec


def test_split_slightly_over_splits_evenly():
    """21s 均分成 2×10.5s,不切出 20s+1s 的畸形尾巴。"""
    out = _split_overlong([SpeakerSegment("Speaker 1", 10.0, 31.0)], 20.0)
    assert len(out) == 2
    assert abs(out[0].duration_sec - 10.5) < 1e-6
    assert abs(out[1].duration_sec - 10.5) < 1e-6
    assert out[1].end_sec == 31.0


def test_split_leaves_short_segments_untouched():
    segs = [
        SpeakerSegment("Speaker 1", 0.0, 8.0),
        SpeakerSegment("Speaker 2", 8.0, 27.9),  # 19.9s,未超限
    ]
    assert _split_overlong(segs, 20.0) == segs


def test_run_diarization_splits_overlong_turns(monkeypatch, tmp_path):
    """pyannote 回單段 600s 時,run_diarization 輸出的每段都不超過上限。"""
    import src.diarization as diar

    fake_python = tmp_path / "python"
    fake_python.write_text("")

    class FakeProc:
        returncode = 0
        stdout = '{"turns": [{"speaker": "Speaker 1", "start": 0.0, "end": 600.0}]}\n'
        stderr = ""

    monkeypatch.setattr(diar.subprocess, "run", lambda *a, **k: FakeProc())
    segs = run_diarization("x.wav", hf_token="tok", diar_python=str(fake_python))
    assert len(segs) == 30
    assert all(s.duration_sec <= 20.0 + 1e-6 for s in segs)


def test_run_diarization_respects_merge_gap_param(monkeypatch, tmp_path):
    """merge_gap_sec 參數要真的生效(config 的 VAD_MERGE_GAP_SEC 接得上)。"""
    import src.diarization as diar

    fake_python = tmp_path / "python"
    fake_python.write_text("")

    class FakeProc:
        returncode = 0
        stdout = (
            '{"turns": [{"speaker": "Speaker 1", "start": 0.0, "end": 5.0},'
            ' {"speaker": "Speaker 1", "start": 5.4, "end": 6.0}]}\n'
        )
        stderr = ""

    monkeypatch.setattr(diar.subprocess, "run", lambda *a, **k: FakeProc())
    # gap 0.4:預設 0.6 → 合併成 1 段
    merged = run_diarization("x.wav", hf_token="tok", diar_python=str(fake_python))
    assert len(merged) == 1
    # 指定 0.35 → 不合併
    kept = run_diarization(
        "x.wav", hf_token="tok", diar_python=str(fake_python), merge_gap_sec=0.35
    )
    assert len(kept) == 2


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


def test_split_overlong_zero_means_no_split():
    """max_duration_sec<=0 = 無上限(與 vad.py 語意一致),不得除以零。"""
    segs = [SpeakerSegment("Speaker 1", 0.0, 600.0)]
    assert _split_overlong(segs, 0.0) == segs
    assert _split_overlong(segs, -1.0) == segs
