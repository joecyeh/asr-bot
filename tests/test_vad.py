import os
import sys

import numpy as np
import pytest
import soundfile as sf
import torch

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
    sf.write(wav_path, np.zeros(16_000, dtype="float32"), 16_000, subtype="PCM_16")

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


def test_detect_speech_segments_gives_vad_one_16k_float32_channel(monkeypatch, tmp_path):
    """A 48kHz stereo file reaches the VAD model as one 16kHz float32 channel, the mean of left and right."""
    # Half a second; the channel mean is 0.125 in the first half and -0.2 in the second
    stereo = np.empty((24_000, 2), dtype="float32")
    stereo[:12_000] = (0.5, -0.25)
    stereo[12_000:] = (-0.5, 0.1)
    wav_path = str(tmp_path / "stereo.wav")
    sf.write(wav_path, stereo, 48_000, subtype="PCM_16")

    received = {}

    def fake_get_speech_timestamps(waveform, model, **kwargs):
        received["waveform"] = waveform
        received.update(kwargs)
        return []

    monkeypatch.setattr(vad, "load_silero_vad", lambda: None)
    monkeypatch.setattr(vad, "get_speech_timestamps", fake_get_speech_timestamps)

    vad.detect_speech_segments(wav_path, threshold=0.3)

    waveform = received["waveform"]
    assert waveform.dtype == torch.float32
    assert waveform.shape == (8_000,)
    # Away from the resampling filter's edges each half holds its channel mean, at a
    # third of its source position: cutting the waveform short would leave 0.125 throughout
    assert torch.allclose(waveform[500:3_500], torch.tensor(0.125), atol=1e-3)
    assert torch.allclose(waveform[4_500:7_500], torch.tensor(-0.2), atol=1e-3)
    assert received["threshold"] == 0.3
    assert received["sampling_rate"] == 16_000


def test_extract_segment_copies_exactly_the_padded_range(tmp_path):
    """The segment holds the padded range sample for sample, at the source's rate and channel count."""
    sr = 16_000
    frames = 3 * sr
    # Two different 16-bit ramps that change at every sample and are nowhere zero: an
    # offset of one sample, swapped axes or a dropped channel all change the values
    ramp = np.arange(frames) % 30_000 + 1
    source = np.stack([ramp, -ramp], axis=1).astype("int16")
    wav_path = str(tmp_path / "ramp.wav")
    sf.write(wav_path, source, sr, subtype="PCM_16")

    seg_path = vad.extract_segment(
        wav_path, start_sec=1.0, end_sec=2.0, pre_pad_sec=0.25, post_pad_sec=0.5
    )
    try:
        info = sf.info(seg_path)
        segment, _ = sf.read(seg_path, dtype="int16")
    finally:
        os.remove(seg_path)

    assert (info.samplerate, info.channels, info.subtype) == (sr, 2, "PCM_16")
    start, end = int(0.75 * sr), int(2.5 * sr)
    assert np.array_equal(segment, source[start:end])


def test_installed_torch_can_load_the_silero_model():
    """silero-vad loads its model with torch.jit.load, which torch 2.16.0 removed; the
    other tests replace load_silero_vad, so they pass without it"""
    assert hasattr(torch.jit, "load")


def test_extract_segment_interrupted_by_ctrl_c_leaves_no_temp_file(monkeypatch, tmp_path):
    import tempfile

    import src.vad as vad_mod

    src = tmp_path / "in.wav"
    sf.write(str(src), np.zeros(16_000, dtype="float32"), 16_000, subtype="PCM_16")
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(vad_mod.sf, "write", interrupted)

    with pytest.raises(KeyboardInterrupt):
        vad_mod.extract_segment(str(src), 0.2, 0.6)

    assert list(temp.iterdir()) == []
