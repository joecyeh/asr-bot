"""Behavior contract tests for audio conversion (regression guard for the ffmpeg streaming rewrite)."""
import glob
import json
import os
import subprocess
import sys
import tempfile
import wave

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.audio_utils import (
    DamagedAudioError,
    cleanup_temp_files,
    convert_to_wav,
    convert_to_wav_hq,
    is_supported_audio,
    is_video_file,
)


@pytest.fixture
def tone_m4a(tmp_path):
    """A 2-second 440Hz stereo m4a test file."""
    p = tmp_path / "tone.m4a"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
            "-t", "2", "-ac", "2", "-c:a", "aac", str(p),
        ],
        check=True,
    )
    return str(p)


def _wav_props(path):
    with wave.open(path, "rb") as w:
        return {
            "channels": w.getnchannels(),
            "rate": w.getframerate(),
            "duration": w.getnframes() / w.getframerate(),
            "sample_width": w.getsampwidth(),
        }


def test_convert_to_wav_16k_mono(tone_m4a):
    out = convert_to_wav(tone_m4a)
    try:
        props = _wav_props(out)
        assert props["channels"] == 1
        assert props["rate"] == 16000
        assert abs(props["duration"] - 2.0) < 0.2
    finally:
        cleanup_temp_files(out)


def test_convert_to_wav_hq_44k_stereo(tone_m4a):
    out = convert_to_wav_hq(tone_m4a)
    try:
        props = _wav_props(out)
        assert props["channels"] == 2
        assert props["rate"] == 44100
        assert abs(props["duration"] - 2.0) < 0.2
    finally:
        cleanup_temp_files(out)


def _tone_wav(path, rate, channels):
    """Write a 2-second 440Hz 16-bit PCM WAV at the given rate and channel count."""
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={rate}",
            "-t", "2", "-ac", str(channels), "-c:a", "pcm_s16le", str(path),
        ],
        check=True,
    )
    return path


def test_convert_to_wav_converts_wav_input_to_a_new_file(tmp_path):
    """A .wav input is converted like any other format, and the original stays as it was."""
    src = _tone_wav(tmp_path / "a.wav", rate=48000, channels=2)
    before = src.read_bytes()

    out = convert_to_wav(str(src))

    assert out != str(src)
    try:
        assert _wav_props(out) == {
            "channels": 1, "rate": 16000, "duration": pytest.approx(2.0, abs=0.01), "sample_width": 2,
        }
    finally:
        cleanup_temp_files(out)
    assert src.read_bytes() == before


def test_convert_to_wav_refuses_to_write_over_its_input(tmp_path):
    """An output path that is the input file is refused, leaving the input untouched."""
    src = _tone_wav(tmp_path / "a.wav", rate=48000, channels=2)
    before = src.read_bytes()

    with pytest.raises(ValueError):
        convert_to_wav(str(src), output_dir=str(tmp_path))

    assert src.read_bytes() == before


def test_convert_to_wav_raises_on_garbage_wav(tmp_path):
    """A .wav that is not audio fails the conversion and leaves no output file."""
    p = tmp_path / "junk.wav"
    p.write_bytes(b"not audio at all")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with pytest.raises(RuntimeError):
        convert_to_wav(str(p), output_dir=str(out_dir))

    assert list(out_dir.iterdir()) == []


def test_convert_to_wav_raises_on_garbage(tmp_path):
    """A broken file must raise, never produce an empty wav that looks like success."""
    p = tmp_path / "junk.m4a"
    p.write_bytes(b"not audio at all")
    with pytest.raises(Exception):
        convert_to_wav(str(p))


def _synth_audio(path, seconds, *codec_args):
    """Synthesize a 440Hz tone; codec_args pick the codec and container (default: by the extension)."""
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            *codec_args, str(path),
        ],
        check=True,
    )
    return str(path)


def _asr_dirs():
    return set(glob.glob(os.path.join(tempfile.gettempdir(), "asr_*")))


@pytest.mark.parametrize("convert", [convert_to_wav, convert_to_wav_hq])
def test_playlists_disguised_as_audio_are_refused(tmp_path, dash_manifest, convert):
    """A DASH or ffconcat list named .mp3 fails the conversion; the files it lists are not read."""
    target = _synth_audio(tmp_path / "target.m4a", 5, "-c:a", "aac")
    _synth_audio(tmp_path / "other.wav", 5)
    dash = tmp_path / "a.mp3"
    dash.write_text(dash_manifest(target))
    concat = tmp_path / "b.mp3"
    concat.write_text("ffconcat version 1.0\nfile other.wav\n")
    before = _asr_dirs()

    for playlist in (dash, concat):
        with pytest.raises(RuntimeError) as exc:
            convert(str(playlist))
        assert not isinstance(exc.value, DamagedAudioError)

    assert _asr_dirs() == before


@pytest.mark.parametrize("convert", [convert_to_wav, convert_to_wav_hq])
def test_audio_under_another_formats_extension_still_converts(tmp_path, convert):
    """The demuxer is picked by content: Ogg Opus named .mp3, WAV named .m4a and m4a named .ogg all convert."""
    samples = [
        _synth_audio(tmp_path / "a.mp3", 3, "-c:a", "libopus", "-f", "ogg"),
        _synth_audio(tmp_path / "b.m4a", 3, "-f", "wav"),
        _synth_audio(tmp_path / "c.ogg", 3, "-c:a", "aac", "-f", "ipod"),
    ]
    for sample in samples:
        out = convert(sample)
        try:
            assert _wav_props(out)["duration"] == pytest.approx(3.0, abs=0.1)
            assert out.damage == ""
        finally:
            cleanup_temp_files(out)


def test_every_extraction_demuxer_is_an_audio_input_format():
    """An extracted track keeps its source container, so the GPU-side conversion must accept each of them."""
    import src.audio_utils as au

    assert set(au._SOURCE_FORMATS.split(",")) <= set(au.AUDIO_INPUT_FORMATS.split(","))


# --- Damaged audio: what the conversion reports ---


def _stereo_m4a(path, seconds):
    """A 440Hz 44.1kHz stereo m4a of the given length, made like tone_m4a (moov at the end)."""
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
            "-t", str(seconds), "-ac", "2", "-c:a", "aac", str(path),
        ],
        check=True,
    )
    return str(path)


def _zeroed(path, start, end):
    """A copy of the file with the bytes between two fractions of its length set to 0."""
    data = bytearray(open(path, "rb").read())
    first, last = int(len(data) * start), int(len(data) * end)
    data[first:last] = bytes(last - first)
    out = os.path.join(os.path.dirname(path), "zeroed_" + os.path.basename(path))
    with open(out, "wb") as f:
        f.write(data)
    return out


def _truncated(path, fraction):
    """A copy of the file cut to the given fraction of its length."""
    data = open(path, "rb").read()
    out = os.path.join(os.path.dirname(path), "cut_" + os.path.basename(path))
    with open(out, "wb") as f:
        f.write(data[: int(len(data) * fraction)])
    return out


def _converted_duration(convert, path):
    out = convert(path)
    try:
        return _wav_props(out)["duration"]
    finally:
        cleanup_temp_files(out)


@pytest.mark.parametrize("convert", [convert_to_wav, convert_to_wav_hq])
def test_zeroed_middle_of_an_m4a_still_converts_and_is_reported(tone_m4a, convert):
    """ffmpeg skips the unreadable tenth and exits 0: the WAV is returned with the reason, as long as the intact file's."""
    intact = convert(tone_m4a)
    try:
        assert intact.damage == "" and intact.gaps == []
        intact_duration = _wav_props(intact)["duration"]
    finally:
        cleanup_temp_files(intact)

    out = convert(_zeroed(tone_m4a, 0.45, 0.55))
    try:
        assert isinstance(out, str) and os.path.isfile(out)
        assert "Invalid data found" in out.damage
        assert out.gaps == []  # the hole is shorter than a second
        assert _wav_props(out)["duration"] == pytest.approx(intact_duration, abs=0.05)
    finally:
        cleanup_temp_files(out)


def test_truncated_m4a_is_unreadable_and_leaves_no_output(tone_m4a):
    before = _asr_dirs()

    with pytest.raises(DamagedAudioError, match="moov atom not found"):
        convert_to_wav(_truncated(tone_m4a, 0.7))

    assert _asr_dirs() == before


def _fake_ffmpeg(monkeypatch, *runs):
    """
    Replace subprocess.run: call n gets runs[n] = (exit code, stderr[, stdout]), the last
    entry repeating, and writes a few bytes to its .wav or .nut output as ffmpeg would.
    Returns the commands.
    """
    import src.audio_utils as au

    cmds = []

    def fake_run(cmd, **kw):
        code, stderr, *stdout = runs[min(len(cmds), len(runs) - 1)]
        cmds.append(cmd)
        output = next(arg for flag, arg in zip(cmd, cmd[1:]) if flag != "-i" and arg.endswith((".wav", ".nut")))
        with open(output, "wb") as f:
            f.write(b"partial")
        return subprocess.CompletedProcess(cmd, code, stdout=stdout[0] if stdout else "", stderr=stderr)

    monkeypatch.setattr(au.subprocess, "run", fake_run)
    return cmds


def _not_a_wav(tmp_path):
    src = tmp_path / "a.mp3"
    src.write_bytes(b"not a wav")
    return str(src)


@pytest.mark.parametrize(
    "stderr, runs",
    [("", 1), ("[mp3float @ 0x1] Header missing", 3)],
)
def test_exit_0_is_damage_only_when_stderr_has_content(monkeypatch, tmp_path, stderr, runs):
    cmds = _fake_ffmpeg(monkeypatch, (0, stderr))

    out = convert_to_wav(_not_a_wav(tmp_path), output_dir=str(tmp_path))

    assert out.damage == stderr
    assert len(cmds) == runs


@pytest.mark.parametrize(
    "code, stderr, damaged",
    [
        (183, "moov atom not found", True),
        (69, "Invalid data found when processing input", True),
        (228, "No space left on device", False),
        (234, "Error opening input files: Invalid argument", False),
    ],
)
def test_only_exit_183_and_69_mean_unreadable_audio(monkeypatch, tmp_path, code, stderr, damaged):
    cmds = _fake_ffmpeg(monkeypatch, (code, stderr))

    with pytest.raises(RuntimeError, match=stderr) as exc:
        convert_to_wav(_not_a_wav(tmp_path), output_dir=str(tmp_path))

    assert isinstance(exc.value, DamagedAudioError) == damaged
    assert len(cmds) == 1


@pytest.mark.parametrize("convert", [convert_to_wav, convert_to_wav_hq])
def test_hole_in_an_m4a_is_filled_with_silence_and_located(tmp_path, convert):
    """A quarter of a 12-second m4a zeroed: the output keeps the full length and the hole is listed once."""
    intact = _stereo_m4a(tmp_path / "long.m4a", 12)

    out = convert(_zeroed(intact, 0.40, 0.65))
    try:
        assert out.damage
        [(start, end)] = out.gaps
        assert 4 <= start <= 6 and 7 <= end <= 9
        # Without the silence the output would be about 3 seconds short
        assert _wav_props(out)["duration"] == pytest.approx(_converted_duration(convert, intact), abs=0.1)
    finally:
        cleanup_temp_files(out)


def _packets(path):
    """(offset, size) of each audio packet of the file."""
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "packet=pos,size", "-of", "json", path],
        capture_output=True, text=True, check=True,
    )
    return [(int(packet["pos"]), int(packet["size"])) for packet in json.loads(proc.stdout)["packets"]]


def _silences(path):
    """(start, end) seconds of each stretch of a 16-bit WAV with no sound for 0.1 s or more."""
    with wave.open(path, "rb") as w:
        block = w.getframerate() * w.getnchannels() // 100  # 10 ms
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    loud = np.abs(samples[: len(samples) // block * block].reshape(-1, block)).max(axis=1) >= 300
    edges = [-1, *np.flatnonzero(loud), len(loud)]
    return [((a + 1) / 100, b / 100) for a, b in zip(edges, edges[1:]) if b - a > 10]


def _mono_m4a_with_a_stereo_packet_in_a_hole(tmp_path, first):
    """
    A 12-second mono m4a of a steady tone with 60 packets (1.4 s) zeroed, one of them
    replaced by a stereo packet. Returns (intact, damaged).
    """
    intact = _synth_audio(tmp_path / "intact.m4a", 12, "-ar", "44100", "-ac", "1", "-c:a", "aac")
    other = str(tmp_path / "other.m4a")  # silence: its packets are small enough to fit in
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-t", "1"]
        + ["-c:a", "aac", other],
        check=True,
    )
    data = bytearray(open(intact, "rb").read())
    hole = _packets(intact)[first : first + 60]
    for offset, size in hole:
        data[offset : offset + size] = bytes(size)
    offset, size = _packets(other)[20]
    packet = open(other, "rb").read()[offset : offset + size]
    assert len(packet) <= hole[30][1]
    data[hole[30][0] : hole[30][0] + len(packet)] = packet
    damaged = tmp_path / "damaged.m4a"
    damaged.write_bytes(data)
    return intact, str(damaged)


@pytest.mark.parametrize("first", [0, 215])
@pytest.mark.parametrize("convert", [convert_to_wav, convert_to_wav_hq])
def test_sound_after_a_hole_with_a_stereo_frame_in_it_keeps_its_time(tmp_path, convert, first):
    """Silence fills the hole, at the start or from 5.0 s, and nothing else: the tone after it is where it was."""
    intact, damaged = _mono_m4a_with_a_stereo_packet_in_a_hole(tmp_path, first)
    start = first * 1024 / 44100  # a packet holds 1024 samples

    out = convert(damaged)
    try:
        # Filling while decoding starts from 0 again at the stereo frame: the hole from
        # 5.0 s got 5 more seconds of silence
        assert _silences(out) == [pytest.approx((start, start + 1.4), abs=0.1)]
        assert out.gaps == [pytest.approx((start, start + 1.4), abs=0.1)]
        assert _wav_props(out)["duration"] == pytest.approx(_converted_duration(convert, intact), abs=0.1)
        assert os.listdir(os.path.dirname(out)) == [os.path.basename(out)]  # the temp file is gone
    finally:
        cleanup_temp_files(out)


def _framecrc(*frames):
    """framecrc text in milliseconds for (pts, duration) audio frames; a third value marks exact zeros."""
    rows = [
        f"0, {pts}, {pts}, {duration}, 0, {'0x00000000' if zeros else '0x1234abcd'}" for pts, duration, *zeros in frames
    ]
    return "\n".join(["#software: Lavf", "#tb 0: 1/1000", "#media_type 0: audio", *rows]) + "\n"


def test_gaps_are_merged_and_short_ones_dropped(monkeypatch, tmp_path):
    """
    The leading 1.5 s is listed; a 0.05 s step is no gap; two 0.6 s gaps 0.3 s apart
    merge into one; gaps of 0.6-0.8 s that stay apart are not listed.
    """
    import src.audio_utils as au

    frames = _framecrc((1500, 500), (2050, 950), (3600, 300), (4500, 700), (6000, 1000), (7600, 700), (9000, 500))
    cmds = _fake_ffmpeg(monkeypatch, (0, "first run: Header missing"), (0, "second run", frames), (0, "third run"))

    out = convert_to_wav(_not_a_wav(tmp_path), output_dir=str(tmp_path))

    assert out.gaps == [pytest.approx((0.0, 1.5), abs=0.001), pytest.approx((3.0, 4.5), abs=0.001)]
    assert "first run" in out.damage
    assert len(cmds) == 3 and all("-nostdin" in cmd for cmd in cmds)
    for cmd in cmds[:2]:
        allowed = cmd.index("-format_whitelist")
        assert cmd[allowed + 1] == au.AUDIO_INPUT_FORMATS and allowed < cmd.index("-i")
    # The last run reads only the temp file the second one wrote, as NUT and nothing else
    source = cmds[2].index("-i")
    assert cmds[2][source - 2 : source] == ["-f", "nut"] and cmds[2][source + 1] in cmds[1]


@pytest.mark.parametrize(
    "frames, gaps",
    [
        # After the hole ffmpeg's AAC decoder can go on with zeros: that sound is lost too
        ([(0, 5000), (6400, 5600, "zeros")], [(5.0, 12.0)]),
        # A pause of true digital silence, with sound after it, is not damage
        ([(0, 2000), (2000, 3000, "zeros"), (5000, 1000)], []),
        # Two holes under 1 s with little sound between them, the second one zeros to the end
        ([(0, 1000), (1650, 200), (1850, 650, "zeros")], [(1.0, 2.5)]),
    ],
)
def test_only_zeros_up_to_the_end_count_as_unreadable(monkeypatch, tmp_path, frames, gaps):
    _fake_ffmpeg(monkeypatch, (0, "Header missing"), (0, "", _framecrc(*frames)), (0, ""))

    assert convert_to_wav(_not_a_wav(tmp_path), output_dir=str(tmp_path)).gaps == [
        pytest.approx(gap, abs=0.001) for gap in gaps
    ]


@pytest.mark.parametrize("ok_runs", [1, 2])
@pytest.mark.parametrize(
    "code, stderr, damaged",
    [(228, "No space left on device", False), (183, "moov atom not found", True)],
)
def test_failed_later_run_fails_the_conversion_and_leaves_no_output(
    monkeypatch, tmp_path, ok_runs, code, stderr, damaged
):
    """The decoding run or the last run fails: neither the output nor the temp file stays."""
    _fake_ffmpeg(monkeypatch, *[(0, "Header missing")] * ok_runs, (code, stderr))
    before = _asr_dirs()

    with pytest.raises(RuntimeError) as exc:
        convert_to_wav(_not_a_wav(tmp_path))

    assert isinstance(exc.value, DamagedAudioError) == damaged
    assert _asr_dirs() == before


def _pcm_wav(path, seconds):
    """A 440Hz 44.1kHz 16-bit mono WAV written by ffmpeg."""
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
            "-t", str(seconds), "-ac", "1", "-c:a", "pcm_s16le", str(path),
        ],
        check=True,
    )
    return path


@pytest.mark.parametrize("convert", [convert_to_wav, convert_to_wav_hq])
def test_wav_shorter_than_its_header_says_is_reported(tmp_path, convert):
    """ffmpeg reads a shortened PCM file without a word; the RIFF length gives it away."""
    data = _pcm_wav(tmp_path / "full.wav", 8).read_bytes()
    cut = tmp_path / "cut.wav"
    cut.write_bytes(data[:180_224])  # a multiple of 4 KiB, on a sample boundary
    middle, tenth = len(data) // 2 // 2 * 2, len(data) // 10 // 2 * 2
    holed = tmp_path / "holed.wav"
    holed.write_bytes(data[:middle] + data[middle + tenth:])
    # Cut inside a sample: ffmpeg does complain here, and the length must still be named
    odd = tmp_path / "odd.wav"
    odd.write_bytes(data[:-301])

    for sample in (cut, holed, odd):
        out = convert(str(sample))
        try:
            assert os.path.isfile(out)
            assert str(len(data) - 8) in out.damage and str(sample.stat().st_size) in out.damage
            assert out.gaps == []
        finally:
            cleanup_temp_files(out)


def test_complete_and_unknown_length_wavs_are_not_reported(tmp_path):
    full = _pcm_wav(tmp_path / "full.wav", 8)
    padded = tmp_path / "padded.wav"
    padded.write_bytes(full.read_bytes() + bytes(1024))
    samples = [(full, 8), (padded, 8)]
    for name, length_field in (("streamed.wav", b"\xff\xff\xff\xff"), ("zero.wav", bytes(4))):
        # The wave module writes a plain 44-byte header: RIFF length at 4, data length at 40
        data = bytearray(open(_silent_wav(tmp_path / name, 16_000, 2), "rb").read())
        data[4:8] = data[40:44] = length_field
        (tmp_path / name).write_bytes(data)
        samples.append((tmp_path / name, 2))

    for sample, seconds in samples:
        out = convert_to_wav(str(sample))
        try:
            assert out.damage == ""
            props = _wav_props(out)
            assert (props["channels"], props["rate"]) == (1, 16000)
            assert props["duration"] == pytest.approx(seconds, abs=0.05)
        finally:
            cleanup_temp_files(out)


def _silent_wav(path, rate, seconds):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(2 * int(rate * seconds)))
    return str(path)


def test_validate_wav_output_accepts_a_16k_file_of_the_expected_length(tmp_path):
    import src.audio_utils as au

    au._validate_wav_output(_silent_wav(tmp_path / "ok.wav", 16_000, 10.0), expect_duration_sec=10.0)


@pytest.mark.parametrize(
    "rate, seconds, expected, reason",
    [
        (8_000, 10.0, 10.0, "sample rate"),
        (16_000, 5.0, 10.0, "length"),
        (16_000, None, 10.0, "missing or empty"),  # a zero-byte file
        # Only a WAV header: 0 seconds is within the 2-second tolerance of a short input
        (16_000, 0.0, 1.5, "no samples"),
    ],
)
def test_validate_wav_output_rejects_a_wrong_rate_length_or_empty_file(tmp_path, rate, seconds, expected, reason):
    import src.audio_utils as au

    path = _silent_wav(tmp_path / "bad.wav", rate, seconds or 0)
    if seconds is None:
        open(path, "wb").close()

    with pytest.raises(RuntimeError, match=reason):
        au._validate_wav_output(path, expect_duration_sec=expected)


def test_separate_vocals_logs_the_model_the_runner_loaded(monkeypatch, tmp_path, caplog):
    """A successful separation logs the model the runner reports, so a fallback model shows in the log."""
    import src.audio_utils as au

    hq = _silent_wav(tmp_path / "hq.wav", 44_100, 3.0)

    class _Done:
        returncode = 0
        stdout = '{"ok": true}\n'
        stderr = "[vocal_separate] model: htdemucs_ft\n[vocal_separate] chunk 1 (0s / 3s)\n"

    def fake_run(cmd, **kwargs):
        for flag in ("--out-mix", "--out-original"):
            _silent_wav(cmd[cmd.index(flag) + 1], 16_000, 3.0)
        return _Done()

    monkeypatch.setattr(au.subprocess, "run", fake_run)
    au.logger.addHandler(caplog.handler)  # project loggers do not propagate
    try:
        outputs = au.separate_vocals(hq, "python")
    finally:
        au.logger.removeHandler(caplog.handler)
    cleanup_temp_files(*outputs)

    assert "htdemucs_ft" in caplog.text


def test_ffmpeg_convert_has_timeout(monkeypatch, tmp_path):
    """The conversion subprocess must have a timeout, so a hung ffmpeg never holds the transcription lock forever."""
    import src.audio_utils as au

    captured = {}

    class _P:
        returncode = 0
        stderr = ""

    def fake_run(cmd, **kw):
        captured.update(kw)
        return _P()

    monkeypatch.setattr(au.subprocess, "run", fake_run)
    au._ffmpeg_convert("in.m4a", str(tmp_path / "out.wav"), channels=1, rate=16000)
    assert captured.get("timeout") and captured["timeout"] > 0


def test_convert_cleans_partial_output_on_keyboard_interrupt(monkeypatch, tmp_path):
    """Ctrl-C (KeyboardInterrupt) must also clean up the partly written wav and the empty temp directory."""
    import src.audio_utils as au

    created = {}
    real_mkdtemp = au.tempfile.mkdtemp

    def spy_mkdtemp(**kw):
        d = real_mkdtemp(**kw)
        created["dir"] = d
        return d

    def fake_convert(inp, outp, channels, rate, cancel_event=None):
        with open(outp, "w") as f:
            f.write("partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(au.tempfile, "mkdtemp", spy_mkdtemp)
    monkeypatch.setattr(au, "_ffmpeg_convert", fake_convert)

    src_file = tmp_path / "a.m4a"
    src_file.write_bytes(b"x")
    with pytest.raises(KeyboardInterrupt):
        au.convert_to_wav(str(src_file))
    assert not os.path.exists(created["dir"])  # both the partial output and the empty directory are removed


@pytest.mark.parametrize(
    "path",
    [
        "IMG_9269.MOV", "clip.mp4", "/a/b/錄影.m4v", "talk.3gp", "x.webm", "x.mkv", "00001.MTS",
        "x.m2ts", "x.avi", "x.wmv", "x.mpg", "x.mpeg",
    ],
)
def test_is_video_file_matches_video_extensions_case_insensitively(path):
    assert is_video_file(path)


def test_is_video_file_rejects_audio_and_other_files():
    for path in ("voice.ogg", "會議.m4a", "notes.pdf", "noext", "app.ts", "old.flv"):
        assert not is_video_file(path), path
    assert not is_supported_audio("IMG_9269.mov")


# Captured `ffmpeg -hide_banner -codecs` excerpt (ffmpeg 6.1.1)
CODECS_OUTPUT = """Codecs:
 D..... = Decoding supported
 .E.... = Encoding supported
 ..V... = Video codec
 ..A... = Audio codec
 ..S... = Subtitle codec
 ..D... = Data codec
 ..T... = Attachment codec
 ...I.. = Intra frame-only codec
 ....L. = Lossy compression
 .....S = Lossless compression
 -------
 DEV.LS h264                 H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10 (decoders: h264 h264_v4l2m2m)
 DEAIL. aac                  AAC (Advanced Audio Coding) (decoders: aac aac_fixed)
 D.AIL. amr_nb               AMR-NB (Adaptive Multi-Rate NarrowBand) (decoders: amrnb)
 DEAILS dts                  DCA (DTS Coherent Acoustics) (decoders: dca) (encoders: dca)
 DEAI.S pcm_bluray           PCM signed 16|20|24-bit big-endian for Blu-ray media
 DEAIL. adpcm_ima_qt         ADPCM IMA QuickTime
 ..A.L. ac4                  AC-4
 .EAI.. sonicls              Sonic lossless
 DES... subrip               SubRip subtitle
"""


@pytest.fixture
def reset_codecs_cache(monkeypatch):
    """Start from an empty cache; monkeypatch restores the previous value afterwards."""
    import src.audio_utils as au

    monkeypatch.setattr(au, "_DECODABLE_AUDIO_CODECS", None)


def test_ffmpeg_decodable_audio_codecs_parses_codecs_lines_and_caches(monkeypatch, reset_codecs_cache):
    import src.audio_utils as au

    calls = []

    def fake_run(cmd, **kw):
        calls.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, 0, stdout=CODECS_OUTPUT, stderr="")

    monkeypatch.setattr(au.subprocess, "run", fake_run)
    first = au.ffmpeg_decodable_audio_codecs()
    second = au.ffmpeg_decodable_audio_codecs()
    for codecs in (first, second):
        assert {"aac", "amr_nb", "dts", "pcm_bluray", "adpcm_ima_qt"} <= codecs
        assert not codecs & {"h264", "subrip", "ac4", "sonicls"}
    assert len(calls) == 1
    assert calls[0][0] == ["ffmpeg", "-hide_banner", "-codecs"]
    assert calls[0][1]["timeout"] == au._FFMPEG_TIMEOUT_SEC


CODECS = frozenset({"aac", "pcm_s16le", "opus"})

# ffprobe -show_streams -of json of data/IMG_9269.mov (iPhone; stream 2 is spatial audio
# with no codec_name)
IPHONE_STREAMS = [
    {"index": 0, "codec_name": "h264", "codec_type": "video"},
    {"index": 1, "codec_name": "aac", "codec_type": "audio", "channels": 2},
    {"index": 2, "codec_type": "audio", "codec_tag_string": "apac", "channels": 4},
]


def test_pick_audio_stream_takes_the_aac_track_of_the_iphone_sample():
    from src.audio_utils import pick_audio_stream

    assert pick_audio_stream(IPHONE_STREAMS, CODECS) == (1, "aac")


def test_pick_audio_stream_accepts_amr_and_dts_by_codec_name(monkeypatch, reset_codecs_cache):
    import src.audio_utils as au

    monkeypatch.setattr(
        au.subprocess, "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=CODECS_OUTPUT, stderr=""),
    )
    codecs = au.ffmpeg_decodable_audio_codecs()
    amr = [
        {"index": 0, "codec_name": "h263", "codec_type": "video"},
        {"index": 1, "codec_name": "amr_nb", "codec_type": "audio", "channels": 1},
    ]
    dts = [
        {"index": 0, "codec_name": "h264", "codec_type": "video"},
        {"index": 1, "codec_name": "dts", "codec_type": "audio", "channels": 6},
    ]
    assert au.pick_audio_stream(amr, codecs) == (1, "amr_nb")
    assert au.pick_audio_stream(dts, codecs) == (1, "dts")


def test_pick_audio_stream_skips_codecs_the_local_ffmpeg_cannot_decode():
    from src.audio_utils import pick_audio_stream

    streams = [
        {"index": 1, "codec_name": "ac4", "codec_type": "audio", "channels": 6},
        {"index": 2, "codec_name": "aac", "codec_type": "audio", "channels": 2},
    ]
    assert pick_audio_stream(streams, CODECS) == (2, "aac")


@pytest.mark.parametrize("bad_name", ["unknown", "none"])
def test_pick_audio_stream_skips_unknown_and_none_codecs(bad_name):
    from src.audio_utils import pick_audio_stream

    streams = [
        {"index": 1, "codec_name": bad_name, "codec_type": "audio", "channels": 6},
        {"index": 2, "codec_name": "aac", "codec_type": "audio", "channels": 2},
    ]
    assert pick_audio_stream(streams, CODECS) == (2, "aac")


def test_pick_audio_stream_prefers_lowest_index_not_most_channels():
    from src.audio_utils import pick_audio_stream

    streams = [
        {"index": 1, "codec_name": "aac", "codec_type": "audio", "channels": 1},
        {"index": 2, "codec_name": "pcm_s16le", "codec_type": "audio", "channels": 6},
    ]
    assert pick_audio_stream(streams, CODECS) == (1, "aac")


def test_pick_audio_stream_single_audio_only_stream():
    from src.audio_utils import pick_audio_stream

    assert pick_audio_stream([{"index": 0, "codec_name": "aac", "codec_type": "audio"}], CODECS) == (0, "aac")


def test_pick_audio_stream_raises_without_audio_streams():
    from src.audio_utils import NoAudioTrackError, pick_audio_stream

    with pytest.raises(NoAudioTrackError):
        pick_audio_stream([{"index": 0, "codec_name": "h264", "codec_type": "video"}], CODECS)


def test_pick_audio_stream_raises_when_no_track_is_decodable():
    from src.audio_utils import NoAudioTrackError, pick_audio_stream

    streams = [
        {"index": 0, "codec_name": "h264", "codec_type": "video"},
        {"index": 1, "codec_type": "audio", "codec_tag_string": "apac", "channels": 4},
        {"index": 2, "codec_name": "ac4", "codec_type": "audio", "channels": 6},
    ]
    with pytest.raises(NoAudioTrackError) as exc:
        pick_audio_stream(streams, CODECS)
    assert "apac" in str(exc.value) and "ac4" in str(exc.value)


def _synth_video(tmp_path, name, acodec=None, vcodec="libx264", extra=()):
    """Synthesize a 1-second test video with ffmpeg lavfi; acodec=None makes it silent."""
    out = tmp_path / name
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=1:size=160x120:rate=10"]
    if acodec:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:duration=1:sample_rate=48000", "-c:a", acodec]
    cmd += ["-c:v", vcodec, "-pix_fmt", "yuv420p", *extra, str(out)]
    subprocess.run(cmd, check=True)
    return str(out)


def _probe(path):
    import json

    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        capture_output=True, text=True, check=True,
    )
    return json.loads(proc.stdout)


def _only_stream(path):
    streams = _probe(path)["streams"]
    assert len(streams) == 1, streams
    return streams[0]


def _track_dirs():
    import glob
    import tempfile

    return set(glob.glob(os.path.join(tempfile.gettempdir(), "asr_track_*")))


def test_extract_audio_track_copies_the_aac_track_into_the_same_container(tmp_path):
    from src.audio_utils import extract_audio_track

    src_file = _synth_video(tmp_path, "clip.mp4", acodec="aac")
    out = extract_audio_track(src_file)
    try:
        assert out.endswith("/clip.mp4")
        assert os.path.basename(os.path.dirname(out)).startswith("asr_track_")
        assert not os.path.samefile(out, src_file)
        stream = _only_stream(out)
        assert stream["codec_type"] == "audio" and stream["codec_name"] == "aac"
        src_duration = float(_probe(src_file)["format"]["duration"])
        assert abs(float(_probe(out)["format"]["duration"]) - src_duration) <= 0.1
    finally:
        cleanup_temp_files(out)


def test_extract_audio_track_keeps_the_source_container_for_non_aac(tmp_path):
    from src.audio_utils import extract_audio_track

    out = extract_audio_track(_synth_video(tmp_path, "clip.mkv", acodec="libopus"))
    try:
        assert out.endswith("/clip.mkv")
        assert _only_stream(out)["codec_name"] == "opus"
        wav = convert_to_wav(out, output_dir=str(tmp_path))
        props = _wav_props(wav)
        assert props["rate"] == 16000 and props["channels"] == 1
    finally:
        cleanup_temp_files(out)


def test_extract_audio_track_handles_codecs_matroska_cannot_hold(tmp_path):
    from src.audio_utils import extract_audio_track

    out = extract_audio_track(_synth_video(tmp_path, "qt.mov", acodec="adpcm_ima_qt", vcodec="mpeg4"))
    try:
        assert out.endswith("/qt.mov")
        assert _only_stream(out)["codec_name"] == "adpcm_ima_qt"
        assert os.path.isfile(convert_to_wav(out, output_dir=str(tmp_path)))
    finally:
        cleanup_temp_files(out)


def test_extract_audio_track_keeps_only_the_picked_track(tmp_path):
    from src.audio_utils import extract_audio_track

    src_file = tmp_path / "two.mov"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=duration=1:size=160x120:rate=10",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-f", "lavfi", "-i", "sine=frequency=880:duration=1",
            "-map", "0", "-map", "1", "-map", "2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a:0", "aac", "-c:a:1", "pcm_s16le", "-ac", "1",
            str(src_file),
        ],
        check=True,
    )
    out = extract_audio_track(str(src_file))
    try:
        assert out.endswith(".mov")
        assert _only_stream(out)["codec_name"] == "aac"
    finally:
        cleanup_temp_files(out)


def test_extract_audio_track_keeps_lpcm_in_an_mts_container(tmp_path):
    from src.audio_utils import extract_audio_track

    src_file = _synth_video(
        tmp_path, "lpcm.mts", acodec="pcm_bluray", extra=("-ac", "2", "-mpegts_m2ts_mode", "1"),
    )
    out = extract_audio_track(src_file)
    try:
        assert out.endswith("/lpcm.mts")
        stream = _only_stream(out)
        assert stream["codec_type"] == "audio" and stream["codec_name"] == "pcm_bluray"
        assert os.path.isfile(convert_to_wav(out, output_dir=str(tmp_path)))
    finally:
        cleanup_temp_files(out)


def test_extract_audio_track_uses_the_given_output_dir(tmp_path):
    from src.audio_utils import extract_audio_track

    src_file = _synth_video(tmp_path, "clip.mp4", acodec="aac")
    mine = tmp_path / "mine"
    mine.mkdir()
    before = _track_dirs()
    out = extract_audio_track(src_file, output_dir=str(mine))
    assert out == str(mine / "clip.mp4") and os.path.isfile(out)
    assert _track_dirs() == before


def test_extract_audio_track_raises_for_a_video_without_sound(tmp_path):
    from src.audio_utils import NoAudioTrackError, extract_audio_track

    src_file = _synth_video(tmp_path, "silent.mp4")
    before = _track_dirs()
    with pytest.raises(NoAudioTrackError):
        extract_audio_track(src_file)
    assert _track_dirs() == before


def test_extract_rejects_an_ffconcat_list_disguised_as_mp4(tmp_path):
    from src.audio_utils import extract_audio_track

    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
            "-c:a", "aac", str(tmp_path / "file_7.m4a"),
        ],
        check=True,
    )
    src_file = tmp_path / "x.mp4"
    src_file.write_text("ffconcat version 1.0\nfile file_7.m4a\n")
    before = _track_dirs()
    with pytest.raises(subprocess.CalledProcessError):
        extract_audio_track(str(src_file))
    assert _track_dirs() == before


@pytest.mark.parametrize(
    "name, acodec, codec_name",
    [
        ("a.mp4", "aac", "aac"),
        ("a.mkv", "libopus", "opus"),
        ("a.webm", "libopus", "opus"),
        ("a.mts", "ac3", "ac3"),
        ("a.avi", "libmp3lame", "mp3"),
        ("a.wmv", "wmav2", "wmav2"),
        ("a.mpg", "mp2", "mp2"),
    ],
)
def test_extract_works_for_every_whitelisted_demuxer(tmp_path, name, acodec, codec_name):
    from src.audio_utils import extract_audio_track

    src_file = tmp_path / name
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1:sample_rate=48000",
            "-c:a", acodec, str(src_file),
        ],
        check=True,
    )
    out = extract_audio_track(str(src_file))
    try:
        stream = _only_stream(out)
        assert stream["codec_type"] == "audio" and stream["codec_name"] == codec_name
    finally:
        cleanup_temp_files(out)


SINGLE_AAC_JSON = '{"streams": [{"index": 0, "codec_name": "aac", "codec_type": "audio"}]}'


def _fake_extract_run(monkeypatch, *steps):
    """Replace subprocess.run with one step per call; each step gets (cmd, kw). Returns the call list."""
    import src.audio_utils as au

    calls = []

    def fake_run(cmd, **kw):
        calls.append((cmd, kw))
        return steps[len(calls) - 1](cmd, kw)

    monkeypatch.setattr(au, "ffmpeg_decodable_audio_codecs", lambda: frozenset({"aac"}))
    monkeypatch.setattr(au.subprocess, "run", fake_run)
    return calls


def _probe_ok(cmd, kw):
    return subprocess.CompletedProcess(cmd, 0, stdout=SINGLE_AAC_JSON, stderr="")


def _write_output(cmd):
    with open(cmd[-1], "wb") as f:
        f.write(b"partial track")


def test_extract_audio_track_cleans_partial_output_on_keyboard_interrupt(monkeypatch, tmp_path):
    import src.audio_utils as au

    def ffmpeg_interrupted(cmd, kw):
        _write_output(cmd)
        raise KeyboardInterrupt

    calls = _fake_extract_run(monkeypatch, _probe_ok, ffmpeg_interrupted)
    with pytest.raises(KeyboardInterrupt):
        au.extract_audio_track(str(tmp_path / "clip.mov"))
    out = calls[1][0][-1]
    assert not os.path.exists(out)
    assert not os.path.exists(os.path.dirname(out))


def test_extract_audio_track_ffmpeg_failure_is_runtime_error_with_timeout(monkeypatch, tmp_path):
    import src.audio_utils as au

    calls = _fake_extract_run(
        monkeypatch, _probe_ok, lambda cmd, kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom"),
    )
    with pytest.raises(RuntimeError) as exc:
        au.extract_audio_track(str(tmp_path / "clip.mov"))
    assert not isinstance(exc.value, au.NoAudioTrackError)
    assert "boom" in str(exc.value)
    assert [kw["timeout"] for _, kw in calls] == [au._FFMPEG_TIMEOUT_SEC] * 2
    assert not os.path.exists(os.path.dirname(calls[1][0][-1]))


def test_extract_error_tail_keeps_whole_lines(monkeypatch, tmp_path):
    import src.audio_utils as au

    path_line = "/srv/123456:TESTTOKENxyz/videos/a.mov: error"
    stderr = "x" * 400 + "\n" + path_line + "\n" + "y" * 280
    _fake_extract_run(
        monkeypatch, _probe_ok, lambda cmd, kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr=stderr),
    )
    with pytest.raises(RuntimeError) as exc:
        au.extract_audio_track(str(tmp_path / "clip.mov"))
    assert path_line in str(exc.value)
    # "extraction" and "TESTTOKENxyz" hold single x's; none of the 400-x line may remain
    assert "xx" not in str(exc.value)


def test_truncated_video_is_extracted_and_reported_as_damaged(tmp_path):
    """Extraction does not decode, but only this step sees the container end early: the track comes out, with the reason."""
    from src.audio_utils import extract_audio_track

    intact = _synth_video(tmp_path, "clip.mkv", acodec="aac", vcodec="mpeg4")
    out = extract_audio_track(intact)
    try:
        assert os.path.isfile(out) and out.damage == ""
    finally:
        cleanup_temp_files(out)

    out = extract_audio_track(_truncated(intact, 0.7))
    try:
        assert isinstance(out, str) and os.path.isfile(out)
        assert "File ended prematurely" in out.damage
    finally:
        cleanup_temp_files(out)


def test_extraction_does_not_log_the_damage_reason(monkeypatch, tmp_path, caplog):
    """ffmpeg's stderr can hold the shared path with the bot token; the caller redacts it before logging."""
    import src.audio_utils as au

    def ffmpeg_damaged(cmd, kw):
        _write_output(cmd)
        stderr = "/srv/123456:TESTTOKENxyz/videos/a.mkv: Truncating packet"
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=stderr)

    _fake_extract_run(monkeypatch, _probe_ok, ffmpeg_damaged, _probe_ok)
    au.logger.addHandler(caplog.handler)  # project loggers do not propagate
    try:
        out = au.extract_audio_track(str(tmp_path / "a.mkv"))
    finally:
        au.logger.removeHandler(caplog.handler)
    cleanup_temp_files(out)

    assert "Truncating packet" in out.damage
    assert "TESTTOKENxyz" not in caplog.text


def test_extract_audio_track_rejects_output_without_the_picked_audio_stream(monkeypatch, tmp_path):
    import src.audio_utils as au

    def ffmpeg_ok(cmd, kw):
        _write_output(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def probe_bin_data(cmd, kw):
        out = '{"streams": [{"index": 0, "codec_type": "data", "codec_name": "bin_data"}]}'
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    calls = _fake_extract_run(monkeypatch, _probe_ok, ffmpeg_ok, probe_bin_data)
    with pytest.raises(RuntimeError) as exc:
        au.extract_audio_track(str(tmp_path / "clip.mov"))
    assert not isinstance(exc.value, au.NoAudioTrackError)
    assert "bin_data" in str(exc.value)
    assert [kw["timeout"] for _, kw in calls] == [au._FFMPEG_TIMEOUT_SEC] * 3
    out = calls[1][0][-1]
    assert not os.path.exists(out)
    assert not os.path.exists(os.path.dirname(out))


def test_extract_audio_track_lets_a_probe_timeout_propagate(monkeypatch):
    import src.audio_utils as au

    timeout = subprocess.TimeoutExpired(cmd=["ffprobe", "-v", "error", "/x/clip.mov"], timeout=1)

    def probe_timeout(cmd, kw):
        raise timeout

    _fake_extract_run(monkeypatch, probe_timeout)
    before = _track_dirs()
    with pytest.raises(subprocess.TimeoutExpired) as exc:
        au.extract_audio_track("/x/clip.mov")
    assert exc.value is timeout
    assert _track_dirs() == before


def test_extract_audio_track_drops_mp4_chapters(tmp_path):
    from src.audio_utils import extract_audio_track

    base = _synth_video(tmp_path, "base.mp4", acodec="aac")
    chapters = tmp_path / "chapters.txt"
    chapters.write_text(";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1000\ntitle=Intro\n")
    src_file = tmp_path / "chapters.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", base, "-i", str(chapters),
            "-map", "0", "-map_chapters", "1", "-c", "copy", str(src_file),
        ],
        check=True,
    )
    out = extract_audio_track(str(src_file))
    try:
        assert out.endswith("/chapters.mp4")
        stream = _only_stream(out)
        assert stream["codec_type"] == "audio" and stream["codec_name"] == "aac"
    finally:
        cleanup_temp_files(out)


def test_cleanup_temp_files_removes_extracted_track_and_its_directory(tmp_path):
    from src.audio_utils import extract_audio_track

    out = extract_audio_track(_synth_video(tmp_path, "clip.mp4", acodec="aac"))
    cleanup_temp_files(out)
    assert not os.path.exists(out)
    assert not os.path.exists(os.path.dirname(out))


def _aged_dir(tmp_path, name, file_name, hours_ago):
    """A directory holding one file, with the directory's mtime set after the file is written."""
    import time

    d = tmp_path / name
    d.mkdir()
    (d / file_name).write_bytes(b"x")
    t = time.time() - hours_ago * 3600
    os.utime(d, (t, t))
    return d


def test_cleanup_stale_temp_files_sweeps_leftover_track_directories_by_directory_mtime(monkeypatch, tmp_path):
    import src.audio_utils as au

    monkeypatch.setattr(au.tempfile, "gettempdir", lambda: str(tmp_path))
    dead = _aged_dir(tmp_path, "asr_track_dead", "x.mov", 25)
    live = _aged_dir(tmp_path, "asr_track_live", "y.mov", 1)
    au.cleanup_stale_temp_files(24.0)
    assert not dead.exists() and live.exists()
    au.cleanup_stale_temp_files(0.0)
    assert not live.exists()


def test_cleanup_stale_temp_files_leaves_cli_track_directories_alone(monkeypatch, tmp_path):
    import src.audio_utils as au

    monkeypatch.setattr(au.tempfile, "gettempdir", lambda: str(tmp_path))
    cli = _aged_dir(tmp_path, "asrcli_old", "z.mov", 25)
    au.cleanup_stale_temp_files(0.0)
    assert (cli / "z.mov").exists()


# ---------- Conversions: no stdin, an isolated input ----------

def _audio(path, seconds):
    """A real audio file of the given length, encoded as the extension says."""
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
         "-t", str(seconds), str(path)],
        check=True,
    )
    return path


@pytest.mark.parametrize("convert", [convert_to_wav, convert_to_wav_hq])
def test_conversion_ignores_a_q_waiting_on_stdin(tmp_path, convert):
    """ffmpeg reads keys from stdin and q ends it early; a conversion must not see this process's stdin."""
    src = _audio(tmp_path / "talk.m4a", 3)
    read_end, write_end = os.pipe()
    os.write(write_end, b"q")
    os.close(write_end)
    saved_stdin = os.dup(0)
    os.dup2(read_end, 0)
    try:
        out = convert(str(src))
    finally:
        os.dup2(saved_stdin, 0)
        os.close(saved_stdin)
        os.close(read_end)

    try:
        assert _wav_props(out)["duration"] == pytest.approx(3.0, abs=0.2)
    finally:
        cleanup_temp_files(out)


def test_an_ffconcat_list_named_as_audio_cannot_read_its_neighbours(monkeypatch, tmp_path):
    """
    ffmpeg picks the demuxer by content: a list sent as a.mp3 would pull in the file
    next to it, which then comes back to the sender as a transcript.
    """
    import tempfile

    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _audio(inbox / "other.wav", 5)
    _audio(inbox / "ok.m4a", 3)
    (inbox / "a.mp3").write_text("ffconcat version 1.0\nfile other.wav\n")
    before = {p.name: p.read_bytes() for p in inbox.iterdir()}
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))

    for convert in (convert_to_wav, convert_to_wav_hq):
        with pytest.raises(Exception):
            convert(str(inbox / "a.mp3"))
    assert list(temp.iterdir()) == []  # no WAV written, nothing left of the isolation

    outputs = [convert(str(inbox / "ok.m4a")) for convert in (convert_to_wav, convert_to_wav_hq)]

    for out in outputs:
        assert _wav_props(out)["duration"] == pytest.approx(3.0, abs=0.2)
    assert {p.name: p.read_bytes() for p in inbox.iterdir()} == before
    left = {str(p) for p in temp.rglob("*")}
    assert left == set(outputs) | {os.path.dirname(out) for out in outputs}


def test_every_read_of_the_users_file_goes_through_a_link_in_a_folder_of_its_own(monkeypatch, tmp_path):
    """The first run and the decoding run after damage read the same lone link; the last run reads the temp file."""
    import src.audio_utils as au

    src = _not_a_wav(tmp_path)
    (tmp_path / "other.wav").write_bytes(b"a neighbour")
    _fake_ffmpeg(monkeypatch, (0, "Header missing"))
    fake_run = au.subprocess.run
    reads = []

    def spy_run(cmd, **kw):
        source = cmd[cmd.index("-i") + 1]
        reads.append((source, os.path.realpath(source), os.listdir(os.path.dirname(source))))
        return fake_run(cmd, **kw)

    monkeypatch.setattr(au.subprocess, "run", spy_run)

    (tmp_path / "out").mkdir()
    out = convert_to_wav(src, output_dir=str(tmp_path / "out"))

    assert out.damage and len(reads) == 3
    for source, target, folder in reads[:2]:
        assert target == os.path.realpath(src) and folder == [os.path.basename(source)]
        assert not os.path.exists(os.path.dirname(source))
    assert reads[2][0].endswith(".nut")


def test_separate_vocals_interrupted_by_ctrl_c_leaves_no_temp_files(monkeypatch, tmp_path):
    import tempfile

    import src.audio_utils as au

    hq = _silent_wav(tmp_path / "hq.wav", 44_100, 3.0)
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))

    def interrupted(cmd, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(au.subprocess, "run", interrupted)

    with pytest.raises(KeyboardInterrupt):
        au.separate_vocals(hq, "python")

    assert list(temp.iterdir()) == []


@pytest.mark.parametrize("step", ["convert_to_wav", "convert_to_wav_hq", "separate_vocals"])
def test_stop_ends_the_running_subprocess(monkeypatch, tmp_path, stand_ins, step):
    """/stop must not wait for a conversion or a separation to finish: the subprocess is killed."""
    import tempfile

    import src.audio_utils as au
    from src.transcriber import TranscriptionCancelled

    hq = _silent_wav(tmp_path / "hq.wav", 44_100, 3.0)
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    stand_ins.make("ffmpeg", writes_last_argument=True)
    python = stand_ins.make("python", writes_after=("--out-mix", "--out-original"))
    monkeypatch.setenv("PATH", f"{stand_ins.bin}{os.pathsep}{os.environ['PATH']}")
    calls = {
        "convert_to_wav": lambda cancel: au.convert_to_wav(hq, cancel_event=cancel),
        "convert_to_wav_hq": lambda cancel: au.convert_to_wav_hq(hq, cancel_event=cancel),
        "separate_vocals": lambda cancel: au.separate_vocals(hq, python, cancel_event=cancel),
    }

    raised = stand_ins.cancel_once_running(calls[step])

    assert isinstance(raised, TranscriptionCancelled)
    [pid] = stand_ins.pids()
    assert not stand_ins.alive(pid)
    assert list(temp.iterdir()) == []  # no output file, no temp folder


@pytest.mark.parametrize("convert", [convert_to_wav, convert_to_wav_hq])
@pytest.mark.parametrize("quick_runs", [1, 2], ids=["decoding run", "filling run"])
def test_stop_ends_either_run_that_redoes_a_damaged_conversion(monkeypatch, tmp_path, stand_ins, convert, quick_runs):
    """
    After ffmpeg reported damage the conversion runs it twice more, for as long again:
    /stop ends whichever run is under way and leaves no output, temp file or folder.
    """
    import tempfile

    from src.transcriber import TranscriptionCancelled

    src = _not_a_wav(tmp_path)
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    stand_ins.make("ffmpeg", writes_last_argument=True, quick_runs=quick_runs)
    monkeypatch.setenv("PATH", f"{stand_ins.bin}{os.pathsep}{os.environ['PATH']}")

    raised = stand_ins.cancel_once_running(lambda cancel: convert(src, cancel_event=cancel))

    assert isinstance(raised, TranscriptionCancelled)
    [pid] = stand_ins.pids()
    assert not stand_ins.alive(pid)
    assert list(temp.iterdir()) == []


@pytest.mark.parametrize("exit_code", [0, 1])
def test_stop_just_before_the_subprocess_ends_by_itself_is_still_a_cancel(monkeypatch, tmp_path, exit_code):
    """
    /stop arrives while the subprocess runs, and it ends on its own before the next
    look at the flag: that is neither a result nor a failed conversion, whatever the
    exit code.
    """
    import threading

    import src.audio_utils as au
    from src.transcriber import TranscriptionCancelled

    hq = _silent_wav(tmp_path / "hq.wav", 44_100, 3.0)
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    cancel = threading.Event()
    killed = []

    class EndsByItself:
        """An ffmpeg that wrote a little output and ends during the wait in which the flag is set."""

        def __init__(self, cmd, **kwargs):
            with open(cmd[-1], "w") as f:
                f.write("partial")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def communicate(self, timeout=None):
            cancel.set()
            self.returncode = exit_code
            return "", ""

        def kill(self):
            killed.append(True)

    monkeypatch.setattr(au.subprocess, "Popen", EndsByItself)

    with pytest.raises(TranscriptionCancelled):
        au.convert_to_wav(hq, cancel_event=cancel)

    assert killed == []  # it ended by itself: not the kill of a subprocess that still runs
    assert list(temp.iterdir()) == []
