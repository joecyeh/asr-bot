"""
Audio utilities.

Handles audio format conversion (m4a/ogg/mp3 → wav, plus the 44.1kHz stereo
intermediate file for Demucs), extracts the audio track of a video by stream copy,
runs the vocal separation subprocess, and cleans up temp files and leftovers.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from itertools import chain
from pathlib import Path

from .logger import get_logger
from .model_envs import DEMUCS_MODEL

logger = get_logger(__name__)

# Supported audio formats (ffmpeg can handle them)
SUPPORTED_EXTENSIONS = {".m4a", ".mp3", ".ogg", ".oga", ".flac", ".wav", ".wma", ".aac", ".opus"}


def is_supported_audio(file_path: str) -> bool:
    """
    Check whether the file is in a supported audio format.

    Args:
        file_path: Path of the file.

    Returns:
        bool: Whether it is a supported audio format.
    """
    ext = Path(file_path).suffix.lower()
    return ext in SUPPORTED_EXTENSIONS


# Video containers whose audio track is extracted locally before upload
VIDEO_EXTENSIONS = {
    ".mov", ".mp4", ".m4v", ".3gp", ".webm", ".mkv", ".mts", ".m2ts", ".avi", ".wmv", ".mpg", ".mpeg",
}


def is_video_file(file_path: str) -> bool:
    """
    Check whether the file is a video, by its extension.

    Args:
        file_path: Path of the file.

    Returns:
        bool: Whether it is a supported video container.
    """
    ext = Path(file_path).suffix.lower()
    return ext in VIDEO_EXTENSIONS


class DamagedAudioError(RuntimeError):
    """
    ffmpeg gave up on the audio: its data is invalid (exit code 183) or too much of it
    failed to decode (69). Nothing is transcribed, even when some of it was readable.
    """


class _MediaPath(str):
    """
    Path of a converted or extracted file, with what ffmpeg reported about its source.

    damage: why the source counts as partly damaged ("" when it does not). gaps: the
    (start, end) seconds ffmpeg could not read, where they could be located. Both live
    on this object only: str() or os.path.join drop them.
    """

    def __new__(cls, path: str, damage: str = "", gaps: list | None = None):
        self = super().__new__(cls, path)
        self.damage = damage
        self.gaps = gaps or []
        return self


def convert_to_wav(input_path: str, output_dir: str | None = None, cancel_event=None) -> str:
    """
    Convert an audio file to a 16kHz mono 16-bit PCM WAV.

    Every input is streamed through ffmpeg into a new file, a .wav input included: an
    uploaded file is parsed by ffmpeg only, and the WAV readers downstream see nothing
    but files this project wrote.

    Args:
        input_path: Path of the input audio file.
        output_dir: Output directory; None uses a new temp directory.
        cancel_event: Optional threading.Event; once it is set, ffmpeg is killed and
            TranscriptionCancelled is raised.

    Returns:
        str: Path of the converted WAV file. Its damage attribute says why the input
        counts as partly damaged ("" when it does not) and gaps lists the (start, end)
        seconds that could not be read and were filled with silence.

    Raises:
        ValueError: The output path already exists (the input file itself included).
        DamagedAudioError: ffmpeg gave up on the audio.
    """
    ext = Path(input_path).suffix.lower()

    logger.info(f"Converting audio to WAV: {input_path} ({ext})")

    # Choose the output path
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="asr_")

    stem = Path(input_path).stem
    output_path = os.path.join(output_dir, f"{stem}.wav")
    # Refused before ffmpeg runs: it would write over that file (the input itself under
    # any of its names, hard links included), and the failure cleanup below would delete it
    if os.path.lexists(output_path):
        raise ValueError(f"Conversion output already exists: {output_path}")

    # Stream the conversion through ffmpeg (a failure leaves no partly written file or
    # empty temp directory). Not through pydub: it holds the whole PCM in RAM, so the
    # peak grows with the file length; 4 hours of 44.1kHz stereo measured 4.8GB → WSL2
    # was OOM-killed
    try:
        damage, gaps = _ffmpeg_convert(
            input_path, output_path, channels=1, rate=16000, cancel_event=cancel_event
        )
        damage = "; ".join(filter(None, (damage, _wav_length_damage(input_path))))
    except BaseException:  # KeyboardInterrupt too: Ctrl-C leaves no partly written large file
        if os.path.exists(output_path):
            os.remove(output_path)
        if os.path.basename(output_dir).startswith("asr_") and not os.listdir(output_dir):
            os.rmdir(output_dir)
        raise

    logger.info(f"Audio conversion done: {output_path}")
    return _MediaPath(output_path, damage, gaps)


def convert_to_wav_hq(input_path: str, cancel_event=None) -> str:
    """
    Convert to a 44.1kHz stereo high-quality WAV (the input for Demucs).

    Vocal separation must not get 16kHz mono: downsampling first loses bandwidth and
    stereo cues for good, so it takes a separate high-quality intermediate file.
    Returns the temp file path, with the same damage and gaps attributes as
    convert_to_wav; the caller cleans it up. cancel_event works as in convert_to_wav.
    """
    logger.info(f"Making the high-quality intermediate WAV (44.1kHz stereo): {input_path}")
    output_dir = tempfile.mkdtemp(prefix="asr_hq_")
    output_path = os.path.join(output_dir, Path(input_path).stem + "_hq.wav")
    try:
        damage, gaps = _ffmpeg_convert(
            input_path, output_path, channels=2, rate=44100, cancel_event=cancel_event
        )
        damage = "; ".join(filter(None, (damage, _wav_length_damage(input_path))))
    except BaseException:  # KeyboardInterrupt too: Ctrl-C leaves no partly written large file
        if os.path.exists(output_path):
            os.remove(output_path)
        if not os.listdir(output_dir):
            os.rmdir(output_dir)
        raise
    return _MediaPath(output_path, damage, gaps)


# Conversion timeout: converting to PCM is far faster than real time (4 hours measured
# 35 seconds), so 1 hour is a very safe limit. A hung ffmpeg (malformed or truncated
# stream) must not hold the transcription lock forever; on timeout subprocess reaps it
_FFMPEG_TIMEOUT_SEC = 3600
# How often a running subprocess looks at the cancel flag
_CANCEL_POLL_SEC = 0.2


# Demuxers an audio input may be read with: the audio formats, plus every container an
# extracted video track can arrive in. ffmpeg picks a demuxer by content, so without this
# a DASH, HLS or ffconcat list named x.mp3 would make it read the files or URLs it lists
AUDIO_INPUT_FORMATS = "mov,mp3,ogg,flac,wav,aac,loas,asf,matroska,aiff,caf,amr,w64,mpegts,mpeg,avi"


def _run_cancellable(cmd: list[str], timeout_sec: float, cancel_event=None) -> subprocess.CompletedProcess:
    """
    Run a subprocess to its end with its output captured as text; the conversions and
    vocal separation share this.

    With a cancel_event the wait also watches the flag: once it is set, the process is
    killed and reaped and TranscriptionCancelled is raised, so /stop does not wait for
    the step to finish. Without one (the GPU container, the CLI) this is subprocess.run
    as before. The timeout is the same either way.
    """
    if cancel_event is None:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    from .transcriber import TranscriptionCancelled  # transcriber imports this module

    deadline = time.monotonic() + timeout_sec
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        try:
            while True:
                try:
                    stdout, stderr = proc.communicate(timeout=_CANCEL_POLL_SEC)
                    break
                except subprocess.TimeoutExpired:
                    if cancel_event.is_set():
                        raise TranscriptionCancelled() from None
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(cmd, timeout_sec) from None
        except BaseException:
            proc.kill()  # leaving the with block then reaps it
            raise
    # /stop within the last poll interval, just before the process ended by itself:
    # still a cancel, whatever the exit code, and never a failed step
    if cancel_event.is_set():
        raise TranscriptionCancelled()
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


# ffmpeg exit codes that mean the audio itself cannot be read: 183 is "invalid data"
# (AVERROR_INVALIDDATA, ffmpeg 6.1 and later), 69 is too many decode errors (-max_error_rate)
_UNREADABLE_EXIT_CODES = (183, 69)


def _run_conversion(cmd: list[str], cancel_event=None) -> subprocess.CompletedProcess:
    """Run one conversion command; a non-zero exit raises, DamagedAudioError when the audio is unreadable."""
    proc = _run_cancellable(cmd, _FFMPEG_TIMEOUT_SEC, cancel_event)
    if proc.returncode != 0:
        error = DamagedAudioError if proc.returncode in _UNREADABLE_EXIT_CODES else RuntimeError
        raise error(f"ffmpeg conversion failed (exit {proc.returncode}): {_stderr_tail(proc.stderr)}")
    return proc


def _ffmpeg_convert(
    input_path: str, output_path: str, channels: int, rate: int, cancel_event=None
) -> tuple[str, list]:
    """
    Stream a PCM WAV out of an ffmpeg subprocess; the audio itself is never held in RAM.

    Both conversions go through here, so both read the input in isolation: a playlist-like
    input (an ffconcat list sent as a.mp3) names other files relative to its own folder.
    The format whitelist refuses the lists ffmpeg knows today; the input is also read
    through a link in a new folder that holds nothing else, and the file itself is not
    touched.

    Returns (damage, gaps). ffmpeg skips data it cannot decode, prints an error and still
    exits 0, which leaves the output short and every later timestamp early. So when it
    printed anything, the conversion is done again in two runs: one decodes to a temp
    file next to the output and lists the decoded frames so the holes can be located,
    the other fills what could not be read with silence. The list is held in RAM, about
    9 MB for an hour of AAC; the temp file is up to about the size of the output.
    """
    pcm = ["-ac", str(channels), "-ar", str(rate), "-c:a", "pcm_s16le"]
    # Past 4 GB the RIFF length fields overflow (44.1 kHz stereo gets there in
    # about 6.7 hours) and readers lose the tail, so such output becomes RF64
    wav_output = pcm + ["-rf64", "auto", output_path]
    isolated_dir = tempfile.mkdtemp(prefix="asr_in_")
    try:
        # The link keeps the extension, which ffmpeg uses as a hint for the format; its
        # name is the folder's random one, so a list cannot name the link itself either
        link = os.path.join(isolated_dir, os.path.basename(isolated_dir) + Path(input_path).suffix)
        # realpath, not abspath: a ".." after a linked folder must lead where opening the
        # path itself leads
        os.symlink(os.path.realpath(input_path), link)
        # Every run that reads the user's file: the first one and the decode to NUT
        source = [
            # -nostdin: ffmpeg otherwise reads keys from this process's terminal (q
            # ends it early with exit code 0), and stops a CLI run in the background
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-format_whitelist", AUDIO_INPUT_FORMATS,
            "-i", link,
        ]
        damage = _stderr_tail(_run_conversion(source + wav_output, cancel_event).stderr)
        if not damage:
            return "", []
        # The silence is not filled in while decoding: a damaged AAC frame can decode with
        # another channel count, ffmpeg then rebuilds the filters, and a new aresample fills
        # from 0 again, which moves all later sound. NUT keeps each frame's timestamp, and
        # the fixed format read back from it never rebuilds the filter
        fd, decoded = tempfile.mkstemp(suffix=".nut", dir=os.path.dirname(output_path))
        os.close(fd)
        try:
            # The second output prints each decoded frame of the same track as framecrc text
            proc = _run_conversion(
                source
                + pcm
                + ["-vn", "-sn", "-dn", "-f", "nut", decoded]
                + ["-vn", "-sn", "-dn", "-f", "framecrc", "-"],
                cancel_event,
            )
            # async=1 inserts silence wherever the timestamps jump (first_pts=0: at the start
            # too; -copyts keeps ffmpeg from moving the first frame it reads back to 0)
            _run_conversion(
                ["ffmpeg", "-nostdin", "-v", "error", "-y", "-copyts", "-f", "nut", "-i", decoded]
                + ["-af", "aresample=async=1:first_pts=0"]
                + wav_output,
                cancel_event,
            )
        finally:
            os.remove(decoded)
    finally:
        # Every way out, Ctrl-C included; rmtree removes the link, never its target
        shutil.rmtree(isolated_dir, ignore_errors=True)
    return damage, _gaps_from_framecrc(proc.stdout)


# A step between frames counts as a gap from 0.1 s: counting shorter ones lets the merge
# rule chain hundreds of tiny steps into one long span that is mostly sound
_GAP_MIN_SEC = 0.1
# Gaps with less sound than this between them are one gap, so a burst of small holes is
# listed once; a wider reach swallows spans that are half sound
_GAP_MERGE_SEC = 0.5
# Shorter gaps are filled with silence but not listed: times are shown in whole seconds
_GAP_MIN_LISTED_SEC = 1.0


def _gaps_from_framecrc(text: str) -> list[tuple[float, float]]:
    """
    The (start, end) seconds missing between the audio frames of ffmpeg's framecrc output.

    Reads the time base header and each row's pts, duration and checksum (columns 3, 4
    and 6); a frame that starts later than the previous one ended (the first one: later
    than 0) leaves a gap. Frames of exact zeros up to the end of the file are a gap too:
    after damage ffmpeg's AAC decoder can go on with nothing else.
    """
    time_base = 1.0
    rows = []
    for line in text.splitlines():
        if line.startswith("#tb 0:"):
            numerator, denominator = line.split(":", 1)[1].split("/")
            time_base = int(numerator) / int(denominator)
        elif line and not line.startswith("#"):
            rows.append(line)

    def times(row: str) -> tuple[float, float]:
        pts, duration = row.split(",")[2:4]
        return int(pts) * time_base, (int(pts) + int(duration)) * time_base

    file_end = times(rows[-1])[1] if rows else 0.0
    while rows and rows[-1].split(",")[5].strip() == "0x00000000":
        rows.pop()

    gaps: list[tuple[float, float]] = []
    previous_end = 0.0
    for start, end in chain(map(times, rows), [(file_end, file_end)]):
        if start - previous_end >= _GAP_MIN_SEC:
            if gaps and previous_end - gaps[-1][1] < _GAP_MERGE_SEC:
                gaps[-1] = (gaps[-1][0], start)
            else:
                gaps.append((previous_end, start))
        previous_end = end
    return [gap for gap in gaps if gap[1] - gap[0] >= _GAP_MIN_LISTED_SEC]


def _wav_length_damage(path: str) -> str:
    """
    Why a WAV input counts as cut short ("" when it does not): its RIFF header declares
    more bytes than the file has.

    PCM has no structure to check, so ffmpeg reads a shortened WAV to its end without an
    error. Decided by content: files that do not start with RIFF…WAVE (RF64 too) and
    headers with an unknown length (0 or 0xFFFFFFFF) are left alone.
    """
    with open(path, "rb") as f:
        header = f.read(12)
    if len(header) < 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
        return ""
    declared = int.from_bytes(header[4:8], "little")
    actual = os.path.getsize(path)
    if declared in (0, 0xFFFFFFFF) or declared + 8 <= actual:
        return ""
    return f"the WAV header's RIFF length {declared} + 8 bytes is more than the file's {actual} bytes"


# Audio codec names the local ffmpeg can decode; None until the first query
_DECODABLE_AUDIO_CODECS: frozenset[str] | None = None


def ffmpeg_decodable_audio_codecs() -> frozenset[str]:
    """
    Audio codec names the local ffmpeg can decode (queried once per process).

    Uses `ffmpeg -codecs`, whose names match ffprobe's codec_name; the decoder list
    names implementations instead (dca, amrnb), which do not match (dts, amr_nb).
    """
    global _DECODABLE_AUDIO_CODECS
    if _DECODABLE_AUDIO_CODECS is None:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-codecs"],
            capture_output=True,
            text=True,
            check=True,
            timeout=_FFMPEG_TIMEOUT_SEC,
        )
        names = set()
        after_separator = False
        for line in proc.stdout.splitlines():
            if not after_separator:
                after_separator = line.strip() == "-------"
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            flags, name = parts[:2]
            # Flag 1 is D (decoding supported), flag 3 is A (audio codec)
            if len(flags) == 6 and flags[0] == "D" and flags[2] == "A":
                names.add(name)
        _DECODABLE_AUDIO_CODECS = frozenset(names)
    return _DECODABLE_AUDIO_CODECS


class NoAudioTrackError(Exception):
    """The video has no audio stream the local ffmpeg can decode (the message names no path)."""


def pick_audio_stream(streams: list[dict], codecs: frozenset[str]) -> tuple[int, str]:
    """
    Pick the audio stream to extract: the lowest index whose codec_name is decodable.

    The channel count is ignored on purpose: ffmpeg's default (most channels) picks the
    iPhone spatial audio track, which it cannot decode.

    Args:
        streams: The "streams" list of `ffprobe -show_streams -of json`.
        codecs: Audio codec names the local ffmpeg can decode.

    Returns:
        (index, codec_name) of the picked stream.
    """
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio:
        raise NoAudioTrackError("no audio stream")
    candidates = [s for s in audio if s.get("codec_name") in codecs]
    if not candidates:
        names = ", ".join(s.get("codec_name") or s.get("codec_tag_string") or "?" for s in audio)
        raise NoAudioTrackError(f"{len(audio)} audio stream(s), none decodable: {names}")
    picked = min(candidates, key=lambda s: s["index"])
    return picked["index"], picked["codec_name"]


def _stderr_tail(text: str, limit: int = 300) -> str:
    """
    The last `limit` characters of stderr, widened back to the start of their first line.

    A cut in mid-line can leave only half of a path that holds the bot token, and the
    redaction would then miss it.
    """
    text = text.strip()
    start = text.rfind("\n", 0, max(len(text) - limit, 0)) + 1
    return text[start:]


# Demuxers of the video extensions; ffmpeg picks a demuxer by content, so without this an
# ffconcat list named x.mp4 would make it open other files next to the source
_SOURCE_FORMATS = "mov,matroska,mpegts,avi,asf,mpeg"


def _probe_streams(path: str) -> list[dict]:
    """ffprobe's stream list; CalledProcessError and TimeoutExpired propagate unchanged."""
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-format_whitelist", _SOURCE_FORMATS, "-show_streams", "-of", "json", path],
        capture_output=True,
        text=True,
        check=True,
        timeout=_FFMPEG_TIMEOUT_SEC,
    )
    return json.loads(proc.stdout).get("streams", [])


def extract_audio_track(src: str, output_dir: str | None = None) -> str:
    """
    Stream-copy one audio track of a video into a new file (no decoding, no re-encoding).

    The output keeps the source file name and container: the source container can
    always hold its own track, so no codec-to-container table is needed.

    Args:
        src: Path of the video.
        output_dir: Output directory; None creates an asr_track_ temp directory. It must
            not be the source's directory: the output has the source's name, so cleaning
            up a failed run would delete the source (both callers pass a new temp directory).

    Returns:
        str: Path of the extracted audio file. Its damage attribute holds what ffmpeg
        printed while still exiting 0 ("" when nothing), unlogged.

    Raises:
        NoAudioTrackError: No decodable audio stream (raised before any directory is created).
        RuntimeError: ffmpeg failed, or its output is not the picked audio stream.
    """
    index, codec = pick_audio_stream(_probe_streams(src), ffmpeg_decodable_audio_codecs())
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="asr_track_")
    output_path = os.path.join(output_dir, os.path.basename(src))
    # -map_chapters -1: chapters are copied by default, and MP4 writes them as a bin_data stream.
    # -nostdin: ffmpeg otherwise touches the terminal, and a CLI run in the background is stopped
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-format_whitelist", _SOURCE_FORMATS, "-i", src,
        "-map", f"0:{index}", "-c:a", "copy", "-map_chapters", "-1",
    ]
    if os.path.splitext(src)[1].lower() == ".mts":
        # Plain MPEG-TS mode writes AVCHD LPCM (pcm_bluray) as a bin_data stream, with exit code 0
        cmd += ["-mpegts_m2ts_mode", "1"]
    cmd.append(output_path)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=_FFMPEG_TIMEOUT_SEC)
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg audio track extraction failed (exit {proc.returncode}): "
                f"{_stderr_tail(proc.stderr)}"
            )
        # ffmpeg can exit 0 with a wrong output; catch it here rather than in the GPU conversion
        streams = _probe_streams(output_path)
        if (
            len(streams) != 1
            or streams[0].get("codec_type") != "audio"
            or streams[0].get("codec_name") != codec
        ):
            found = [f"{s.get('codec_type')}/{s.get('codec_name')}" for s in streams]
            raise RuntimeError(f"extracted track is not the picked audio stream: {found}")
    except BaseException:  # KeyboardInterrupt too: Ctrl-C leaves no partly written file
        if os.path.exists(output_path):
            os.remove(output_path)
        if os.path.basename(output_dir).startswith("asr_") and not os.listdir(output_dir):
            os.rmdir(output_dir)
        raise
    logger.info(f"Extracted audio stream {index} ({codec}): {output_path}")
    # ffmpeg exits 0 after a container error too (a truncated file); the stderr text can
    # hold the shared path with the bot token, so the caller redacts and logs it
    return _MediaPath(output_path, _stderr_tail(proc.stderr))


def _validate_wav_output(path: str, expect_duration_sec: float) -> None:
    """Validate the runner's WAV output: it exists, decodes, is 16kHz and has a sensible length."""
    import soundfile as sf

    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise RuntimeError(f"Vocal separation output is missing or empty: {path}")
    info = sf.info(path)
    if info.samplerate != 16_000:
        raise RuntimeError(f"Vocal separation output has an unexpected sample rate: {info.samplerate}")
    if info.frames == 0:
        raise RuntimeError(f"Vocal separation output holds no samples: {path}")
    duration = info.frames / info.samplerate
    if abs(duration - expect_duration_sec) > max(2.0, expect_duration_sec * 0.02):
        raise RuntimeError(
            f"Vocal separation output has an unexpected length: {duration:.1f}s (expected {expect_duration_sec:.1f}s)"
        )


def separate_vocals(
    hq_wav_path: str,
    tool_python: str,
    model: str = DEMUCS_MODEL,
    mix_ratio: float = 0.8,
    cancel_event=None,
) -> tuple[str, str]:
    """
    Vocal separation with Demucs (a subprocess in its own environment).

    Args:
        hq_wav_path: 44.1kHz stereo high-quality WAV (from convert_to_wav_hq).
        tool_python: Python interpreter of venv_diar (with demucs and torch cu132).
        model: Demucs model (default: the vocals specialist of htdemucs_ft).
        mix_ratio: Vocals mix ratio (asr_input = ratio*vocals + (1-ratio)*original).
        cancel_event: Optional threading.Event; once it is set, the subprocess is
            killed and TranscriptionCancelled is raised.

    Returns:
        (mix_path, original_path): both 16kHz mono with exactly aligned lengths; the
        caller cleans them up.
        mix goes to VAD and ASR; transcribe_file does not read the original (its
        quality-check VAD runs on the file convert_to_wav made).
    """
    import json
    import subprocess

    import soundfile as sf

    runner = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "sidecar",
        "vocal_separate.py",
    )
    # Both output paths start as None and are created inside the try, so when the
    # second mkstemp or sf.info fails, the empty file already created does not
    # leak in /tmp
    mix_path = None
    orig_path = None
    try:
        fd, mix_path = tempfile.mkstemp(suffix=".wav", prefix="vocmix_")
        os.close(fd)
        fd, orig_path = tempfile.mkstemp(suffix=".wav", prefix="vocorig_")
        os.close(fd)

        info = sf.info(hq_wav_path)
        duration_sec = info.frames / info.samplerate
        # Timeout from the audio length (the GPU RTF is far below 2x; this is a safe
        # value that also covers a CPU fallback)
        timeout_sec = max(3600, int(duration_sec * 2))

        proc = _run_cancellable(
            [
                tool_python, runner,
                "--wav", os.path.abspath(hq_wav_path),
                "--out-mix", mix_path,
                "--out-original", orig_path,
                "--model", model,
                "--mix-ratio", str(mix_ratio),
            ],
            timeout_sec,
            cancel_event,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Vocal separation subprocess failed (exit {proc.returncode}): "
                f"{proc.stderr.strip()[-300:]}"
            )
        # Trust only the output paths we chose, never a path the runner returns
        _validate_wav_output(mix_path, duration_sec)
        _validate_wav_output(orig_path, duration_sec)
        # The runner names the model it loaded on stderr; a fallback model shows up here
        loaded = re.search(r"^\[vocal_separate\] model: (.+)$", proc.stderr, re.MULTILINE)
        logger.info(
            f"Vocal separation done: model={loaded.group(1) if loaded else 'not reported'}, mix={mix_path}"
        )
        return mix_path, orig_path
    except BaseException:  # KeyboardInterrupt and /stop too: the caller has no paths to clean up yet
        cleanup_temp_files(*(p for p in (mix_path, orig_path) if p))
        raise


def cleanup_temp_files(*paths: str) -> None:
    """
    Delete temp files, and their parent too when it is an empty asr_ temp directory.

    Args:
        *paths: Paths of the files to delete.
    """
    for path in paths:
        try:
            if path and os.path.exists(path):
                os.remove(path)
                logger.debug(f"Deleted temp file: {path}")
                parent = os.path.dirname(path)
                if os.path.basename(parent).startswith("asr_") and not os.listdir(parent):
                    os.rmdir(parent)
                    logger.debug(f"Deleted temp directory: {parent}")
        except OSError as e:
            logger.warning(f"Failed to delete temp file {path}: {e}")


# Prefixes of every temp artifact of this project (keep in sync when adding one; the
# leftover cleanup relies on this list)
_STALE_FILE_PATTERNS = ("tg_audio_*", "transcript_*", "vocmix_*", "vocorig_*", "vad_seg_*")
_STALE_DIR_PATTERN = "asr_*"  # covers the asr_, asr_hq_, asr_track_ and asr_in_ temp directories


def cleanup_stale_temp_files(max_age_hours: float = 24.0) -> None:
    """
    Clean up leftover temp artifacts (orphans left by a crash / SIGKILL).

    Args:
        max_age_hours: Only clean files older than this many hours. 0 cleans
            everything: the bot uses 0 at startup, since Telegram polling is
            exclusive by nature (two instances with the same token conflict), so any
            file with these prefixes at startup is left from the previous run and
            would otherwise wait for the next restart.
    """
    import glob
    import shutil
    import time

    cutoff = time.time() - max_age_hours * 3600
    tmp_dir = tempfile.gettempdir()
    removed = 0
    failed = 0
    for pattern in _STALE_FILE_PATTERNS:
        for path in glob.glob(os.path.join(tmp_dir, pattern)):
            try:
                if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                    os.remove(path)
                    removed += 1
            except OSError as e:
                failed += 1
                logger.warning(f"Failed to clean up leftover temp file {path} ({e})")
    for path in glob.glob(os.path.join(tmp_dir, _STALE_DIR_PATTERN)):
        try:
            if os.path.isdir(path) and os.path.getmtime(path) < cutoff:
                shutil.rmtree(path)
                removed += 1
        except OSError as e:
            failed += 1
            logger.warning(f"Failed to clean up leftover temp directory {path} ({e})")
    if removed:
        logger.info(f"Cleaned up {removed} leftover temp file(s)")
    if failed:
        logger.warning(f"Could not remove {failed} leftover temp file(s); the next cleanup will retry")
