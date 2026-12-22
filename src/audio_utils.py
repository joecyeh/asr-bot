"""
Audio utilities.

Handles audio format conversion (m4a/ogg/mp3 → wav, plus the 44.1kHz stereo
intermediate file for Demucs), extracts the audio track of a video by stream copy,
runs the vocal separation subprocess, and cleans up temp files and leftovers.
"""

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from .logger import get_logger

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


def convert_to_wav(input_path: str, output_dir: str | None = None) -> str:
    """
    Convert an audio file to a 16kHz mono 16-bit PCM WAV.

    Every input is streamed through ffmpeg into a new file, a .wav input included: an
    uploaded file is parsed by ffmpeg only, and the WAV readers downstream see nothing
    but files this project wrote.

    Args:
        input_path: Path of the input audio file.
        output_dir: Output directory; None uses a new temp directory.

    Returns:
        str: Path of the converted WAV file.

    Raises:
        ValueError: The output path already exists (the input file itself included).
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
        _ffmpeg_convert(input_path, output_path, channels=1, rate=16000)
    except BaseException:  # KeyboardInterrupt too: Ctrl-C leaves no partly written large file
        if os.path.exists(output_path):
            os.remove(output_path)
        if os.path.basename(output_dir).startswith("asr_") and not os.listdir(output_dir):
            os.rmdir(output_dir)
        raise

    logger.info(f"Audio conversion done: {output_path}")
    return output_path


def convert_to_wav_hq(input_path: str) -> str:
    """
    Convert to a 44.1kHz stereo high-quality WAV (the input for Demucs).

    Vocal separation must not get 16kHz mono: downsampling first loses bandwidth and
    stereo cues for good, so it takes a separate high-quality intermediate file.
    Returns the temp file path; the caller cleans it up.
    """
    logger.info(f"Making the high-quality intermediate WAV (44.1kHz stereo): {input_path}")
    output_dir = tempfile.mkdtemp(prefix="asr_hq_")
    output_path = os.path.join(output_dir, Path(input_path).stem + "_hq.wav")
    try:
        _ffmpeg_convert(input_path, output_path, channels=2, rate=44100)
    except BaseException:  # KeyboardInterrupt too: Ctrl-C leaves no partly written large file
        if os.path.exists(output_path):
            os.remove(output_path)
        if not os.listdir(output_dir):
            os.rmdir(output_dir)
        raise
    return output_path


# Conversion timeout: converting to PCM is far faster than real time (4 hours measured
# 35 seconds), so 1 hour is a very safe limit. A hung ffmpeg (malformed or truncated
# stream) must not hold the transcription lock forever; on timeout subprocess reaps it
_FFMPEG_TIMEOUT_SEC = 3600


# Demuxers an audio input may be read with: the audio formats, plus every container an
# extracted video track can arrive in. ffmpeg picks a demuxer by content, so without this
# a DASH, HLS or ffconcat list named x.mp3 would make it read the files or URLs it lists
AUDIO_INPUT_FORMATS = "mov,mp3,ogg,flac,wav,aac,loas,asf,matroska,aiff,caf,amr,w64,mpegts,mpeg,avi"


def _ffmpeg_convert(input_path: str, output_path: str, channels: int, rate: int) -> None:
    """Stream a PCM WAV out of an ffmpeg subprocess; RAM use is constant, whatever the file length."""
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-format_whitelist", AUDIO_INPUT_FORMATS,
            "-i", input_path,
            "-ac", str(channels), "-ar", str(rate),
            "-c:a", "pcm_s16le",
            # Past 4 GB the RIFF length fields overflow (44.1 kHz stereo gets there in
            # about 6.7 hours) and readers lose the tail, so such output becomes RF64
            "-rf64", "auto",
            output_path,
        ],
        capture_output=True,
        text=True,
        timeout=_FFMPEG_TIMEOUT_SEC,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg conversion failed (exit {proc.returncode}): "
            f"{proc.stderr.strip()[-300:]}"
        )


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
        str: Path of the extracted audio file.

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
    return output_path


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
    model: str = "04573f0d",
    mix_ratio: float = 0.8,
) -> tuple[str, str]:
    """
    Vocal separation with Demucs (a subprocess in its own environment).

    Args:
        hq_wav_path: 44.1kHz stereo high-quality WAV (from convert_to_wav_hq).
        tool_python: Python interpreter of venv_diar (with demucs and torch cu126).
        model: Demucs model (default: the vocals specialist of htdemucs_ft).
        mix_ratio: Vocals mix ratio (asr_input = ratio*vocals + (1-ratio)*original).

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

        proc = subprocess.run(
            [
                tool_python, runner,
                "--wav", os.path.abspath(hq_wav_path),
                "--out-mix", mix_path,
                "--out-original", orig_path,
                "--model", model,
                "--mix-ratio", str(mix_ratio),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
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
    except Exception:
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
_STALE_DIR_PATTERN = "asr_*"  # covers both the asr_ and asr_hq_ temp directories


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
