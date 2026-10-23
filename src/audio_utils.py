"""
Audio utilities.

Handles audio format conversion (m4a/ogg/mp3 → wav, plus the 44.1kHz stereo
intermediate file for Demucs), runs the vocal separation subprocess, and cleans up
temp files and leftovers.
"""

import os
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


def convert_to_wav(input_path: str, output_dir: str | None = None) -> str:
    """
    Convert an audio file to WAV.

    If the input is already WAV, return its path as is.
    Otherwise stream it through ffmpeg into a temp directory.

    Args:
        input_path: Path of the input audio file.
        output_dir: Output directory; None uses the system temp directory.

    Returns:
        str: Path of the WAV file.
    """
    ext = Path(input_path).suffix.lower()

    # Already wav: return it as is
    if ext == ".wav":
        logger.info(f"Audio is already WAV, no conversion needed: {input_path}")
        return input_path

    logger.info(f"Converting audio to WAV: {input_path} ({ext})")

    # Choose the output path
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="asr_")

    stem = Path(input_path).stem
    output_path = os.path.join(output_dir, f"{stem}.wav")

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


def _ffmpeg_convert(input_path: str, output_path: str, channels: int, rate: int) -> None:
    """Stream a PCM WAV out of an ffmpeg subprocess; RAM use is constant, whatever the file length."""
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", input_path,
            "-ac", str(channels), "-ar", str(rate),
            "-c:a", "pcm_s16le",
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


def _validate_wav_output(path: str, expect_duration_sec: float) -> None:
    """Validate the runner's WAV output: it exists, decodes, is 16kHz and has a sensible length."""
    import torchaudio

    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise RuntimeError(f"Vocal separation output is missing or empty: {path}")
    info = torchaudio.info(path)
    if info.sample_rate != 16_000:
        raise RuntimeError(f"Vocal separation output has an unexpected sample rate: {info.sample_rate}")
    duration = info.num_frames / info.sample_rate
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
        mix goes to VAD and ASR; the original goes to the separation quality
        check's VAD when the input was not converted.
    """
    import json
    import subprocess

    import torchaudio

    runner = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "sidecar",
        "vocal_separate.py",
    )
    # Both output paths start as None and are created inside the try, so when the
    # second mkstemp or torchaudio.info fails, the empty file already created does not
    # leak in /tmp
    mix_path = None
    orig_path = None
    try:
        fd, mix_path = tempfile.mkstemp(suffix=".wav", prefix="vocmix_")
        os.close(fd)
        fd, orig_path = tempfile.mkstemp(suffix=".wav", prefix="vocorig_")
        os.close(fd)

        info = torchaudio.info(hq_wav_path)
        duration_sec = info.num_frames / info.sample_rate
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
        logger.info(f"Vocal separation done: mix={mix_path}")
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
