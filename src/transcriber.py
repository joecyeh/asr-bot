"""
Transcriber module.

Ties the ASR model, VAD and audio tools together into the full transcription flow.
"""

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
import math
import time
from typing import Optional

from .asr_base import ASRModelBase, ASRSegment
from .audio_utils import DamagedAudioError, convert_to_wav, cleanup_temp_files
from .config import AppConfig
from .logger import get_logger


class TranscriptionCancelled(Exception):
    """The user asked to stop the transcription (/stop); the caller reports it as cancelled, not as an error."""


def _check_cancelled(cancel_event) -> None:
    """Cooperative cancellation checkpoint: stop the transcription if cancel_event is set."""
    if cancel_event is not None and cancel_event.is_set():
        raise TranscriptionCancelled()


@dataclass
class TranscriptResult:
    """Transcription result."""

    # Plain text (no timestamps)
    text: str = ""
    # Detected language
    language: str = ""
    # Formatted text (with timestamps)
    formatted_text: str = ""
    # Raw timestamp data
    time_stamps: Optional[list] = None
    # False: nothing wrong with the audio. True: partly damaged, where is unknown.
    # A non-empty list of (start, end) seconds: the spans that could not be read
    audio_damaged: bool | list = False


def _report_progress(on_progress, text: str, logger) -> None:
    """Report the current stage; a failing callback only logs a warning and does not affect the transcription. Does nothing without a callback."""
    if on_progress is None:
        return
    try:
        on_progress(text)
    except Exception as e:
        logger.warning(f"Progress callback failed (transcription continues): {e}")


def _format_time(seconds: float) -> str:
    """
    Format seconds as MM:SS or HH:MM:SS.

    Args:
        seconds: Number of seconds.

    Returns:
        str: The formatted time string.
    """
    total_sec = int(seconds)
    hours = total_sec // 3600
    minutes = (total_sec % 3600) // 60
    secs = total_sec % 60

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


# Fixed text after the time range on the transcript line that marks a span of audio that
# could not be read. The bot looks for it to show English users an English marker, so
# changing it means releasing the bot and the GPU container together
DAMAGE_MARK = "（這段聲音損壞，無法辨識）"


def format_gap(gap: tuple[float, float]) -> tuple[str, str]:
    """
    Start and end of an unreadable span as users see them: whole seconds, the start
    rounded down and the end up, in the transcript's time format.
    """
    return _format_time(math.floor(gap[0])), _format_time(math.ceil(gap[1]))


def _format_transcript_with_timestamps(
    text: str,
    time_stamps: list,
    include_speakers: bool = False,
    include_timestamps: bool = True,
    gaps: list | None = None,
) -> str:
    """
    Merge the transcript text and timestamps into formatted text.

    Args:
        text: Raw transcript text.
        time_stamps: List of timestamps (ASRSegment).
        include_speakers: Whether to include speaker labels in the output.
        include_timestamps: Whether to include time ranges in the output
            (with ENABLE_TIMESTAMPS=false the speaker path still needs speaker
            labels and marker lines).
        gaps: Spans of the audio that could not be read, as (start, end) seconds in
            time order. Each gets a line of its own before the first segment that
            starts at or after it (after the last segment when there is none); the
            line always carries its time range, since that is what it is for.

    Returns:
        str: The formatted text.
    """
    if not time_stamps:
        return text

    def gap_line(gap) -> str:
        start, end = format_gap(gap)
        return f"[{start} - {end}]{DAMAGE_MARK}"

    pending_gaps = list(gaps or [])
    result_parts = []
    for ts in time_stamps:
        while pending_gaps and pending_gaps[0][0] <= ts.start_time:
            result_parts.append(gap_line(pending_gaps.pop(0)))
        prefix_parts = []
        if include_speakers and ts.speaker:
            prefix_parts.append(f"[{ts.speaker}]")
        if include_timestamps:
            start = _format_time(ts.start_time)
            end = _format_time(ts.end_time)
            prefix_parts.append(f"[{start} - {end}]")
        if prefix_parts:
            result_parts.append(f"{' '.join(prefix_parts)}  {ts.text}")
        else:
            result_parts.append(ts.text)

    return "\n".join(result_parts + [gap_line(gap) for gap in pending_gaps])


import re

# Hallucination loop detection: on quiet or noisy passages Whisper-family models output
# endless repeats such as "冰冰冰冰…" or "笑笑笑…". The thresholds are conservative so
# real speech (such as "對對對", "哈哈哈") is not filtered out.
_HALLUCINATION_PATTERNS = [
    re.compile(r"(.)\1{9,}"),        # one character 10+ times in a row
    re.compile(r"(..)\1{5,}"),       # a two-character phrase 6+ times in a row
    re.compile(r"(...)\1{4,}"),      # a three-character phrase 5+ times in a row
    re.compile(r"(.{4,6})\1{3,}"),   # a 4-6 character phrase 4+ times in a row (e.g. a "謝謝觀看" loop)
]


def _is_hallucination_loop(text: str) -> bool:
    """Whether the segment text is a hallucinated repeat loop."""
    return any(p.search(text) for p in _HALLUCINATION_PATTERNS)


def _join_texts(parts: list) -> str:
    """Join segment texts; when both sides of a join are ASCII letters or digits, add a space so they do not run together (e.g. okay+So)."""
    merged = ""
    for part in parts:
        if (
            merged
            and part
            and merged[-1].isascii() and merged[-1].isalnum()
            and part[0].isascii() and part[0].isalnum()
        ):
            merged += " "
        merged += part
    return merged


def _detect_speech(wav_path: str, config: AppConfig) -> list:
    """Detect speech segments with the production VAD settings (the quality check and the transcription downstream share the result)."""
    from .vad import detect_speech_segments

    return detect_speech_segments(
        wav_path,
        threshold=config.vad_threshold,
        min_speech_duration_ms=config.vad_min_speech_duration_ms,
        min_silence_duration_ms=config.vad_min_silence_duration_ms,
        merge_gap_sec=config.vad_merge_gap_sec,
        max_segment_duration_sec=config.vad_max_segment_duration_sec,
    )


def _separation_catastrophic(mix_cov: float, orig_cov: float, logger) -> bool:
    """
    Safety net for vocal separation: fall back for the whole file when the total VAD
    speech drops sharply after separation.

    The threshold (coverage <50% and at least 30 seconds less in absolute terms) only
    catches catastrophic failures: normal separation shrinks the VAD coverage a little
    anyway (background voices are removed), so it must not be too sensitive.
    """
    if orig_cov <= 0:
        return False
    # The smaller of the absolute threshold and half the original: a short file wiped
    # out entirely (e.g. all 20 s lost) must trigger too; long files keep the 30 seconds
    catastrophic = mix_cov < 0.5 * orig_cov and (
        (orig_cov - mix_cov) > min(30.0, 0.5 * orig_cov)
    )
    logger.info(
        f"Separation quality check: VAD coverage original {orig_cov:.0f}s → mix {mix_cov:.0f}s"
        f" ({'catastrophic, falling back' if catastrophic else 'passed'})"
    )
    return catastrophic


def transcribe_file(
    model: ASRModelBase,
    file_path: str,
    config: AppConfig,
    cancel_event=None,
    on_progress=None,
) -> TranscriptResult:
    """
    Transcribe an audio file.

    The remote engine gets the original file as is. Otherwise (inside the GPU
    container, or with the local engine) the file is converted, vocal-separated
    when enabled, and handed whole to the engine's transcribe_long, which segments
    it and labels speakers itself, together with the speech segments already found.

    Args:
        model: The loaded ASR model (ASRModelBase interface).
        file_path: Path of the audio file.
        config: Application settings.
        cancel_event: Optional threading.Event; once it is set, a running conversion
            or vocal separation subprocess is killed, the engine stops its window, and
            TranscriptionCancelled is raised. Only VAD, which runs in this process,
            finishes first.
        on_progress: Optional progress callback, called once on entering each
            stage (conversion, vocal separation, recognition; the remote container
            reports its stages through it) as on_progress(text). The remote
            engine instead calls on_progress(text, run=run) with the container
            run's id, or run=None for the client's own stages. Exceptions are
            swallowed.

    Returns:
        TranscriptResult: The transcription result.
    """
    # Remote engine (Modal): hand over the original file whole; conversion and
    # pre-processing run in the cloud
    if hasattr(model, "transcribe_remote"):
        return model.transcribe_remote(
            file_path, cancel_event=cancel_event, on_progress=on_progress
        )

    logger = get_logger(__name__, config.log_level)

    # 1. Convert the audio format (with vocal separation on, the 44.1k high-quality
    # intermediate file for Demucs is produced in parallel)
    logger.info(f"Processing audio file: {file_path}")
    _report_progress(on_progress, "轉檔", logger)
    started = time.perf_counter()
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-prep")
    hq_future = None
    temp_audio: list[str] = []

    def discard_unused_hq() -> None:
        """If the background 44.1k conversion's output goes unused (conversion failed / early cancel), wait for it and delete it so no ~600 MB file is left behind."""
        if hq_future is None:
            return
        try:
            path = hq_future.result()
        except Exception:
            return  # convert_to_wav_hq removes its partly written file itself when it fails
        if path not in temp_audio:
            cleanup_temp_files(path)

    if config.enable_vocal_separation:
        from .audio_utils import convert_to_wav_hq

        hq_future = pool.submit(convert_to_wav_hq, file_path, cancel_event=cancel_event)
    try:
        source_wav = convert_to_wav(file_path, cancel_event=cancel_event)
    except BaseException:
        discard_unused_hq()
        pool.shutdown(wait=False)
        raise
    logger.info(f"Audio conversion took {time.perf_counter() - started:.2f}s")
    is_temp = source_wav != file_path
    # Partial damage found by either conversion (the mix for the engine comes from the
    # 44.1k one): the transcript still goes out, with a notice. The located gaps are the
    # 16k conversion's; the 44.1k ones are used only when it has none
    damaged = bool(getattr(source_wav, "damage", ""))
    gaps = getattr(source_wav, "gaps", [])
    if damaged:
        logger.warning(f"The audio is partly damaged (16k conversion): {source_wav.damage}")

    # Audio for the engine: the 0.8 vocals + 0.2 original mix when vocal separation
    # passes, otherwise the converted original
    asr_wav = source_wav
    # Speech segments already found for asr_wav (a by-product of the separation quality
    # check), so VAD need not run again downstream
    speech = None

    try:
        # A cancel may have come during conversion: check before the expensive
        # pre-processing (Demucs etc.)
        _check_cancelled(cancel_event)

        # 1.5 Vocal separation (optional); any failure falls back to the original audio
        # without stopping the flow
        if config.enable_vocal_separation:
            from .audio_utils import separate_vocals

            logger.info("Running vocal separation (Demucs)...")
            _report_progress(on_progress, "人聲分離", logger)
            separation_started = time.perf_counter()
            orig_vad_future = None
            try:
                # Make room for Demucs: MOSS drops its caches and compiled graphs but keeps
                # its weights and process. A sidecar not running yet (cold container) is
                # started in the background after Demucs, overlapping the quality-check VAD.
                if hasattr(model, "release_gpu"):
                    model.release_gpu(cancel_event=cancel_event)

                # Demucs needs high-quality input (44.1kHz stereo), not 16k mono
                hq_wav = hq_future.result()
                temp_audio.append(hq_wav)
                # /stop while MOSS gave back its VRAM (/release waits for an inference
                # in progress): start neither the VAD below nor Demucs
                _check_cancelled(cancel_event)
                if getattr(hq_wav, "damage", ""):
                    logger.warning(f"The audio is partly damaged (44.1k conversion): {hq_wav.damage}")
                    damaged = True
                    gaps = gaps or getattr(hq_wav, "gaps", [])
                # The CPU is idle while Demucs (a GPU subprocess) runs: run the
                # quality-check VAD on the original meanwhile. source_wav and the
                # runner's orig16 are the same audio, only resampled along different paths
                orig_vad_future = pool.submit(_detect_speech, source_wav, config)
                mix_path, orig16_path = separate_vocals(
                    hq_wav,
                    config.diar_python,
                    model=config.demucs_model,
                    mix_ratio=config.vocal_mix_ratio,
                    cancel_event=cancel_event,
                )
                temp_audio.extend([mix_path, orig16_path])
                if hasattr(model, "start_in_background"):
                    model.start_in_background()

                # The Silero model has internal state and must not run on two threads at
                # once: wait for the run on the original first
                try:
                    orig_speech = orig_vad_future.result()
                    # /stop during that wait: do not start another VAD
                    _check_cancelled(cancel_event)
                    mix_speech = _detect_speech(mix_path, config)
                except TranscriptionCancelled:
                    raise
                except Exception as e:
                    logger.warning(f"Separation quality check failed; treating it as passed: {e}")
                    orig_speech = mix_speech = None
                    catastrophic = False
                else:
                    catastrophic = _separation_catastrophic(
                        sum(s.duration_sec for s in mix_speech),
                        sum(s.duration_sec for s in orig_speech),
                        logger,
                    )

                if catastrophic:
                    logger.warning("Vocal separation hit the catastrophic-quality threshold; using the original audio for the whole file")
                    # The background run was on source_wav, which is asr_wav here
                    speech = orig_speech
                else:
                    asr_wav = mix_path
                    speech = mix_speech
            except TranscriptionCancelled:
                # /stop during this stage is not a failed separation: no fallback to the
                # original, no engine start. The VAD on the original cannot be stopped
                # and the Silero model has internal state, so it ends before the next
                # file may start its own
                if orig_vad_future is not None:
                    wait([orig_vad_future])
                raise
            except Exception as e:
                logger.warning(f"Vocal separation failed; using the original audio: {e}")
                if isinstance(e, DamagedAudioError):
                    # Only the 44.1k conversion raises it; the 16k one read the same file
                    damaged = True
                if orig_vad_future is not None:
                    # cancel() cannot stop work already started, and the Silero model has
                    # internal state: wait for it to finish before VAD runs again
                    # downstream. It ran on source_wav, so reuse its result
                    try:
                        speech = orig_vad_future.result()
                    except Exception as vad_err:
                        logger.warning(f"VAD on the original failed; leaving it to run again downstream: {vad_err}")
            finally:
                logger.info(f"Vocal enhancement stage took {time.perf_counter() - separation_started:.2f}s")

        _check_cancelled(cancel_event)

        # 2. Transcribe: the engine segments the whole file itself and labels speakers
        _report_progress(on_progress, "語音辨識", logger)
        return _transcribe_self_diarizing(
            model, asr_wav, config, cancel_event, speech=speech,
            on_progress=on_progress, audio_damaged=gaps or damaged,
        )

    finally:
        discard_unused_hq()
        pool.shutdown(wait=False)
        if temp_audio:
            cleanup_temp_files(*temp_audio)
        if is_temp:
            cleanup_temp_files(source_wav)
        logger.info(f"Transcription flow finished in {time.perf_counter() - started:.2f}s total")


def _transcribe_self_diarizing(
    model,
    wav_path: str,
    config: AppConfig,
    cancel_event=None,
    speech=None,
    on_progress=None,
    audio_damaged: bool | list = False,
) -> TranscriptResult:
    """The engine (MOSS) segments the whole file and labels speakers itself."""
    logger = get_logger(__name__, config.log_level)

    logger.info("Running speech recognition (the engine labels speakers itself)...")
    segments: list[ASRSegment] = model.transcribe_long(
        wav_path, cancel_event=cancel_event, speech=speech, on_progress=on_progress
    )
    return result_from_segments(segments, config, audio_damaged)


def result_from_segments(
    segments: list[ASRSegment], config: AppConfig, audio_damaged: bool | list = False
) -> TranscriptResult:
    """
    Build the transcript from speaker-labelled segments (shared by the container
    pipeline and the remote client).

    Time ranges follow config.enable_timestamps; speaker labels are always included.
    audio_damaged (see TranscriptResult) is kept on the result; when it lists the
    unreadable spans, each is marked by a line in the formatted text, which the
    plain text and the segments leave out.
    Returns a result without text when there are no segments.
    """
    logger = get_logger(__name__, config.log_level)
    if audio_damaged:
        where = "position unknown"
        if isinstance(audio_damaged, list):
            where = ", ".join("{}-{}".format(*format_gap(gap)) for gap in audio_damaged)
        logger.warning(f"The audio is partly damaged ({where})")
    if not segments:
        logger.warning("The model returned no segments")
        return TranscriptResult(audio_damaged=audio_damaged)

    merged_text = _join_texts([s.text for s in segments])
    speakers = {s.speaker for s in segments if s.speaker}
    logger.info(
        f"Speech recognition done: {len(speakers)} speaker(s), {len(segments)} segment(s)"
    )
    formatted_text = _format_transcript_with_timestamps(
        merged_text, segments, include_speakers=True,
        include_timestamps=config.enable_timestamps,
        gaps=audio_damaged if isinstance(audio_damaged, list) else None,
    )
    return TranscriptResult(
        text=merged_text,
        language="zh",
        formatted_text=formatted_text,
        time_stamps=segments,
        audio_damaged=audio_damaged,
    )

