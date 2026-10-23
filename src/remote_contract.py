"""
Names and data format shared by the local bot and the Modal remote transcription.

Both sides import this module, so each name is defined only here; segments travel as
plain JSON types, not dataclasses (restoring them with cloudpickle would need the same
type on both sides).
"""

from .asr_base import ASRSegment

APP_NAME = "asr-bot"
FUNCTION_NAME = "transcribe_job"
UPLOADS_VOLUME_NAME = "asr-bot-uploads"
MODELS_VOLUME_NAME = "asr-bot-models"
CACHE_VOLUME_NAME = "asr-bot-cache"
PROGRESS_DICT_NAME = "asr-bot-progress"

# Mount points of the three Volumes in the Modal container
UPLOADS_MOUNT = "/uploads"
MODELS_MOUNT = "/models"
CACHE_MOUNT = "/cache"

# How long an idle container lasts before scaling to zero (modal_app's scaledown_window;
# the bot's /status idle text is computed from it too)
SCALEDOWN_WINDOW_SEC = 120
# Sampling interval of GPU snapshots in the container (for the bot's /status)
GPU_SNAPSHOT_INTERVAL_SEC = 15
# Memory given to the transcription container (modal_app's memory); the real total cannot
# be read inside the container, so /status uses this as the denominator
CONTAINER_MEMORY_MB = 16384


def gpu_snapshot_key(job_id: str) -> str:
    """Key of the job's GPU snapshot in the progress Dict; kept apart from the stage text so the two writers do not overwrite each other."""
    return f"{job_id}:gpu"

# Pipeline settings sent with each job and applied to the container's settings. The
# sidecar-level attn / decode are fixed in the remote deployment and not listed; the
# remote ignores any key not on the list.
PIPELINE_SETTING_KEYS = (
    "enable_vocal_separation",
    "demucs_model",
    "vocal_mix_ratio",
    "vad_threshold",
    "vad_min_speech_duration_ms",
    "vad_min_silence_duration_ms",
    "vad_merge_gap_sec",
    "vad_max_segment_duration_sec",
    "moss_window_sec",
)


def segments_to_json(segments: list[ASRSegment]) -> list[dict]:
    """Turn segments into a list of dicts holding only plain JSON types."""
    return [
        {
            "text": seg.text,
            "start": float(seg.start_time),
            "end": float(seg.end_time),
            "speaker": seg.speaker,
        }
        for seg in segments
    ]


def segments_from_json(items: list[dict]) -> list[ASRSegment]:
    """
    Restore the output of `segments_to_json`; any type mismatch raises ValueError.

    The checks must be strict: if `{}` or `""` were taken as an empty list, the user
    would get the no-speech message instead of an error.
    """
    if not isinstance(items, list):
        raise ValueError(f"segments must be a list, got {type(items).__name__}")
    segments = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"A segment must be a dict, got {type(item).__name__}")
        text, start, end, speaker = (
            item.get("text"), item.get("start"), item.get("end"), item.get("speaker")
        )
        if not isinstance(text, str) or not isinstance(speaker, str):
            raise ValueError(f"A segment's text / speaker must be strings: {item!r}")
        if not all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in (start, end)):
            raise ValueError(f"A segment's start / end must be numbers: {item!r}")
        segments.append(
            ASRSegment(text=text, start_time=float(start), end_time=float(end), speaker=speaker)
        )
    return segments
