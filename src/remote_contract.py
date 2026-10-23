"""
本機 bot 與 Modal 遠端轉錄共用的名稱與資料格式。

兩端都 import 這個模組，名稱只在這裡定義一次；段落以 JSON 基本型別傳遞，
不傳 dataclass（cloudpickle 還原時兩邊都得有同一個型別）。
"""

from .asr_base import ASRSegment

APP_NAME = "asr-bot"
FUNCTION_NAME = "transcribe_job"
UPLOADS_VOLUME_NAME = "asr-bot-uploads"
MODELS_VOLUME_NAME = "asr-bot-models"
CACHE_VOLUME_NAME = "asr-bot-cache"
PROGRESS_DICT_NAME = "asr-bot-progress"

# 三個 Volume 在 Modal 容器內的掛載點
UPLOADS_MOUNT = "/uploads"
MODELS_MOUNT = "/models"
CACHE_MOUNT = "/cache"

# 容器閒置多久縮到零（modal_app 的 scaledown_window；bot /status 的閒置文字也由它算）
SCALEDOWN_WINDOW_SEC = 120
# 容器內 GPU 快照的取樣間隔（給 bot 的 /status）
GPU_SNAPSHOT_INTERVAL_SEC = 15
# 配給轉錄容器的記憶體（modal_app 的 memory）；容器裡讀不到真正的總量，/status 用它當分母
CONTAINER_MEMORY_MB = 16384


def gpu_snapshot_key(job_id: str) -> str:
    """進度 Dict 裡該件 GPU 快照的鍵；與階段文字分開，兩邊寫入才不會互蓋。"""
    return f"{job_id}:gpu"

# 隨每件工作送到遠端、套用到容器設定的管線參數。sidecar 層的 attn／decode
# 固定在遠端部署，不在此列；清單外的鍵遠端一律忽略。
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
    """段落轉成只含 JSON 基本型別的 dict 列表。"""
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
    還原 `segments_to_json` 的輸出；型別不符一律拋 ValueError。

    檢查要嚴格：例如 `{}` 或 `""` 若被當成空列表，使用者會收到「沒有語音」
    而不是錯誤。
    """
    if not isinstance(items, list):
        raise ValueError(f"segments 應為列表，收到 {type(items).__name__}")
    segments = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"段落應為 dict，收到 {type(item).__name__}")
        text, start, end, speaker = (
            item.get("text"), item.get("start"), item.get("end"), item.get("speaker")
        )
        if not isinstance(text, str) or not isinstance(speaker, str):
            raise ValueError(f"段落的 text／speaker 應為字串：{item!r}")
        if not all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in (start, end)):
            raise ValueError(f"段落的 start／end 應為數字：{item!r}")
        segments.append(
            ASRSegment(text=text, start_time=float(start), end_time=float(end), speaker=speaker)
        )
    return segments
