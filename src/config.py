"""
應用程式設定管理模組。

從 .env 檔案讀取環境變數並提供統一的設定存取介面。
"""

import os
from dataclasses import dataclass, field

import torch
from dotenv import load_dotenv


@dataclass
class AppConfig:
    """應用程式設定。"""

    # Telegram
    telegram_bot_token: str = ""

    # ASR 引擎選擇（qwen / breeze）
    asr_engine: str = "breeze"

    # Qwen 模型設定
    qwen_model_name: str = "Qwen/Qwen3-ASR-1.7B"
    qwen_forced_aligner_name: str = "Qwen/Qwen3-ForcedAligner-0.6B"
    enable_timestamps: bool = True
    max_new_tokens: int = 512

    # Breeze 模型設定
    breeze_model_name: str = "MediaTek-Research/Breeze-ASR-25"
    # Breeze 本地模型路徑（exe 打包用，優先於 model_name）
    breeze_model_path: str = ""

    # VAD（語音活動偵測）
    enable_vad: bool = True
    # 語音判定門檻（0~1）：人聲偏小的錄音建議調低（如 0.3），避免小聲段落被當靜音
    vad_threshold: float = 0.5
    # 對話中的短應答（「嗯」「對啊」）常短於 500ms，故預設 250
    vad_min_speech_duration_ms: int = 250
    vad_min_silence_duration_ms: int = 250
    vad_merge_gap_sec: float = 0.35
    vad_max_segment_duration_sec: float = 20.0

    # 語者標籤（Speaker Diarization）
    enable_speaker_labels: bool = False
    hf_token: str = ""

    # 應用程式
    max_text_length: int = 4000

    # 日誌
    log_level: str = "INFO"

    # 裝置（自動偵測）
    device: str = field(init=False)
    dtype: torch.dtype = field(init=False, default=torch.bfloat16)

    def __post_init__(self):
        """自動偵測 CUDA 可用性。"""
        if torch.cuda.is_available():
            self.device = "cuda:0"
        else:
            self.device = "cpu"


def load_config() -> AppConfig:
    """
    從 .env 檔案載入設定。

    Returns:
        AppConfig: 應用程式設定實例。
    """
    load_dotenv()

    # 設定 HuggingFace 模型快取路徑
    hf_home = os.getenv("HF_HOME")
    if hf_home:
        os.environ["HF_HOME"] = hf_home

    config = AppConfig(
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
        asr_engine=os.getenv("ASR_ENGINE", "breeze"),
        qwen_model_name=os.getenv("QWEN_MODEL_NAME", "Qwen/Qwen3-ASR-1.7B"),
        qwen_forced_aligner_name=os.getenv(
            "QWEN_FORCED_ALIGNER_NAME", "Qwen/Qwen3-ForcedAligner-0.6B"
        ),
        enable_timestamps=os.getenv("ENABLE_TIMESTAMPS", "true").lower() == "true",
        max_new_tokens=int(os.getenv("MAX_NEW_TOKENS", "512")),
        breeze_model_name=os.getenv(
            "BREEZE_MODEL_NAME", "MediaTek-Research/Breeze-ASR-25"
        ),
        enable_vad=os.getenv("ENABLE_VAD", "true").lower() == "true",
        vad_threshold=float(os.getenv("VAD_THRESHOLD", "0.5")),
        vad_min_speech_duration_ms=int(os.getenv("VAD_MIN_SPEECH_DURATION_MS", "250")),
        vad_min_silence_duration_ms=int(os.getenv("VAD_MIN_SILENCE_DURATION_MS", "250")),
        vad_merge_gap_sec=float(os.getenv("VAD_MERGE_GAP_SEC", "0.35")),
        vad_max_segment_duration_sec=float(
            os.getenv("VAD_MAX_SEGMENT_DURATION_SEC", "20.0")
        ),
        enable_speaker_labels=os.getenv("ENABLE_SPEAKER_LABELS", "false").lower() == "true",
        hf_token=os.getenv("HF_TOKEN", ""),
        max_text_length=int(os.getenv("MAX_TEXT_LENGTH", "4000")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )

    return config


def create_gui_config() -> AppConfig:
    """
    建立 GUI 模式專用設定（CPU + Breeze，不讀取 .env）。

    Returns:
        AppConfig: GUI 模式設定實例。
    """
    config = AppConfig(
        asr_engine="breeze",
        enable_vad=True,
        enable_speaker_labels=False,
        enable_timestamps=True,
    )
    # 強制 CPU + float32（CPU 上 bfloat16 很慢或不支援）
    config.device = "cpu"
    config.dtype = torch.float32
    return config
