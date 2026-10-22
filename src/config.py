"""
應用程式設定管理模組。

從 .env 檔案讀取環境變數並提供統一的設定存取介面。
"""

import math
import os
from dataclasses import dataclass, field

import torch
from dotenv import load_dotenv


# 支援的 ASR 引擎。firered = FireRedASR2-AED（sidecar）；
# breeze = Breeze-ASR-26 CT2（faster-whisper，台灣國語／台語，原生繁體）；
# moss = MOSS-Transcribe-Diarize（sidecar，轉錄＋語者分離＋時間戳一次完成）；
# modal = 同一條 MOSS 管線整檔交給 Modal 雲端 GPU 執行（src/modal_remote.py）。
# 更多舊引擎（qwen / sensevoice）保留在 git tag multi-engine-final。
SUPPORTED_ENGINES = ("firered", "breeze", "moss", "modal")

# MOSS sidecar 的 attention 實作選項（auto = 裝了 flash-attn 就用 FA2，否則 sdpa）
MOSS_ATTN_CHOICES = ("sdpa", "flash_attention_2", "auto")
MOSS_DECODE_CHOICES = ("hf", "fast")

# 獨立環境的基底目錄（FireRed sidecar 與語者/人聲分離的 venv 及權重，
# 隨專案放在 envs/，gitignored——這是生產依賴，不可刪除）。
# 由本檔案位置推導專案根目錄，容器內以相同絕對路徑掛載故同樣成立
_FIRERED_BASE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "envs"
)


@dataclass
class AppConfig:
    """應用程式設定。"""

    # Telegram
    telegram_bot_token: str = ""
    # 允許使用 Bot 的 Telegram user id 白名單（空 = 不限制）
    telegram_allowed_user_ids: frozenset = frozenset()
    # 自架 Bot API server 位址（如 http://localhost:8081；空 = 官方雲端 API）
    # 自架可解除雲端 API 的 20MB 下載限制；本專案另設 2000MB 輸入安全上限，
    # 見 docker-compose.yml
    telegram_api_base_url: str = ""
    # 自架 server 的共享檔案目錄（主機側路徑，對應容器內 /var/lib/telegram-bot-api）
    telegram_local_dir: str = ""

    # ASR 引擎（firered / breeze / moss / modal；見 SUPPORTED_ENGINES 註解）
    asr_engine: str = "firered"
    enable_timestamps: bool = True

    # 音檔時長上限（秒）。整檔解碼進 RAM，超長檔會壓垮 WSL2 記憶體，
    # bot 在進轉錄佇列前即拒絕；CLI 模式不受此限（本機刻意操作）
    max_audio_duration_sec: float = 14400.0

    # FireRed sidecar 設定（本專案測試組合為 Python 3.11 + torch 2.7.1，
    # 與主環境不同，故跑在獨立環境）
    firered_python: str = f"{_FIRERED_BASE}/venv_firered/bin/python"
    firered_code_dir: str = f"{_FIRERED_BASE}/FireRedASR2S/fireredasr2s"
    firered_model_dir: str = f"{_FIRERED_BASE}/pretrained_models/FireRedASR2-AED"
    firered_port: int = 8082
    # Bot 閒置多久後關閉 sidecar 釋放 VRAM；0 = 永不自動釋放
    # （所有引擎皆生效：firered / moss 關 sidecar，breeze 釋放 CT2 模型）
    firered_idle_timeout_sec: float = 1200.0

    # Breeze-ASR-26 CT2 設定（faster-whisper；HF repo id 或本地路徑，
    # 首次使用自動下載約 3GB 權重至 HF 快取）
    breeze_model: str = "paulpengtw/faster-whisper-Breeze-ASR-26"
    # CT2 compute type：CUDA 建議 float16；CPU 會自動退到 int8
    breeze_compute_type: str = "float16"

    # MOSS-Transcribe-Diarize sidecar 設定（Python 3.12 + transformers 5，
    # 自帶語者分離與時間戳，不走 VAD／pyannote 路徑）
    moss_python: str = f"{_FIRERED_BASE}/venv_moss/bin/python"
    moss_model_dir: str = f"{_FIRERED_BASE}/pretrained_models/MOSS-Transcribe-Diarize"
    moss_port: int = 8083
    # 單次送進模型的最長音訊（秒）。每秒音訊約 12.5 個 token，KV cache
    # 隨之線性成長、解碼也隨上下文變慢（RTX 4060 實測：5 分鐘窗 50 token/s、
    # 20 分鐘窗 27 token/s），視窗越小整體越快；10 分鐘在速度與跨窗語者
    # 對位穩定度間取捨。超長檔在 VAD 靜音處切窗、相鄰視窗重疊 30 秒對齊語者
    moss_window_sec: float = 600.0
    # attention 實作：sdpa / flash_attention_2 / auto（裝了 flash-attn 就用 FA2）。
    # RTX 4060 實測 FA2 解碼比 sdpa 慢 20-30%（5 分鐘窗 36 vs 50 token/s、
    # 20 分鐘窗 22 vs 27）、VRAM 峰值相同，故預設 sdpa。上述為 hf 解碼路徑實測；
    # moss_decode=fast 時語言模型改走自寫的 flash kvcache，本設定只影響 Whisper 編碼器
    moss_attn: str = "sdpa"
    # MOSS 解碼路徑（環境變數 MOSS_DECODE），可選值：
    #   fast（預設）：sidecar 自寫的解碼迴圈（flash-attn kvcache kernel + CUDA graph）。
    #       600 秒視窗生成約 2 倍快，10 分鐘檔本機端到端 264→128 秒。需要 CUDA 與 flash-attn，
    #       缺任一者 sidecar 自動退回 hf。輸出與 hf 文字相似度約 99%，差異為近乎平手的用字
    #       （和／跟、語助詞有無），同一輸入跨行程可能有極少量差異。
    #   hf：transformers generate()。輸出位元固定、可完全重現，速度約慢一倍。
    #       需要對照結果、懷疑 fast 輸出異常、或想省 VRAM 時切回 hf。
    moss_decode: str = "fast"
    # sidecar 啟動時把 torch 配置器上限設為「整卡剩餘顯存 − 此額度（MiB）」。WSL2 下顯存用完
    # 不會報 OOM 而是溢到系統記憶體停擺；有上限才會走 OOM→視窗減半重試。0 = 不設上限
    moss_vram_margin_mib: int = 512

    # 人聲增強前處理（使用 Demucs，於 venv_diar 子行程執行）：
    # 從吵雜背景抽出人聲 stem 再送 VAD/ASR，改善小聲＋噪音情境
    enable_vocal_separation: bool = False
    # Demucs 模型：htdemucs_ft 的 vocals specialist（單模型，避開完整 bag 4 倍成本）
    demucs_model: str = "04573f0d"
    # ASR 輸入混合比例：ratio*vocals + (1-ratio)*original（observation adding）
    vocal_mix_ratio: float = 0.8

    # VAD（語音活動偵測）
    enable_vad: bool = True
    # 語音判定門檻（0~1）：人聲偏小的錄音建議調低（如 0.3），避免小聲段落被當靜音
    vad_threshold: float = 0.5
    # 對話中的短應答（「嗯」「對啊」）常短於 500ms，故預設 250
    vad_min_speech_duration_ms: int = 250
    vad_min_silence_duration_ms: int = 250
    vad_merge_gap_sec: float = 0.35
    vad_max_segment_duration_sec: float = 20.0

    # 語者標籤（Speaker Diarization，pyannote community-1 於獨立環境執行）
    enable_speaker_labels: bool = False
    hf_token: str = ""
    diar_python: str = f"{_FIRERED_BASE}/venv_diar/bin/python"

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
            # 多數 CPU 無原生 bfloat16，強制 float32 避免極慢或不支援
            self.dtype = torch.float32


def _env_float(name: str, default: str) -> float:
    raw = os.getenv(name, default)
    try:
        return float(raw)
    except ValueError as e:
        raise ValueError(f"環境變數 {name} 必須是數字，目前為：{raw!r}") from e


def _env_int(name: str, default: str) -> int:
    raw = os.getenv(name, default)
    try:
        return int(raw)
    except ValueError as e:
        raise ValueError(f"環境變數 {name} 必須是整數，目前為：{raw!r}") from e


def _parse_allowed_user_ids(raw: str) -> frozenset:
    ids = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            ids.add(int(part))
        except ValueError as e:
            raise ValueError(
                f"TELEGRAM_ALLOWED_USER_IDS 需為逗號分隔的數字 user id，目前為：{raw!r}"
            ) from e
    return frozenset(ids)


def _validate_config(config: "AppConfig") -> None:
    """啟動階段驗證設定值，錯誤的設定立即報錯而非靜默出怪結果。"""
    if config.asr_engine.lower() not in SUPPORTED_ENGINES:
        raise ValueError(
            f"ASR_ENGINE 必須是 {' / '.join(SUPPORTED_ENGINES)} 其中之一，"
            f"目前為：{config.asr_engine!r}"
        )
    if not 0.0 <= config.vocal_mix_ratio <= 1.0:
        raise ValueError(
            f"VOCAL_MIX_RATIO 必須在 0~1 之間，目前為 {config.vocal_mix_ratio}"
        )
    if not 0.0 <= config.vad_threshold <= 1.0:
        raise ValueError(
            f"VAD_THRESHOLD 必須在 0~1 之間，目前為 {config.vad_threshold}"
            "（超出範圍會導致完全偵測不到語音或把噪音當語音）"
        )
    for name, value in [
        ("VAD_MIN_SPEECH_DURATION_MS", config.vad_min_speech_duration_ms),
        ("VAD_MIN_SILENCE_DURATION_MS", config.vad_min_silence_duration_ms),
        ("VAD_MERGE_GAP_SEC", config.vad_merge_gap_sec),
        ("VAD_MAX_SEGMENT_DURATION_SEC", config.vad_max_segment_duration_sec),
    ]:
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"環境變數 {name} 必須是非負的有限數值，目前為 {value}")
    if (
        not math.isfinite(config.max_audio_duration_sec)
        or config.max_audio_duration_sec <= 0
    ):
        raise ValueError(
            f"環境變數 MAX_AUDIO_DURATION_SEC 必須是正數，"
            f"目前為 {config.max_audio_duration_sec}"
        )
    if (
        not math.isfinite(config.firered_idle_timeout_sec)
        or config.firered_idle_timeout_sec < 0
    ):
        raise ValueError(
            "環境變數 FIRERED_IDLE_TIMEOUT_SEC 必須是非負的有限數值，"
            f"目前為 {config.firered_idle_timeout_sec}"
        )
    # 視窗下限 60 秒：更短的視窗語者對齊用的重疊區會佔掉大半內容
    if not math.isfinite(config.moss_window_sec) or config.moss_window_sec < 60:
        raise ValueError(
            f"環境變數 MOSS_WINDOW_SEC 必須是 ≥60 的有限數值，"
            f"目前為 {config.moss_window_sec}"
        )
    if config.moss_attn not in MOSS_ATTN_CHOICES:
        raise ValueError(
            f"MOSS_ATTN 必須是 {' / '.join(MOSS_ATTN_CHOICES)} 其中之一，"
            f"目前為：{config.moss_attn!r}"
        )
    if config.moss_vram_margin_mib < 0:
        raise ValueError(f"MOSS_VRAM_MARGIN_MIB 不可為負數，目前為：{config.moss_vram_margin_mib}")
    if config.moss_decode not in MOSS_DECODE_CHOICES:
        raise ValueError(
            f"MOSS_DECODE 必須是 {' / '.join(MOSS_DECODE_CHOICES)} 其中之一，"
            f"目前為：{config.moss_decode!r}"
        )


def load_config() -> AppConfig:
    """
    從 .env 檔案載入設定。

    Returns:
        AppConfig: 應用程式設定實例。
    """
    load_dotenv()

    config = AppConfig(
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
        telegram_allowed_user_ids=_parse_allowed_user_ids(
            os.getenv("TELEGRAM_ALLOWED_USER_IDS", "")
        ),
        telegram_api_base_url=os.getenv("TELEGRAM_API_BASE_URL", "").strip().rstrip("/"),
        telegram_local_dir=os.getenv("TELEGRAM_LOCAL_DIR", "").strip().rstrip("/"),
        asr_engine=os.getenv("ASR_ENGINE", "firered"),
        enable_timestamps=os.getenv("ENABLE_TIMESTAMPS", "true").lower() == "true",
        max_audio_duration_sec=_env_float("MAX_AUDIO_DURATION_SEC", "14400"),
        firered_python=os.getenv(
            "FIRERED_PYTHON", f"{_FIRERED_BASE}/venv_firered/bin/python"
        ),
        firered_code_dir=os.getenv(
            "FIRERED_CODE_DIR", f"{_FIRERED_BASE}/FireRedASR2S/fireredasr2s"
        ),
        firered_model_dir=os.getenv(
            "FIRERED_MODEL_DIR", f"{_FIRERED_BASE}/pretrained_models/FireRedASR2-AED"
        ),
        firered_port=_env_int("FIRERED_PORT", "8082"),
        firered_idle_timeout_sec=_env_float("FIRERED_IDLE_TIMEOUT_SEC", "1200"),
        breeze_model=os.getenv(
            "BREEZE_MODEL", "paulpengtw/faster-whisper-Breeze-ASR-26"
        ),
        breeze_compute_type=os.getenv("BREEZE_COMPUTE_TYPE", "float16"),
        moss_python=os.getenv("MOSS_PYTHON", f"{_FIRERED_BASE}/venv_moss/bin/python"),
        moss_model_dir=os.getenv(
            "MOSS_MODEL_DIR",
            f"{_FIRERED_BASE}/pretrained_models/MOSS-Transcribe-Diarize",
        ),
        moss_port=_env_int("MOSS_PORT", "8083"),
        moss_window_sec=_env_float("MOSS_WINDOW_SEC", "600"),
        moss_attn=os.getenv("MOSS_ATTN", "sdpa").strip().lower(),
        moss_decode=os.getenv("MOSS_DECODE", "fast").strip().lower(),
        moss_vram_margin_mib=int(os.getenv("MOSS_VRAM_MARGIN_MIB", "512")),
        enable_vocal_separation=os.getenv("ENABLE_VOCAL_SEPARATION", "false").lower() == "true",
        demucs_model=os.getenv("DEMUCS_MODEL", "04573f0d"),
        vocal_mix_ratio=_env_float("VOCAL_MIX_RATIO", "0.8"),
        enable_vad=os.getenv("ENABLE_VAD", "true").lower() == "true",
        vad_threshold=_env_float("VAD_THRESHOLD", "0.5"),
        vad_min_speech_duration_ms=_env_int("VAD_MIN_SPEECH_DURATION_MS", "250"),
        vad_min_silence_duration_ms=_env_int("VAD_MIN_SILENCE_DURATION_MS", "250"),
        vad_merge_gap_sec=_env_float("VAD_MERGE_GAP_SEC", "0.35"),
        vad_max_segment_duration_sec=_env_float("VAD_MAX_SEGMENT_DURATION_SEC", "20.0"),
        enable_speaker_labels=os.getenv("ENABLE_SPEAKER_LABELS", "false").lower() == "true",
        hf_token=os.getenv("HF_TOKEN", ""),
        diar_python=os.getenv(
            "DIAR_PYTHON", f"{_FIRERED_BASE}/venv_diar/bin/python"
        ),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )

    _validate_config(config)
    return config
