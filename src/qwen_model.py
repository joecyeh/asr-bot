"""
Qwen3-ASR 模型模組。

使用 Qwen/Qwen3-ASR-1.7B，支援多語言辨識與 ForcedAligner 時間戳記對齊。
"""

from typing import Optional

from qwen_asr import Qwen3ASRModel

from .asr_base import ASRModelBase, ASRResult, ASRSegment
from .config import AppConfig
from .logger import get_logger


class QwenASRModel(ASRModelBase):
    """Qwen3-ASR 模型封裝（適配 ASRModelBase 介面）。"""

    def __init__(self, qwen_model, config: AppConfig):
        self._model = qwen_model
        self._config = config
        self._logger = get_logger(__name__, config.log_level)

    def transcribe(
        self,
        audio: str,
        language: Optional[str] = None,
        return_time_stamps: bool = False,
    ) -> list[ASRResult]:
        """
        使用 Qwen3-ASR 轉錄音訊。

        Args:
            audio: WAV 音訊檔案路徑。
            language: 指定語言（None 為自動偵測）。
            return_time_stamps: 是否回傳時間戳記。

        Returns:
            list[ASRResult]: 轉錄結果列表。
        """
        results = self._model.transcribe(
            audio=audio,
            language=language,
            return_time_stamps=return_time_stamps,
        )

        if not results:
            return []

        # 轉換為標準化格式
        asr_results = []
        for r in results:
            time_stamps = None
            if return_time_stamps and hasattr(r, "time_stamps") and r.time_stamps:
                time_stamps = _merge_char_timestamps(r.time_stamps)

            asr_results.append(
                ASRResult(
                    text=r.text,
                    language=getattr(r, "language", ""),
                    time_stamps=time_stamps,
                )
            )

        return asr_results


# 用於斷句的標點符號
_SENTENCE_BREAKS = set("。！？!?")
# 停頓閾值（秒）：兩個字之間超過此間隔則斷句
_PAUSE_THRESHOLD = 0.5


def _merge_char_timestamps(char_timestamps: list) -> list[ASRSegment]:
    """
    將字元級時間戳合併為句子級段落。

    斷句依據：
      1. 遇到標點符號時斷句
      2. 兩個字之間停頓超過閾值時斷句

    Args:
        char_timestamps: Qwen ForcedAligner 回傳的字元級時間戳列表。

    Returns:
        list[ASRSegment]: 合併後的句子級段落列表。
    """
    if not char_timestamps:
        return []

    segments = []
    buf_text = []
    buf_start = char_timestamps[0].start_time

    for i, ts in enumerate(char_timestamps):
        buf_text.append(ts.text)

        is_last = (i == len(char_timestamps) - 1)
        is_punct = ts.text.strip() in _SENTENCE_BREAKS
        has_pause = (
            not is_last
            and char_timestamps[i + 1].start_time - ts.end_time > _PAUSE_THRESHOLD
        )

        if is_last or is_punct or has_pause:
            merged_text = "".join(buf_text).strip()
            if merged_text:
                segments.append(ASRSegment(
                    text=merged_text,
                    start_time=buf_start,
                    end_time=ts.end_time,
                ))
            buf_text = []
            if not is_last:
                buf_start = char_timestamps[i + 1].start_time

    return segments


def load_qwen_model(config: AppConfig) -> QwenASRModel:
    """
    載入 Qwen3-ASR 模型。

    Args:
        config: 應用程式設定。

    Returns:
        QwenASRModel: 已初始化的 Qwen ASR 模型。
    """
    logger = get_logger(__name__, config.log_level)

    logger.info(f"正在載入 Qwen3-ASR 模型：{config.qwen_model_name}")
    logger.info(f"使用裝置：{config.device}，資料型態：{config.dtype}")

    # 準備 ForcedAligner 參數
    forced_aligner = None
    forced_aligner_kwargs = None

    if config.enable_timestamps:
        forced_aligner = config.qwen_forced_aligner_name
        forced_aligner_kwargs = dict(
            dtype=config.dtype,
            device_map=config.device,
        )
        logger.info(f"啟用時間戳記，載入 ForcedAligner：{config.qwen_forced_aligner_name}")
    else:
        logger.info("未啟用時間戳記，跳過 ForcedAligner 載入")

    qwen_model = Qwen3ASRModel.from_pretrained(
        config.qwen_model_name,
        dtype=config.dtype,
        device_map=config.device,
        forced_aligner=forced_aligner,
        forced_aligner_kwargs=forced_aligner_kwargs,
        max_inference_batch_size=1,
        max_new_tokens=config.max_new_tokens,
    )

    logger.info("Qwen3-ASR 模型載入完成 ✓")
    return QwenASRModel(qwen_model, config)
