"""
Breeze-ASR-25 模型模組。

使用 MediaTek-Research/Breeze-ASR-25（基於 Whisper-large-v2 微調），
專為繁體中文與中英混用情境最佳化。
"""

import torch
import torchaudio
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    AutomaticSpeechRecognitionPipeline,
)

from .asr_base import ASRModelBase, ASRResult, ASRSegment
from .config import AppConfig
from .logger import get_logger


class BreezeASRModel(ASRModelBase):
    """Breeze-ASR-25 模型封裝。"""

    def __init__(self, processor, model, pipeline, config: AppConfig):
        self._processor = processor
        self._model = model
        self._pipeline = pipeline
        self._config = config
        self._logger = get_logger(__name__, config.log_level)

    def transcribe(
        self,
        audio: str,
        language=None,
        return_time_stamps: bool = False,
    ) -> list[ASRResult]:
        """
        使用 Breeze-ASR-25 轉錄音訊。

        Args:
            audio: WAV 音訊檔案路徑。
            language: 語言（Breeze 預設為繁體中文，此參數暫不使用）。
            return_time_stamps: 是否回傳時間戳記。

        Returns:
            list[ASRResult]: 轉錄結果列表。
        """
        self._logger.info(f"Breeze-ASR-25 開始處理音訊：{audio}")

        # 載入音訊
        waveform, sample_rate = torchaudio.load(audio)

        # 確保 mono, 16kHz（防禦性：直接傳入 .wav 時 audio_utils 不轉換）
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != 16_000:
            waveform = torchaudio.transforms.Resample(sample_rate, 16_000)(waveform)

        waveform = waveform.squeeze().numpy()

        # 推論
        output = self._pipeline(
            waveform,
            return_timestamps=return_time_stamps,
        )

        self._logger.info("Breeze-ASR-25 推論完成")

        # 5. 解析結果
        text = output.get("text", "").strip()

        time_stamps = None
        if return_time_stamps and "chunks" in output:
            time_stamps = []
            for chunk in output["chunks"]:
                ts = chunk.get("timestamp", (0.0, 0.0))
                start = ts[0] if ts[0] is not None else 0.0
                end = ts[1] if ts[1] is not None else start
                time_stamps.append(
                    ASRSegment(
                        text=chunk.get("text", "").strip(),
                        start_time=float(start),
                        end_time=float(end),
                    )
                )

        result = ASRResult(
            text=text,
            language="zh",  # Breeze 主要針對繁體中文
            time_stamps=time_stamps,
        )

        return [result]


def load_breeze_model(config: AppConfig) -> BreezeASRModel:
    """
    載入 Breeze-ASR-25 模型。

    Args:
        config: 應用程式設定。

    Returns:
        BreezeASRModel: 已初始化的 Breeze ASR 模型。
    """
    logger = get_logger(__name__, config.log_level)

    # 優先使用本地路徑（exe 打包模式）
    model_name = config.breeze_model_path or config.breeze_model_name
    logger.info(f"正在載入 Breeze-ASR-25 模型：{model_name}")
    logger.info(f"使用裝置：{config.device}，資料型態：{config.dtype}")

    # 載入 processor
    processor = WhisperProcessor.from_pretrained(model_name)

    # 載入模型
    model = WhisperForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=config.dtype,
    ).to(config.device).eval()

    pipeline = AutomaticSpeechRecognitionPipeline(
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        chunk_length_s=30,  # 必須設為 30，開啟 HF Pipeline 對 >30s 長音檔的強力自動分塊能力
        torch_dtype=config.dtype,  # 明確指定，避免部分 transformers 版本 fp32 特徵餵進 bf16 模型
    )

    logger.info("Breeze-ASR-25 模型載入完成 ✓")

    return BreezeASRModel(processor, model, pipeline, config)
