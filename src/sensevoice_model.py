"""
SenseVoice-Small 模型模組。

使用 FunAudioLLM/SenseVoiceSmall（透過 funasr 載入），強制中文辨識。
輸出先經 rich_transcription_postprocess 清除情緒/事件標籤，
再以 OpenCC s2twp 轉換為台灣正體中文。

SenseVoice 不提供細粒度時間戳記，回傳 time_stamps=None，
transcriber 會以 VAD 段落時間補上段落級時間戳。
"""

from typing import Optional

from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess
from opencc import OpenCC

from .asr_base import ASRModelBase, ASRResult
from .config import AppConfig
from .logger import get_logger


class SenseVoiceASRModel(ASRModelBase):
    """SenseVoice-Small 模型封裝（適配 ASRModelBase 介面）。"""

    def __init__(self, model, config: AppConfig):
        self._model = model
        self._config = config
        self._logger = get_logger(__name__, config.log_level)
        # s2twp：簡體 → 台灣正體（含台灣慣用詞彙，如 軟件→軟體）
        self._s2twp = OpenCC("s2twp")

    def transcribe(
        self,
        audio: str,
        language: Optional[str] = None,
        return_time_stamps: bool = False,
    ) -> list[ASRResult]:
        """
        使用 SenseVoice-Small 轉錄音訊。

        Args:
            audio: WAV 音訊檔案路徑。
            language: 語言（此引擎固定強制 zh，參數不使用）。
            return_time_stamps: 是否回傳時間戳記（SenseVoice 無細粒度
                時間戳，一律回傳 None，由 transcriber 以 VAD 段落時間補齊）。

        Returns:
            list[ASRResult]: 轉錄結果列表。
        """
        self._logger.info(f"SenseVoice-Small 開始處理音訊：{audio}")

        outputs = self._model.generate(
            input=audio,
            cache={},
            language="zh",  # 強制中文，避免自動偵測誤判成其他語言
            use_itn=True,   # 反向文字正規化：輸出標點與阿拉伯數字
            batch_size_s=60,
        )

        self._logger.info("SenseVoice-Small 推論完成")

        if not outputs:
            return []

        # 清除 <|zh|><|NEUTRAL|> 等標籤，再轉台灣正體
        raw_text = outputs[0].get("text", "")
        text = rich_transcription_postprocess(raw_text)
        text = self._s2twp.convert(text).strip()

        return [ASRResult(text=text, language="zh", time_stamps=None)]


def load_sensevoice_model(config: AppConfig) -> SenseVoiceASRModel:
    """
    載入 SenseVoice-Small 模型。

    Args:
        config: 應用程式設定。

    Returns:
        SenseVoiceASRModel: 已初始化的 SenseVoice ASR 模型。
    """
    logger = get_logger(__name__, config.log_level)

    logger.info(f"正在載入 SenseVoice-Small 模型：{config.sensevoice_model_name}")
    logger.info(f"使用裝置：{config.device}")

    model = AutoModel(
        model=config.sensevoice_model_name,
        hub="hf",  # 從 HuggingFace 下載（遵循 HF_HOME 快取設定）
        device=config.device,
        disable_update=True,  # 關閉啟動時的 funasr 版本連網檢查
        disable_pbar=True,
    )

    logger.info("SenseVoice-Small 模型載入完成 ✓")
    return SenseVoiceASRModel(model, config)
