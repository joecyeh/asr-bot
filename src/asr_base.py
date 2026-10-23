"""
ASR 模型抽象介面。

Shared ASR model interface: MOSS inside the GPU container and the remote client on
the bot side are called the same way.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ASRSegment:
    """單一時間戳記段落。"""

    text: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    speaker: str = ""


@dataclass
class ASRResult:
    """ASR 辨識結果（標準化格式）。"""

    text: str = ""
    language: str = ""
    time_stamps: Optional[list[ASRSegment]] = None


class ASRModelBase(ABC):
    """ASR 模型抽象基底類別。"""

    @abstractmethod
    def transcribe(
        self,
        audio: str,
        language: Optional[str] = None,
        return_time_stamps: bool = False,
    ) -> list[ASRResult]:
        """
        轉錄音訊檔案。

        Args:
            audio: WAV 音訊檔案路徑。
            language: 指定語言（None 為自動偵測）。
            return_time_stamps: 是否回傳時間戳記。

        Returns:
            list[ASRResult]: 轉錄結果列表。
        """
        ...
