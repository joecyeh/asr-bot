"""
Abstract ASR model interface.

Shared ASR model interface: MOSS inside the GPU container and the remote client on
the bot side are called the same way.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ASRSegment:
    """A single timestamped segment."""

    text: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    speaker: str = ""


@dataclass
class ASRResult:
    """ASR recognition result (standard format)."""

    text: str = ""
    language: str = ""
    time_stamps: Optional[list[ASRSegment]] = None


class ASRModelBase(ABC):
    """Abstract base class of ASR models."""

    @abstractmethod
    def transcribe(
        self,
        audio: str,
        language: Optional[str] = None,
        return_time_stamps: bool = False,
    ) -> list[ASRResult]:
        """
        Transcribe an audio file.

        Args:
            audio: Path of the WAV audio file.
            language: Language to use (None detects it automatically).
            return_time_stamps: Whether to return timestamps.

        Returns:
            list[ASRResult]: The transcription results.
        """
        ...
