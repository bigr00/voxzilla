"""Abstract base class for ASR engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Segment:
    """A segment of transcribed speech with timing information."""

    start: float  # Start time in seconds
    end: float  # End time in seconds
    text: str
    confidence: float = 1.0

    @property
    def duration(self) -> float:
        """Duration of the segment in seconds."""
        return self.end - self.start


@dataclass
class ASRResult:
    """Result from an ASR engine transcription."""

    text: str
    """The full transcription text."""

    language: str = "en"
    """Detected language code (e.g., 'en', 'de', 'fr')."""

    segments: list[Segment] = field(default_factory=list)
    """Individual transcription segments with timing."""

    confidence: float = 0.0
    """Overall transcription confidence (0.0–1.0)."""

    engine_name: str = "unknown"
    """Name of the ASR engine that produced this result."""

    metadata: dict[str, Any] = field(default_factory=dict)
    """Additional engine-specific metadata."""


class ASREngine(ABC):
    """Abstract base class for ASR (Automatic Speech Recognition) engines.

    Implementations must provide the transcribe method. Engines should
    handle model loading, language selection, and transcription.
    """

    def __init__(self, model_name: str, language: str = "auto", **kwargs: Any) -> None:
        """Initialize the ASR engine.

        Args:
            model_name: Whisper model size/name (e.g., 'large-v3-turbo').
            language: Language code or 'auto' for automatic detection.
            **kwargs: Engine-specific options.
        """
        self.model_name = model_name
        self.language = language
        self.options = kwargs

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable engine name (e.g., 'mlx-whisper')."""
        ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether the model has been loaded into memory."""
        ...

    @abstractmethod
    def load(self) -> None:
        """Load the ASR model into memory.

        This may download the model on first use. Subsequent calls
        should be a no-op if the model is already loaded.
        """
        ...

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> ASRResult:
        """Transcribe audio data to text.

        Args:
            audio: Float32 numpy array of audio samples.
            sample_rate: Sample rate of the audio in Hz.

        Returns:
            ASRResult with transcription text, language, segments, and confidence.
        """
        ...

    def unload(self) -> None:
        """Unload the model from memory. Default is a no-op."""
        pass
