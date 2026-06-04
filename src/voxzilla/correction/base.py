"""Abstract base class for text correction engines.

Correction engines take raw ASR transcripts and produce clean, natural text
by removing filler words, resolving self-corrections, fixing punctuation, etc.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class CorrectionStyle(str, Enum):
    """Output style for corrected text."""

    AUTO = "auto"
    PROFESSIONAL = "professional"
    CASUAL = "casual"
    VERBATIM = "verbatim"


@dataclass
class CorrectionResult:
    """Result from a text correction engine."""

    corrected_text: str
    """The cleaned, corrected text."""

    original_text: str
    """The original raw transcript."""

    style: CorrectionStyle = CorrectionStyle.AUTO
    """The correction style that was applied."""

    model: str = "unknown"
    """The model used for correction."""

    latency_ms: float = 0.0
    """Correction latency in milliseconds."""

    metadata: dict[str, Any] = field(default_factory=dict)
    """Additional engine-specific metadata."""


class CorrectionEngine(ABC):
    """Abstract base class for text correction engines.

    Implementations post-process raw ASR transcripts to produce clean,
    publication-ready text. Engines can be local (LM Studio, Ollama) or
    a no-op passthrough.
    """

    def __init__(
        self,
        model: str,
        style: CorrectionStyle = CorrectionStyle.AUTO,
        temperature: float = 0.0,
        max_tokens: int = 512,
        **kwargs: Any,
    ) -> None:
        """Initialize the correction engine.

        Args:
            model: Model identifier (e.g., 'flowscribe-0.5b', 'qwen2.5-7b').
            style: Correction output style.
            temperature: LLM temperature for generation.
            max_tokens: Maximum tokens in the corrected output.
            **kwargs: Engine-specific options.
        """
        self.model = model
        self.style = style
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.options = kwargs

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable engine name (e.g., 'lm-studio')."""
        ...

    @abstractmethod
    async def correct(
        self,
        transcript: str,
        context: str | None = None,
    ) -> CorrectionResult:
        """Correct and clean a raw ASR transcript.

        Args:
            transcript: Raw text from the ASR engine.
            context: Optional context string (e.g., active app name, previous
                     messages) to inform the correction style.

        Returns:
            CorrectionResult with the cleaned text and metadata.
        """
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Check if the correction backend is available and healthy.

        Returns:
            True if the backend is reachable and the model is loaded.
        """
        ...
