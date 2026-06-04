"""mlx-whisper ASR engine — optimized for Apple Silicon.

Uses Apple's MLX framework for GPU-accelerated Whisper inference.
This is the default and recommended engine for macOS with M-series chips,
achieving ~0.02-0.04 RTF (25-50x faster than real-time).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from voxzilla.asr.base import ASREngine, ASRResult, Segment

logger = logging.getLogger(__name__)


class MLXWhisperEngine(ASREngine):
    """ASR engine using mlx-whisper on Apple Silicon.

    Provides GPU-accelerated Whisper transcription via MLX.
    Automatically uses fp16 for speed and handles model downloading.

    Engine options:
        fp16: Use half-precision (default True, faster on M-series).
        batch_size: Transcription batch size (default 12).
    """

    def __init__(
        self,
        model_name: str = "large-v3-turbo",
        language: str = "auto",
        **kwargs: Any,
    ) -> None:
        """Initialize the mlx-whisper engine.

        Args:
            model_name: Whisper model size (e.g., 'large-v3-turbo').
            language: Language code or 'auto'.
            **kwargs: Additional options passed to mlx_whisper.transcribe.
        """
        super().__init__(model_name=model_name, language=language, **kwargs)
        self._loaded = False
        self._model: Any = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "mlx-whisper"

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load the mlx-whisper model.

        Downloads model weights from HuggingFace on first use.
        Subsequent calls are a no-op.
        """
        if self._loaded:
            return

        logger.info("Loading mlx-whisper model: %s", self.model_name)
        try:
            import mlx_whisper

            # mlx-whisper loads models lazily via the transcribe function,
            # but we can pre-load by checking if the model is cached.
            # The first call to transcribe will download if needed.
            self._model = mlx_whisper
            self._loaded = True
            logger.info("mlx-whisper model '%s' ready.", self.model_name)
        except ImportError:
            raise ImportError(
                "mlx-whisper is not installed. Install it with:\n"
                "  pip install mlx-whisper"
            )
        except Exception as exc:
            logger.error("Failed to load mlx-whisper: %s", exc)
            raise

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> ASRResult:
        """Transcribe audio using mlx-whisper.

        Args:
            audio: Float32 numpy array of audio samples.
            sample_rate: Sample rate in Hz (must be 16000 for Whisper).

        Returns:
            ASRResult with transcription, language, segments, and confidence.
        """
        if not self._loaded:
            self.load()

        import mlx_whisper

        # Ensure correct dtype and shape
        audio = np.asarray(audio, dtype=np.float32)

        # Build transcription options
        transcribe_options: dict[str, Any] = {
            "language": None if self.language == "auto" else self.language,
            "fp16": self.options.get("fp16", True),
            "path_or_hf_repo": f"mlx-community/whisper-{self.model_name}",
        }

        # Add optional parameters
        if "temperature" in self.options:
            transcribe_options["temperature"] = self.options["temperature"]
        if "compression_ratio_threshold" in self.options:
            transcribe_options["compression_ratio_threshold"] = self.options[
                "compression_ratio_threshold"
            ]

        logger.debug("Transcribing with mlx-whisper (model=%s, lang=%s)...",
                     self.model_name, self.language)

        result = mlx_whisper.transcribe(audio, **transcribe_options)

        # Parse segments
        segments = []
        for seg in result.get("segments", []):
            segments.append(
                Segment(
                    start=seg.get("start", 0.0),
                    end=seg.get("end", 0.0),
                    text=seg.get("text", "").strip(),
                    confidence=seg.get("confidence", 0.0),
                )
            )

        # Compute average confidence
        confidences = [s.confidence for s in segments if s.confidence > 0]
        avg_confidence = float(np.mean(confidences)) if confidences else 0.0

        return ASRResult(
            text=result.get("text", "").strip(),
            language=result.get("language", "en"),
            segments=segments,
            confidence=avg_confidence,
            engine_name=self.name,
            metadata={
                "model": self.model_name,
                "engine": "mlx-whisper",
            },
        )
