"""faster-whisper ASR engine — CPU-optimized via CTranslate2.

Uses the faster-whisper library which implements Whisper on top of
CTranslate2 for efficient CPU inference. This is the fallback engine
for Intel Macs, or for users who prefer CPU-only inference.

Supports int8 quantization for lower memory usage.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from voxzilla.asr.base import ASREngine, ASRResult, Segment

logger = logging.getLogger(__name__)


class FasterWhisperEngine(ASREngine):
    """ASR engine using faster-whisper (CTranslate2).

    CPU-optimized Whisper inference. Works on both Intel and Apple Silicon,
    though significantly slower on Apple Silicon compared to mlx-whisper.

    Engine options:
        compute_type: 'int8' (fast, low mem), 'int8_float16', 'float16', 'auto'.
        cpu_threads: Number of CPU threads (0 = auto).
        num_workers: Number of worker threads.
        vad_filter: Enable built-in VAD filter (default False).
    """

    def __init__(
        self,
        model_name: str = "large-v3-turbo",
        language: str = "auto",
        **kwargs: Any,
    ) -> None:
        """Initialize the faster-whisper engine.

        Args:
            model_name: Whisper model size (e.g., 'large-v3-turbo').
            language: Language code or 'auto'.
            **kwargs: Additional options passed to faster_whisper.
        """
        super().__init__(model_name=model_name, language=language, **kwargs)
        self._loaded = False
        self._model: Any = None

        # Default to int8 for efficiency
        self._compute_type = self.options.get("compute_type", "int8")
        self._cpu_threads = self.options.get("cpu_threads", 0)
        self._num_workers = self.options.get("num_workers", 1)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "faster-whisper"

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load the faster-whisper model.

        Downloads model weights on first use.
        """
        if self._loaded:
            return

        logger.info(
            "Loading faster-whisper model: %s (compute_type=%s, threads=%d)",
            self.model_name,
            self._compute_type,
            self._cpu_threads,
        )

        try:
            from faster_whisper import WhisperModel

            # Map model name to HuggingFace repo
            model_size = self.model_name
            # faster-whisper uses size strings like "large-v3-turbo" directly

            self._model = WhisperModel(
                model_size,
                device="cpu",
                compute_type=self._compute_type,
                cpu_threads=self._cpu_threads,
                num_workers=self._num_workers,
                download_root=None,  # Use default cache
            )
            self._loaded = True
            logger.info("faster-whisper model '%s' ready.", self.model_name)

        except ImportError:
            raise ImportError(
                "faster-whisper is not installed. Install it with:\n"
                "  pip install faster-whisper"
            )
        except Exception as exc:
            logger.error("Failed to load faster-whisper: %s", exc)
            raise

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> ASRResult:
        """Transcribe audio using faster-whisper.

        Args:
            audio: Float32 numpy array of audio samples.
            sample_rate: Sample rate in Hz.

        Returns:
            ASRResult with transcription, language, segments, and confidence.
        """
        if not self._loaded:
            self.load()

        # Ensure float32 and 1D (sounddevice returns 2D (samples, channels),
        # which causes CTranslate2 to OOM-kill the process on long audio)
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.squeeze()

        # Build options
        language = None if self.language == "auto" else self.language
        beam_size = self.options.get("beam_size", 5)
        vad_filter = self.options.get("vad_filter", False)

        logger.debug(
            "Transcribing with faster-whisper (model=%s, lang=%s, beam=%d)...",
            self.model_name,
            language or "auto",
            beam_size,
        )

        segments_raw, info = self._model.transcribe(
            audio,
            language=language,
            beam_size=beam_size,
            vad_filter=vad_filter,
        )

        # Collect segments
        segments = []
        full_text_parts: list[str] = []

        for seg in segments_raw:
            segments.append(
                Segment(
                    start=seg.start,
                    end=seg.end,
                    text=seg.text.strip(),
                    confidence=seg.avg_logprob,  # faster-whisper uses logprobs
                )
            )
            full_text_parts.append(seg.text.strip())

        full_text = " ".join(full_text_parts)

        # Compute average confidence from log probs
        confidences = [s.confidence for s in segments]
        avg_confidence = float(np.exp(np.mean(confidences))) if confidences else 0.0

        return ASRResult(
            text=full_text,
            language=info.language,
            segments=segments,
            confidence=avg_confidence,
            engine_name=self.name,
            metadata={
                "model": self.model_name,
                "engine": "faster-whisper",
                "duration_s": info.duration,
                "language_prob": info.language_probability,
            },
        )
