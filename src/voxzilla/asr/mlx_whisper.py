"""mlx-whisper ASR engine — optimized for Apple Silicon.

Uses Apple's MLX framework for GPU-accelerated Whisper inference.
This is the default and recommended engine for macOS with M-series chips,
achieving ~0.02-0.04 RTF (25-50x faster than real-time) on M1–M4.

On Apple M5 (Mac17,x), Metal GPU acceleration is **automatically disabled**
to work around known M5 GPU driver bugs in macOS 26.x that cause spurious
``metal::malloc`` buffer-allocation failures and bfloat16 shader mismatches.
Transcription runs on the CPU instead — slightly slower but reliable.

Environment variables:
    VOXZILLA_MLX_CPU_ONLY=1    Force CPU-only mode on any hardware.
    VOXZILLA_MLX_CPU_ONLY=0    Force GPU mode on M5 (may crash).
    VOXZILLA_MLX_FORCE_GPU=1   Override M5 auto-detection and use Metal GPU
                               at your own risk (expect crashes).
"""

from __future__ import annotations

import logging
import os
import platform
import subprocess
from typing import Any

import numpy as np

from voxzilla.asr.base import ASREngine, ASRResult, Segment

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# M5 hardware detection
# ------------------------------------------------------------------

def _is_apple_m5() -> bool:
    """Detect whether we are running on an Apple M5 chip.

    The M5 GPU family (AGXMetalG17X) on macOS 26.x has known Metal driver
    bugs that cause spurious buffer allocation failures and bfloat16 shader
    mismatches.  We check the sysctl model identifier string so we can
    automatically fall back to CPU-only inference.
    """
    if platform.system() != "Darwin":
        return False
    try:
        result = subprocess.run(
            ["sysctl", "-n", "hw.model"],
            capture_output=True, text=True, timeout=2,
        )
        model = result.stdout.strip()
        # M5 Mac models: Mac17,1 through Mac17,x
        return model.startswith("Mac17,")
    except Exception:
        return False


# Check if user has forced CPU-only mode (or explicitly overridden it)
_CPU_ONLY_ENV = os.environ.get("VOXZILLA_MLX_CPU_ONLY", "").strip()
_FORCE_GPU = os.environ.get("VOXZILLA_MLX_FORCE_GPU", "").strip() == "1"
_CPU_ONLY: bool

if _CPU_ONLY_ENV == "1":
    _CPU_ONLY = True
elif _CPU_ONLY_ENV == "0":
    _CPU_ONLY = False
elif _is_apple_m5() and not _FORCE_GPU:
    _CPU_ONLY = True
    logger.debug("Apple M5 detected — defaulting to CPU-only mode to avoid Metal driver bugs.")
else:
    _CPU_ONLY = False

# ------------------------------------------------------------------
# Monkey-patch: mx.as_strided() kwargs compatibility
# ------------------------------------------------------------------
# mlx-whisper 0.4.3 calls mx.as_strided(x, shape=shape, strides=strides)
# with keyword arguments. The mlx 0.31.x C++ binding (pybind11/nanobind)
# may reject kwargs for shape/strides in some environments even though
# the type stub marks them as keyword-capable.
#
# This wrapper converts kwargs to positional arguments so the call succeeds.
#
def _patch_as_strided() -> None:
    """Apply monkey-patch to mx.as_strided for kwargs compatibility."""
    try:
        import mlx.core as mx

        _original = mx.as_strided

        def _patched_as_strided(
            a: "mx.array",
            shape: "list[int] | None" = None,
            strides: "list[int] | None" = None,
            offset: int = 0,
            *,
            stream: "mx.Stream | None" = None,
        ) -> "mx.array":
            return _original(a, shape, strides, offset, stream=stream)  # type: ignore[call-arg]

        mx.as_strided = _patched_as_strided  # type: ignore[assignment]
        logger.debug("Applied mx.as_strided() kwargs compatibility patch.")
    except Exception:
        pass  # Best-effort; native kwargs support may already work


_patch_as_strided()


class MLXWhisperEngine(ASREngine):
    """ASR engine using mlx-whisper on Apple Silicon.

    Provides GPU-accelerated Whisper transcription via MLX.
    Automatically uses fp16 for speed and handles model downloading.

    Set VOXZILLA_MLX_CPU_ONLY=1 to force CPU-only inference (slower but
    avoids Metal GPU issues on bleeding-edge hardware).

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
        self._use_cpu = _CPU_ONLY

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
        """Load the mlx-whisper model eagerly.

        Pre-loads the full model into memory so that any hardware
        compatibility issues surface immediately at startup rather
        than during the first dictation.

        On newer Apple Silicon (e.g., M5), Metal GPU may fail with
        a buffer allocation error. Set VOXZILLA_MLX_CPU_ONLY=1 to
        use CPU-only inference as a workaround.
        """
        if self._loaded:
            return

        hf_repo = f"mlx-community/whisper-{self.model_name}"
        logger.info("Loading mlx-whisper model: %s", self.model_name)

        if self._use_cpu:
            if _is_apple_m5() and not _CPU_ONLY_ENV:
                logger.warning(
                    "Apple M5 detected — Metal GPU is disabled to avoid known "
                    "M5 driver bugs (buffer allocation errors, bfloat16 shader "
                    "mismatches). Set VOXZILLA_MLX_FORCE_GPU=1 to override."
                )
            else:
                logger.info("CPU-only mode enabled via VOXZILLA_MLX_CPU_ONLY=1")

        try:
            import mlx.core as mx
            from mlx_whisper.load_models import load_model as _load_whisper_model

            # Force CPU if requested
            if self._use_cpu:
                mx.set_default_device(mx.cpu)

            # Determine dtype for model weights
            fp16 = self.options.get("fp16", True)
            dtype = mx.float16 if fp16 else mx.float32

            # Eagerly load the model so crashes happen now, not during dictation
            logger.debug("Loading model weights from HuggingFace cache...")
            self._model = _load_whisper_model(hf_repo, dtype=dtype)
            logger.info("mlx-whisper model '%s' loaded and ready.", self.model_name)
            self._loaded = True

        except ImportError:
            raise ImportError(
                "mlx-whisper is not installed. Install it with:\n"
                "  pip install mlx-whisper"
            )
        except Exception as exc:
            logger.error("Failed to load mlx-whisper model: %s", exc)
            if not self._use_cpu:
                logger.error(
                    "Metal GPU error detected. Try setting VOXZILLA_MLX_CPU_ONLY=1 "
                    "to bypass Metal and use CPU-only inference."
                )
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

        import mlx.core as mx
        import mlx_whisper
        from mlx_whisper.transcribe import ModelHolder

        # Seed ModelHolder with our pre-loaded model so that
        # mlx_whisper.transcribe() reuses it instead of loading again.
        hf_repo = f"mlx-community/whisper-{self.model_name}"
        fp16 = self.options.get("fp16", True)
        dtype = mx.float16 if fp16 else mx.float32
        ModelHolder.model = self._model
        ModelHolder.model_path = hf_repo

        # Ensure correct dtype and 1D shape
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.squeeze()

        # Build transcription options
        transcribe_options: dict[str, Any] = {
            "language": None if self.language == "auto" else self.language,
            "fp16": fp16,
            "path_or_hf_repo": hf_repo,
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

    def unload(self) -> None:
        """Unload the model from memory."""
        if self._model is not None:
            from mlx_whisper.transcribe import ModelHolder
            ModelHolder.model = None
            ModelHolder.model_path = None
            self._model = None
        self._loaded = False
