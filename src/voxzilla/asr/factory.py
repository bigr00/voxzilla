"""Factory for creating ASR engine instances from configuration."""

from __future__ import annotations

import logging

from voxzilla.asr.base import ASREngine
from voxzilla.config import ASRConfig, ASREngine as ASREngineEnum

logger = logging.getLogger(__name__)


def create_asr_engine(config: ASRConfig) -> ASREngine:
    """Create an ASR engine instance from configuration.

    Args:
        config: ASR configuration section.

    Returns:
        Configured ASR engine instance.

    Raises:
        ValueError: If the configured engine is not supported.
    """
    engine_type = config.engine

    if engine_type == ASREngineEnum.MLX_WHISPER:
        from voxzilla.asr.mlx_whisper import MLXWhisperEngine

        logger.info("Creating ASR engine: mlx-whisper (model=%s)", config.model)
        return MLXWhisperEngine(
            model_name=config.model,
            language=config.language,
            beam_size=config.beam_size,
            fp16=config.fp16,
        )

    elif engine_type == ASREngineEnum.FASTER_WHISPER:
        from voxzilla.asr.faster_whisper import FasterWhisperEngine

        logger.info("Creating ASR engine: faster-whisper (model=%s)", config.model)
        return FasterWhisperEngine(
            model_name=config.model,
            language=config.language,
            beam_size=config.beam_size,
            compute_type=getattr(config, "compute_type", "int8"),
            cpu_threads=getattr(config, "cpu_threads", 0),
        )

    else:
        raise ValueError(
            f"Unsupported ASR engine: {engine_type}. "
            f"Choose from: {[e.value for e in ASREngineEnum]}"
        )
