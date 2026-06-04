"""Factory for creating correction engine instances from configuration."""

from __future__ import annotations

import logging

from voxzilla.config import CorrectionConfig, CorrectionEngine as CorrectionEngineEnum
from voxzilla.correction.base import CorrectionEngine, CorrectionStyle

logger = logging.getLogger(__name__)


def create_correction_engine(config: CorrectionConfig) -> CorrectionEngine | None:
    """Create a correction engine instance from configuration.

    Args:
        config: Correction configuration section.

    Returns:
        Configured correction engine, or None if engine is 'none'.

    Raises:
        ValueError: If the configured engine is not supported.
    """
    engine_type = config.engine

    if engine_type == CorrectionEngineEnum.NONE:
        logger.info("Correction engine set to 'none' — raw transcripts will be used.")
        return None

    # Map config style string to CorrectionStyle enum
    style = CorrectionStyle(config.style.value)

    if engine_type == CorrectionEngineEnum.LM_STUDIO:
        from voxzilla.correction.lm_studio import LMStudioEngine

        logger.info(
            "Creating correction engine: lm-studio (model=%s, style=%s)",
            config.model,
            config.style,
        )
        return LMStudioEngine(
            model=config.model,
            base_url=config.base_url,
            style=style,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            timeout=config.timeout,
        )

    elif engine_type == CorrectionEngineEnum.OLLAMA:
        from voxzilla.correction.ollama import OllamaEngine

        logger.info(
            "Creating correction engine: ollama (model=%s, style=%s)",
            config.model,
            config.style,
        )
        return OllamaEngine(
            model=config.model,
            base_url=config.base_url,
            style=style,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            timeout=config.timeout,
        )

    else:
        raise ValueError(
            f"Unsupported correction engine: {engine_type}. "
            f"Choose from: {[e.value for e in CorrectionEngineEnum]}"
        )
