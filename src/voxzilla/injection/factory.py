"""Factory for creating text injector instances."""

from __future__ import annotations

import logging
import platform

from voxzilla.config import InjectionConfig
from voxzilla.injection.base import TextInjector

logger = logging.getLogger(__name__)


def create_injector(config: InjectionConfig) -> TextInjector:
    """Create a text injector for the current platform.

    Args:
        config: Injection configuration section.

    Returns:
        Platform-appropriate text injector.

    Raises:
        RuntimeError: If the current platform is not supported.
    """
    system = platform.system()

    if system == "Darwin":
        from voxzilla.injection.macos import MacOSTextInjector

        logger.info("Creating macOS text injector")
        return MacOSTextInjector(
            restore_clipboard=config.restore_clipboard,
            paste_delay_ms=config.paste_delay_ms,
        )

    else:
        raise RuntimeError(
            f"Unsupported platform for text injection: {system}. "
            "Voxzilla v1 supports macOS. Windows/Linux support is coming soon."
        )
