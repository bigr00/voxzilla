"""Factory for creating hotkey listener instances."""

from __future__ import annotations

import logging

from voxzilla.config import HotkeyConfig, HotkeyMode as ConfigHotkeyMode
from voxzilla.hotkey.base import HotkeyListener, HotkeyMode

logger = logging.getLogger(__name__)


def create_hotkey_listener(config: HotkeyConfig) -> HotkeyListener:
    """Create a hotkey listener from configuration.

    Args:
        config: Hotkey configuration section.

    Returns:
        Configured hotkey listener.
    """
    from voxzilla.hotkey.listener import PynputHotkeyListener

    mode = HotkeyMode(config.mode.value)

    logger.info("Creating pynput hotkey listener (key=%s, mode=%s)", config.key, mode)
    return PynputHotkeyListener(key=config.key, mode=mode)
