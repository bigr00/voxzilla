"""Abstract base class for global hotkey listeners.

Hotkey listeners detect system-wide key presses and trigger callbacks
for push-to-talk or toggle dictation modes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any


class HotkeyMode(str, Enum):
    """Trigger mode for the hotkey."""

    PUSH_TO_TALK = "push_to_talk"
    TOGGLE = "toggle"


@dataclass
class HotkeyEvent:
    """Event emitted when the configured hotkey is pressed or released."""

    pressed: bool
    """True if the key was pressed, False if released."""

    key: str
    """The key that triggered the event."""

    timestamp: float
    """Unix timestamp of the event."""


HotkeyCallback = Callable[[HotkeyEvent], None]
"""Callback signature for hotkey events."""


class HotkeyListener(ABC):
    """Abstract base class for global hotkey listeners.

    Implementations detect platform-specific global keyboard events
    and invoke callbacks when the configured hotkey state changes.
    """

    def __init__(self, key: str, mode: HotkeyMode = HotkeyMode.PUSH_TO_TALK, **kwargs: Any) -> None:
        """Initialize the hotkey listener.

        Args:
            key: The key to listen for (e.g., 'ctrl', 'cmd', 'alt', 'shift').
                 Not the key string itself — the modifier that triggers dictation.
            mode: PUSH_TO_TALK (hold-to-record) or TOGGLE (press once).
            **kwargs: Engine-specific options.
        """
        self.key = key
        self.mode = mode
        self.options = kwargs
        self._callbacks: list[HotkeyCallback] = []

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable listener name (e.g., 'pynput-macos')."""
        ...

    @abstractmethod
    def is_pressed(self) -> bool:
        """Check if the hotkey is currently being held down.

        Returns:
            True if the hotkey is currently pressed.
        """
        ...

    def add_callback(self, callback: HotkeyCallback) -> None:
        """Register a callback for hotkey events.

        Args:
            callback: Function to call on hotkey press/release.
        """
        self._callbacks.append(callback)

    def remove_callback(self, callback: HotkeyCallback) -> None:
        """Unregister a previously added callback.

        Args:
            callback: The callback function to remove.
        """
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    def _notify(self, event: HotkeyEvent) -> None:
        """Notify all registered callbacks of a hotkey event.

        Args:
            event: The hotkey event to dispatch.
        """
        for callback in self._callbacks:
            try:
                callback(event)
            except Exception:
                # A callback should never crash the listener.
                pass

    @abstractmethod
    def start(self) -> None:
        """Start listening for global hotkey events."""
        ...

    @abstractmethod
    def stop(self) -> None:
        """Stop listening for global hotkey events."""
        ...
