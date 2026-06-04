"""pynput-based global hotkey listener.

Detects system-wide key presses and releases for push-to-talk
or toggle dictation modes. Uses pynput for cross-platform
keyboard event monitoring.
"""

from __future__ import annotations

import logging
import time
import threading
from typing import Any

from pynput import keyboard
from pynput.keyboard import Key, KeyCode

from voxzilla.hotkey.base import (
    HotkeyCallback,
    HotkeyEvent,
    HotkeyListener,
    HotkeyMode,
)

logger = logging.getLogger(__name__)


# Map config key names to pynput Key objects
_KEY_MAP: dict[str, Key | KeyCode] = {
    "ctrl": Key.ctrl,
    "ctrl_l": Key.ctrl_l,
    "ctrl_r": Key.ctrl_r,
    "cmd": Key.cmd,
    "cmd_l": Key.cmd_l,
    "cmd_r": Key.cmd_r,
    "alt": Key.alt,
    "alt_l": Key.alt_l,
    "alt_r": Key.alt_r,
    "shift": Key.shift,
    "shift_l": Key.shift_l,
    "shift_r": Key.shift_r,
    "fn": Key.f13,  # Fn key mapped to F13 (common macOS convention)
    "option": Key.alt,  # macOS alias
    "f1": Key.f1, "f2": Key.f2, "f3": Key.f3, "f4": Key.f4,
    "f5": Key.f5, "f6": Key.f6, "f7": Key.f7, "f8": Key.f8,
    "f9": Key.f9, "f10": Key.f10, "f11": Key.f11, "f12": Key.f12,
}


class PynputHotkeyListener(HotkeyListener):
    """Global hotkey listener using pynput.

    Monitors keyboard events system-wide and emits HotkeyEvents
    when the configured key is pressed or released.

    Supports both push-to-talk (hold-to-record) and toggle modes.
    On macOS, requires Accessibility permissions to be granted.
    """

    def __init__(
        self,
        key: str = "ctrl",
        mode: HotkeyMode = HotkeyMode.PUSH_TO_TALK,
        **kwargs: Any,
    ) -> None:
        """Initialize the pynput hotkey listener.

        Args:
            key: The key to monitor (e.g., 'ctrl', 'cmd', 'alt').
            mode: PUSH_TO_TALK or TOGGLE.
            **kwargs: Additional options.
        """
        super().__init__(key=key, mode=mode, **kwargs)

        pynput_key = _KEY_MAP.get(key.lower())
        if pynput_key is None:
            logger.warning(
                "Unknown key '%s'. Using 'ctrl'. Available: %s",
                key,
                list(_KEY_MAP.keys()),
            )
            pynput_key = Key.ctrl

        self._pynput_key = pynput_key
        self._listener: keyboard.Listener | None = None
        self._thread: threading.Thread | None = None
        self._is_pressed = False

        # Toggle state
        self._toggle_active = False

        # Debounce: ignore rapid key repeats
        self._last_event_time = 0.0
        self._debounce_ms = 50

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "pynput"

    @property
    def is_recording(self) -> bool:
        """Whether dictation is currently active (key held or toggle on)."""
        if self.mode == HotkeyMode.PUSH_TO_TALK:
            return self._is_pressed
        return self._toggle_active

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def is_pressed(self) -> bool:
        """Check if the hotkey is currently being held."""
        return self._is_pressed

    def _on_press(self, key: Key | KeyCode | None) -> None:
        """Internal handler for key press events."""
        if key is None:
            return

        if not self._is_target_key(key):
            return

        # Debounce
        now = time.monotonic() * 1000
        if now - self._last_event_time < self._debounce_ms:
            return
        self._last_event_time = now

        logger.debug("Hotkey pressed: %s", self.key)

        if self.mode == HotkeyMode.PUSH_TO_TALK:
            if not self._is_pressed:
                self._is_pressed = True
                self._notify(HotkeyEvent(
                    pressed=True,
                    key=self.key,
                    timestamp=now / 1000,
                ))
        else:
            # Toggle mode: flip state on each press
            if not self._is_pressed:
                self._is_pressed = True
                self._toggle_active = not self._toggle_active
                self._notify(HotkeyEvent(
                    pressed=self._toggle_active,
                    key=self.key,
                    timestamp=now / 1000,
                ))

    def _on_release(self, key: Key | KeyCode | None) -> None:
        """Internal handler for key release events."""
        if key is None:
            return

        if not self._is_target_key(key):
            return

        now = time.monotonic() * 1000

        logger.debug("Hotkey released: %s", self.key)

        if self.mode == HotkeyMode.PUSH_TO_TALK:
            if self._is_pressed:
                self._is_pressed = False
                self._notify(HotkeyEvent(
                    pressed=False,
                    key=self.key,
                    timestamp=now / 1000,
                ))
        else:
            self._is_pressed = False

    def _is_target_key(self, key: Key | KeyCode | None) -> bool:
        """Check if the given key matches the configured hotkey."""
        if key is None:
            return False
        # Direct match
        if key == self._pynput_key:
            return True
        # Handle left/right variants: ctrl_l/ctrl_r should match plain ctrl
        if hasattr(key, "name") and hasattr(self._pynput_key, "name"):
            key_base = key.name.rstrip("_lr")  # type: ignore[union-attr]
            target_base = self._pynput_key.name.rstrip("_lr")  # type: ignore[union-attr]
            return key_base == target_base
        return False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start listening for global hotkey events.

        Runs the pynput listener in a daemon thread.
        On macOS, the first call may trigger an Accessibility
        permissions prompt.
        """
        if self._listener is not None:
            logger.warning("Hotkey listener already running.")
            return

        logger.info(
            "Starting hotkey listener: key=%s, mode=%s",
            self.key,
            self.mode.value,
        )

        self._listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        self._listener.start()

        logger.info("Hotkey listener started. Press '%s' to dictate.", self.key)

    def stop(self) -> None:
        """Stop the hotkey listener."""
        if self._listener is None:
            return

        logger.info("Stopping hotkey listener...")
        self._listener.stop()
        self._listener = None
        self._is_pressed = False
        self._toggle_active = False
        logger.info("Hotkey listener stopped.")
