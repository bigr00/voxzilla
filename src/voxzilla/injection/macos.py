"""macOS text injection via CGEvent and AppleScript.

Injects cleaned text into the currently focused application using:
1. Cmd+V paste via CGEvent (primary — fast, works in most apps)
2. AppleScript keystroke (fallback — for apps that block CGEvent)

Preserves and restores the user's clipboard contents.
"""

from __future__ import annotations

import logging
import subprocess
import time
from typing import Any

import pyperclip

from voxzilla.injection.base import InjectionResult, TextInjector

logger = logging.getLogger(__name__)


class MacOSTextInjector(TextInjector):
    """Text injector for macOS.

    Uses CoreGraphics events to simulate Cmd+V paste, with an
    AppleScript fallback for applications that block CGEvent paste.

    Clipboard contents are saved before injection and restored after,
    unless restore_clipboard is set to False.
    """

    def __init__(self, restore_clipboard: bool = True, paste_delay_ms: int = 50, **kwargs: Any) -> None:
        """Initialize the macOS text injector.

        Args:
            restore_clipboard: Save and restore clipboard contents.
            paste_delay_ms: Delay between copy and paste in ms.
            **kwargs: Additional options.
        """
        super().__init__(restore_clipboard=restore_clipboard, **kwargs)
        self.paste_delay_ms = paste_delay_ms

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "macos-cgevent"

    # ------------------------------------------------------------------
    # Injection
    # ------------------------------------------------------------------

    def inject(self, text: str) -> InjectionResult:
        """Inject text into the active application.

        Attempts CGEvent paste first, falls back to AppleScript.

        Args:
            text: The cleaned text to inject.

        Returns:
            InjectionResult indicating success/failure.
        """
        if not text:
            return InjectionResult(
                success=True,
                text_length=0,
                method="none",
            )

        # Save clipboard if configured
        saved_clipboard = None
        if self.restore_clipboard:
            try:
                saved_clipboard = pyperclip.paste()
            except Exception as exc:
                logger.warning("Failed to save clipboard: %s", exc)

        # Attempt primary method: CGEvent Cmd+V
        result = self._inject_via_cgevent(text)

        if not result.success:
            logger.info("CGEvent paste failed, trying AppleScript fallback...")
            result = self._inject_via_applescript(text)

        # Restore clipboard
        if self.restore_clipboard and saved_clipboard is not None:
            try:
                time.sleep(self.paste_delay_ms / 1000)
                pyperclip.copy(saved_clipboard)
            except Exception as exc:
                logger.warning("Failed to restore clipboard: %s", exc)

        return result

    # ------------------------------------------------------------------
    # CGEvent method (primary)
    # ------------------------------------------------------------------

    def _inject_via_cgevent(self, text: str) -> InjectionResult:
        """Inject text by simulating Cmd+V via CGEvent.

        This is the fastest and most reliable method for macOS.
        Works in most native and Electron apps.

        Args:
            text: Text to inject.

        Returns:
            InjectionResult.
        """
        try:
            # Write text to clipboard
            pyperclip.copy(text)
            time.sleep(self.paste_delay_ms / 1000)

            # Simulate Cmd+V using CGEvent
            from Quartz import (
                CGEventCreateKeyboardEvent,
                CGEventPost,
                CGEventSetFlags,
                kCGEventKeyDown,
                kCGEventKeyUp,
                kCGHIDEventTap,
                kCGEventFlagMaskCommand,
            )

            # kVK_ANSI_V = 9 on macOS
            VK_V = 9

            # Key down: Cmd+V
            cmd_v_down = CGEventCreateKeyboardEvent(None, VK_V, True)
            CGEventSetFlags(cmd_v_down, kCGEventFlagMaskCommand)
            CGEventPost(kCGHIDEventTap, cmd_v_down)

            time.sleep(self.paste_delay_ms / 1000 * 0.5)

            # Key up: Cmd+V
            cmd_v_up = CGEventCreateKeyboardEvent(None, VK_V, False)
            CGEventSetFlags(cmd_v_up, kCGEventFlagMaskCommand)
            CGEventPost(kCGHIDEventTap, cmd_v_up)

            logger.debug("Text injected via CGEvent Cmd+V (%d chars)", len(text))
            return InjectionResult(
                success=True,
                text_length=len(text),
                method="cgevent",
            )

        except ImportError:
            logger.debug("pyobjc-framework-Quartz not available for CGEvent")
            return InjectionResult(
                success=False,
                text_length=len(text),
                method="cgevent",
                error="pyobjc-framework-Quartz not installed",
            )
        except Exception as exc:
            logger.warning("CGEvent paste failed: %s", exc)
            return InjectionResult(
                success=False,
                text_length=len(text),
                method="cgevent",
                error=str(exc),
            )

    # ------------------------------------------------------------------
    # AppleScript method (fallback)
    # ------------------------------------------------------------------

    def _inject_via_applescript(self, text: str) -> InjectionResult:
        """Inject text via AppleScript keystroke command.

        Fallback for apps that block CGEvent paste (e.g., some
        security-conscious apps, virtual machines).

        Args:
            text: Text to inject.

        Returns:
            InjectionResult.
        """
        try:
            pyperclip.copy(text)
            time.sleep(self.paste_delay_ms / 1000)

            script = '''
            tell application "System Events"
                keystroke "v" using command down
            end tell
            '''

            result = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=10,
            )

            if result.returncode != 0:
                error_msg = result.stderr.strip()
                logger.warning("AppleScript paste failed: %s", error_msg)
                return InjectionResult(
                    success=False,
                    text_length=len(text),
                    method="applescript",
                    error=error_msg,
                )

            logger.debug("Text injected via AppleScript (%d chars)", len(text))
            return InjectionResult(
                success=True,
                text_length=len(text),
                method="applescript",
            )

        except subprocess.TimeoutExpired:
            return InjectionResult(
                success=False,
                text_length=len(text),
                method="applescript",
                error="AppleScript timed out",
            )
        except Exception as exc:
            logger.error("AppleScript injection failed: %s", exc)
            return InjectionResult(
                success=False,
                text_length=len(text),
                method="applescript",
                error=str(exc),
            )

    # ------------------------------------------------------------------
    # Active app detection
    # ------------------------------------------------------------------

    def get_active_app_name(self) -> str:
        """Get the name of the currently focused macOS application.

        Returns:
            Application name, or 'unknown' if detection fails.
        """
        try:
            script = '''
            tell application "System Events"
                set frontApp to name of first application process whose frontmost is true
                return frontApp
            end tell
            '''

            result = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=5,
            )

            if result.returncode == 0:
                return result.stdout.strip()
            return "unknown"

        except Exception as exc:
            logger.debug("Failed to get active app name: %s", exc)
            return "unknown"
