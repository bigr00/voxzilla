"""Recording indicator overlay window.

Shows a small, semi-transparent overlay when recording is in progress.
Displays a microphone icon and optional recording duration.
"""

from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger(__name__)


class RecordingOverlay:
    """A small recording indicator overlay for macOS.

    Shows a floating window with a microphone icon while recording.
    Uses tkinter for simplicity (bundled with Python on macOS).

    Typical usage:
        overlay = RecordingOverlay()
        overlay.show()
        # ... recording ...
        overlay.update_time(5.2)  # Show "5.2s"
        overlay.hide()
    """

    def __init__(self) -> None:
        """Initialize the recording overlay."""
        self._window: object | None = None
        self._label: object | None = None
        self._visible = False
        self._thread: threading.Thread | None = None

    @property
    def is_visible(self) -> bool:
        """Whether the overlay is currently shown."""
        return self._visible

    # ------------------------------------------------------------------
    # Show / Hide
    # ------------------------------------------------------------------

    def show(self) -> None:
        """Display the recording indicator overlay."""
        if self._visible:
            return

        logger.debug("Showing recording overlay.")

        try:
            import tkinter as tk

            self._window = tk.Tk()
            self._window.title("Voxzilla Recording")
            self._window.overrideredirect(True)  # No title bar
            self._window.attributes("-topmost", True)  # Always on top
            self._window.attributes("-alpha", 0.85)  # Semi-transparent

            # Position: top-center of screen
            screen_width = self._window.winfo_screenwidth()
            window_width = 220
            x = (screen_width - window_width) // 2
            y = 60
            self._window.geometry(f"{window_width}x60+{x}+{y}")

            # Style
            self._window.configure(bg="#1e1e2e")

            # Icon + text
            self._label = tk.Label(
                self._window,
                text="🎤  Recording...",
                font=("SF Pro Display", 16, "bold"),
                fg="#cdd6f4",
                bg="#1e1e2e",
            )
            self._label.pack(expand=True)

            self._visible = True

            # Run in background thread
            self._thread = threading.Thread(target=self._window.mainloop, daemon=True)
            self._thread.start()

        except ImportError:
            logger.debug("tkinter not available — overlay disabled.")
        except Exception as exc:
            logger.warning("Failed to create overlay window: %s", exc)

    def hide(self) -> None:
        """Hide the recording indicator overlay."""
        if not self._visible or self._window is None:
            return

        logger.debug("Hiding recording overlay.")

        try:
            self._window.after(0, self._window.destroy)
            self._visible = False
            self._window = None
            self._label = None
        except Exception as exc:
            logger.debug("Error hiding overlay: %s", exc)

    def update_time(self, seconds: float) -> None:
        """Update the elapsed recording time display.

        Args:
            seconds: Recording duration in seconds.
        """
        if not self._visible or self._label is None:
            return

        try:
            text = f"🎤  Recording...  {seconds:.1f}s"
            self._label.configure(text=text)
        except Exception:
            pass

    def set_status(self, status: str) -> None:
        """Update the overlay text with a status message.

        Args:
            status: Status text to display.
        """
        if not self._visible or self._label is None:
            return

        try:
            self._label.configure(text=status)
        except Exception:
            pass
