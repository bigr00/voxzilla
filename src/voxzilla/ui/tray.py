"""macOS system tray (menu bar) application.

Provides a menu bar icon for Voxzilla with quick access to
start/stop dictation, settings, and status information.
Uses the rumps library for native macOS menu bar integration.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)


class VoxzillaTrayApp:
    """macOS menu bar application for Voxzilla.

    Shows a 🦖 or 🎤 icon in the menu bar with a dropdown menu
    for controlling dictation and viewing status.

    Typical usage:
        tray = VoxzillaTrayApp(daemon)
        tray.run()  # Blocks — runs the Cocoa event loop
    """

    def __init__(self, daemon: Any) -> None:
        """Initialize the tray application.

        Args:
            daemon: VoxzillaDaemon instance to control.
        """
        self._daemon = daemon
        self._app: Any = None

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Start the menu bar application.

        This blocks the current thread and runs the Cocoa event loop.
        Call from the main thread.
        """
        try:
            import rumps
        except ImportError:
            logger.error(
                "rumps is not installed. Install it with: pip install rumps"
            )
            return

        class _VoxzillaRumpsApp(rumps.App):
            def __init__(self, daemon: Any) -> None:
                super().__init__(
                    name="Voxzilla",
                    title="🦖",
                    quit_button="Quit Voxzilla",
                )
                self._daemon = daemon
                self._setup_menu()

            def _setup_menu(self) -> None:
                """Build the menu bar menu."""
                # Status display
                self.status_item = rumps.MenuItem("Status: Idle", callback=None)
                self.menu.add(self.status_item)
                self.menu.add(rumps.separator)

                # Start/Stop
                self.start_stop_item = rumps.MenuItem(
                    "Start Dictation",
                    callback=self._toggle_dictation,
                )
                self.menu.add(self.start_stop_item)

                # Settings
                self.menu.add(rumps.MenuItem(
                    "Open Config",
                    callback=self._open_config,
                ))
                self.menu.add(rumps.MenuItem(
                    "Model Info",
                    callback=self._model_info,
                ))

                # Separator
                self.menu.add(rumps.separator)

                # Health
                self.health_item = rumps.MenuItem("Check Health", callback=self._check_health)
                self.menu.add(self.health_item)

            # --- Callbacks ---

            def _toggle_dictation(self, sender: rumps.MenuItem) -> None:
                """Start or stop the dictation daemon."""
                if self._daemon.is_running:
                    self._daemon.stop()
                    sender.title = "Start Dictation"
                    self.title = "🦖"
                    self.status_item.title = "Status: Stopped"
                else:
                    # Start daemon in background thread
                    def _start() -> None:
                        self._daemon.start()

                    t = threading.Thread(target=_start, daemon=True)
                    t.start()
                    sender.title = "Stop Dictation"
                    self.title = "🎤"
                    self.status_item.title = "Status: Running"

            def _open_config(self, sender: rumps.MenuItem) -> None:
                """Open the config file in the default editor."""
                import subprocess

                from voxzilla.config import VoxzillaConfig

                path = VoxzillaConfig._default_user_path()
                if path.exists():
                    subprocess.run(["open", str(path)])
                else:
                    rumps.alert(
                        title="No Config Found",
                        message="Run 'voxzilla setup' first to create a configuration file.",
                    )

            def _model_info(self, sender: rumps.MenuItem) -> None:
                """Show model information dialog."""
                from voxzilla.config import VoxzillaConfig

                try:
                    config = VoxzillaConfig.load()
                    msg = (
                        f"ASR Engine: {config.asr.engine.value}\n"
                        f"ASR Model: {config.asr.model}\n"
                        f"Correction: {config.correction.engine.value}\n"
                        f"Correction Model: {config.correction.model}\n"
                        f"Style: {config.correction.style.value}"
                    )
                except Exception:
                    msg = "Could not load configuration."

                rumps.alert(title="Voxzilla Models", message=msg)

            def _check_health(self, sender: rumps.MenuItem) -> None:
                """Check and display system health."""
                import asyncio
                import platform

                lines = [
                    f"Platform: {platform.system()} {platform.machine()}",
                ]

                # Check ASR
                try:
                    import mlx_whisper
                    lines.append("mlx-whisper: ✓")
                except ImportError:
                    lines.append("mlx-whisper: ✗")

                # Check LM Studio
                try:
                    import httpx

                    config = self._daemon.config
                    url = f"{config.correction.base_url}/models"
                    r = httpx.get(url, timeout=3)
                    if r.status_code == 200:
                        lines.append("LM Studio: ✓ reachable")
                    else:
                        lines.append(f"LM Studio: HTTP {r.status_code}")
                except Exception:
                    lines.append("LM Studio: ✗ not reachable")

                rumps.alert(
                    title="Voxzilla Health Check",
                    message="\n".join(lines),
                )

        self._app = _VoxzillaRumpsApp(self._daemon)
        self._app.run()


def run_tray(daemon: Any) -> None:
    """Convenience function to start the tray app.

    Args:
        daemon: VoxzillaDaemon instance.
    """
    tray = VoxzillaTrayApp(daemon)
    tray.run()
