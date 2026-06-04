"""Voxzilla Daemon — the main application runtime.

The daemon wires together all components:
- Hotkey listener (detects push-to-talk)
- Audio capture (microphone input)
- Pipeline orchestrator (ASR → Correction → Injection)

It manages the lifecycle of all subsystems and handles the
push-to-talk flow: key press starts recording, key release
triggers the full pipeline.
"""

from __future__ import annotations

import asyncio
import logging
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from voxzilla.asr.base import ASREngine
from voxzilla.asr.factory import create_asr_engine
from voxzilla.config import VoxzillaConfig
from voxzilla.correction.base import CorrectionEngine
from voxzilla.correction.factory import create_correction_engine
from voxzilla.hotkey.base import HotkeyEvent, HotkeyListener
from voxzilla.hotkey.factory import create_hotkey_listener
from voxzilla.injection.base import TextInjector
from voxzilla.injection.factory import create_injector
from voxzilla.pipeline.orchestrator import PipelineOrchestrator, PipelineResult, PipelineState

logger = logging.getLogger(__name__)


class VoxzillaDaemon:
    """Main Voxzilla application daemon.

    Coordinates all subsystems and implements the dictation flow:
    1. User presses hotkey → start recording
    2. User releases hotkey → run pipeline (ASR → Correction → Injection)
    3. Result appears in active text field

    Runs its own event loop in a background thread for async operations
    (like the correction LLM call).

    Typical usage:
        daemon = VoxzillaDaemon(config)
        daemon.start()
        daemon.join()  # Blocks until stopped
        # ... or ...
        daemon.stop()
    """

    def __init__(
        self,
        config: VoxzillaConfig | None = None,
        no_correction: bool = False,
    ) -> None:
        """Initialize the Voxzilla daemon.

        Args:
            config: Voxzilla configuration. Loads from defaults if None.
            no_correction: Disable text correction (raw transcription only).
        """
        self.config = config or VoxzillaConfig.load()
        self._no_correction = no_correction

        # Subsystems (created in start())
        self._asr: ASREngine | None = None
        self._correction: CorrectionEngine | None = None
        self._injector: TextInjector | None = None
        self._hotkey: HotkeyListener | None = None
        self._pipeline: PipelineOrchestrator | None = None

        # Audio recording state
        self._recording = False
        self._audio_buffer: list[np.ndarray] = []
        self._audio_thread: threading.Thread | None = None
        self._audio_stop_event: threading.Event | None = None

        # Async event loop for correction (runs in background thread)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None

        # State
        self._running = False
        self._processing = False  # True while pipeline is running

        # Callbacks (for UI integration)
        self._status_callbacks: list[Any] = []

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """Whether the daemon is running."""
        return self._running

    @property
    def is_processing(self) -> bool:
        """Whether a dictation is currently being processed."""
        return self._processing

    @property
    def pipeline_state(self) -> str:
        """Current pipeline state as a string."""
        if self._pipeline:
            return self._pipeline.state.name.lower()
        return "idle"

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the Voxzilla daemon.

        Initializes and starts all subsystems:
        - ASR engine (loads model)
        - Correction engine (connects to LM Studio)
        - Text injector
        - Hotkey listener
        - Audio capture
        - Pipeline orchestrator
        - Async event loop
        """
        if self._running:
            logger.warning("Daemon already running.")
            return

        logger.info("=" * 60)
        logger.info("Voxzilla Daemon starting...")
        logger.info("=" * 60)

        # --- ASR Engine ---
        logger.info("Initializing ASR engine: %s", self.config.asr.engine.value)
        self._asr = create_asr_engine(self.config.asr)
        self._asr.load()
        logger.info("ASR engine ready: %s (model=%s)", self._asr.name, self._asr.model_name)

        # --- Correction Engine ---
        if self._no_correction:
            self._correction = None
            logger.info("Text correction disabled (--no-correction).")
        else:
            self._correction = create_correction_engine(self.config.correction)
            if self._correction:
                logger.info(
                    "Correction engine ready: %s (model=%s)",
                    self._correction.name,
                    self._correction.model,
                )
            else:
                logger.info("Correction engine: none (raw transcription mode).")

        # --- Text Injector ---
        self._injector = create_injector(self.config.injection)
        logger.info("Text injector ready: %s", self._injector.name)

        # --- Pipeline Orchestrator ---
        self._pipeline = PipelineOrchestrator(
            config=self.config,
            asr_engine=self._asr,
            correction_engine=self._correction,
            injector=self._injector,
        )
        logger.info("Pipeline orchestrator initialized.")

        # --- Async Event Loop ---
        self._start_event_loop()

        # --- Hotkey Listener ---
        self._hotkey = create_hotkey_listener(self.config.hotkey)
        self._hotkey.add_callback(self._on_hotkey_event)
        self._hotkey.start()

        self._running = True
        logger.info("✅ Voxzilla Daemon started. Ready to dictate.")

    def stop(self) -> None:
        """Stop the Voxzilla daemon and release all resources."""
        if not self._running:
            return

        logger.info("Shutting down Voxzilla Daemon...")
        self._running = False

        # Stop hotkey listener
        if self._hotkey:
            self._hotkey.stop()
            self._hotkey = None

        # Stop pipeline
        if self._pipeline:
            self._pipeline.stop()
            self._pipeline = None

        # Unload ASR model
        if self._asr:
            self._asr.unload()
            self._asr = None

        # Stop event loop
        self._stop_event_loop()

        logger.info("Voxzilla Daemon stopped.")

    def join(self) -> None:
        """Block until the daemon is stopped.

        Useful for keeping the main thread alive in CLI mode.
        """
        if self._hotkey:
            # Just keep the main thread alive
            while self._running:
                time.sleep(0.1)

    # ------------------------------------------------------------------
    # Event loop (async)
    # ------------------------------------------------------------------

    def _start_event_loop(self) -> None:
        """Start a background event loop for async operations."""
        self._loop = asyncio.new_event_loop()

        def _run_loop() -> None:
            asyncio.set_event_loop(self._loop)
            self._loop.run_forever()  # type: ignore[union-attr]

        self._loop_thread = threading.Thread(target=_run_loop, daemon=True, name="voxzilla-async")
        self._loop_thread.start()
        logger.debug("Async event loop started.")

    def _stop_event_loop(self) -> None:
        """Stop the background event loop."""
        if self._loop and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
            if self._loop_thread:
                self._loop_thread.join(timeout=5)
            self._loop.close()
            self._loop = None
        logger.debug("Async event loop stopped.")

    def _run_async(self, coro: Any) -> None:
        """Schedule an async coroutine on the background event loop.

        Args:
            coro: An awaitable coroutine to run.
        """
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(coro, self._loop)

    # ------------------------------------------------------------------
    # Hotkey handling
    # ------------------------------------------------------------------

    def _on_hotkey_event(self, event: HotkeyEvent) -> None:
        """Handle a hotkey press/release event.

        - Press (push_to_talk): Start recording
        - Release (push_to_talk): Stop recording and run pipeline
        - Press (toggle): Toggle recording on/off

        Args:
            event: The hotkey event.
        """
        if self.config.hotkey.mode.value == "push_to_talk":
            if event.pressed and not self._recording:
                self._start_recording()
            elif not event.pressed and self._recording:
                self._stop_recording_and_process()
        else:
            # Toggle mode
            if event.pressed:
                if self._recording:
                    self._stop_recording_and_process()
                else:
                    self._start_recording()

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def _start_recording(self) -> None:
        """Begin capturing audio from the microphone."""
        if self._recording:
            return

        self._recording = True
        self._audio_buffer = []
        self._audio_stop_event = threading.Event()

        logger.info("🎤 Recording started...")

        # Start audio capture in a thread
        self._audio_thread = threading.Thread(
            target=self._capture_audio,
            daemon=True,
            name="voxzilla-audio",
        )
        self._audio_thread.start()

        self._notify_status("recording")

    def _stop_recording_and_process(self) -> None:
        """Stop recording and trigger the processing pipeline."""
        if not self._recording:
            return

        logger.info("🎤 Recording stopped. Processing...")
        self._recording = False

        # Signal audio thread to stop
        if self._audio_stop_event:
            self._audio_stop_event.set()

        # Wait for audio thread to finish
        if self._audio_thread:
            self._audio_thread.join(timeout=3)
            self._audio_thread = None

        # Run pipeline
        if self._audio_buffer:
            audio = np.concatenate(self._audio_buffer)
            # sounddevice returns (samples, channels) — squeeze to 1D
            if audio.ndim > 1:
                audio = audio.squeeze()
            self._run_async(self._process_recording(audio))
        else:
            logger.debug("No audio recorded — skipping.")
            self._notify_status("idle")

    def _capture_audio(self) -> None:
        """Audio capture thread. Reads from microphone into buffer."""
        try:
            import sounddevice as sd

            stream = sd.InputStream(
                samplerate=self.config.audio.sample_rate,
                channels=self.config.audio.channels,
                dtype="float32",
                blocksize=self.config.audio.block_size,
                device=self.config.audio.device,
            )
            stream.start()

            while not (self._audio_stop_event and self._audio_stop_event.is_set()):
                data, _ = stream.read(self.config.audio.block_size)
                if self._recording:
                    self._audio_buffer.append(np.asarray(data, dtype=np.float32))

            stream.stop()
            stream.close()

        except Exception as exc:
            logger.error("Audio capture failed: %s", exc)

    # ------------------------------------------------------------------
    # Pipeline execution
    # ------------------------------------------------------------------

    def _ensure_transcripts_dir(self) -> Path:
        """Ensure the transcripts directory exists and return its path."""
        transcripts_dir = Path.home() / ".voxzilla" / "transcripts"
        transcripts_dir.mkdir(parents=True, exist_ok=True)
        return transcripts_dir

    def _save_transcript(self, text: str, raw_text: str, metadata: dict[str, Any] | None = None) -> Path:
        """Save a transcript to a timestamped file.

        Returns the path to the saved file.
        """
        transcripts_dir = self._ensure_transcripts_dir()
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filepath = transcripts_dir / f"dictation_{timestamp}.txt"

        lines = [
            f"Voxzilla Dictation",
            f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"{'=' * 50}",
            f"",
            f"{text}",
            f"",
            f"{'=' * 50}",
            f"Raw transcript:",
            f"{raw_text}",
        ]
        if metadata:
            lines.append(f"")
            for k, v in metadata.items():
                lines.append(f"{k}: {v}")

        filepath.write_text("\n".join(lines), encoding="utf-8")
        return filepath

    def _copy_to_clipboard(self, text: str) -> bool:
        """Copy text to the macOS clipboard via pbcopy.

        Returns True if successful.
        """
        try:
            proc = subprocess.run(
                ["pbcopy"],
                input=text,
                text=True,
                timeout=3,
            )
            return proc.returncode == 0
        except Exception:
            return False

    async def _process_recording(self, audio: np.ndarray) -> None:
        """Run the full pipeline on recorded audio.

        Args:
            audio: Recorded audio as float32 numpy array.
        """
        if self._processing:
            logger.warning("Already processing — skipping.")
            return

        self._processing = True
        duration_s = len(audio) / self.config.audio.sample_rate
        logger.info("Processing %.1fs of audio...", duration_s)

        try:
            # Get context from active app
            context = None
            if self._injector:
                try:
                    context = self._injector.get_active_app_name()
                except Exception:
                    pass

            # Run pipeline
            if self._pipeline is None:
                logger.error("Pipeline not initialized!")
                return

            result = await self._pipeline.run_dictation(audio, context=context)

            # Handle result
            if result.success and result.final_text:
                # Save to file
                transcript_path = self._save_transcript(
                    text=result.final_text,
                    raw_text=result.raw_transcript,
                    metadata={
                        "engine": result.asr_result.engine_name if result.asr_result else "unknown",
                        "language": result.asr_result.language if result.asr_result else "unknown",
                        "model": self.config.asr.model,
                        "latency_ms": f"{result.total_latency_ms:.0f}",
                    },
                )
                logger.info(
                    "✅ Dictation complete (%.0fms): '%s...'",
                    result.total_latency_ms,
                    result.final_text[:80],
                )

                # Copy to clipboard
                clipboard_ok = self._copy_to_clipboard(result.final_text)

                # Notify UI (pass transcript path and clipboard status)
                self._notify_status("complete", result=result, extra={
                    "transcript_path": str(transcript_path),
                    "clipboard": clipboard_ok,
                })
            elif result.error:
                logger.error("❌ Dictation failed: %s", result.error)
                self._notify_status("error", error=result.error)
            else:
                logger.debug("Dictation produced no text.")
                self._notify_status("idle")

        except Exception as exc:
            logger.exception("Pipeline failed unexpectedly")
            self._notify_status("error", error=str(exc))
        finally:
            self._processing = False

    # ------------------------------------------------------------------
    # Status callbacks (for UI integration)
    # ------------------------------------------------------------------

    def add_status_callback(self, callback: Any) -> None:
        """Register a callback for status changes.

        The callback receives a dict with keys: state, result (optional), error (optional).
        """
        self._status_callbacks.append(callback)

    def _notify_status(
        self,
        state: str,
        result: PipelineResult | None = None,
        error: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Notify all status callbacks of a state change."""
        data: dict[str, Any] = {"state": state}
        if result:
            data["result"] = result
        if error:
            data["error"] = error
        if extra:
            data.update(extra)

        for callback in self._status_callbacks:
            try:
                callback(data)
            except Exception as exc:
                logger.debug("Status callback failed: %s", exc)
