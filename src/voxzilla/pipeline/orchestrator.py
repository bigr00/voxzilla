"""Pipeline orchestrator — wires together the full dictation flow.

Audio → VAD → ASR → Correction → Injection

The orchestrator is the central coordinator that manages the entire
dictation pipeline. It listens for hotkey events, captures audio,
runs ASR, corrects the text via LLM, and injects the result.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

import numpy as np

from voxzilla.audio.capture import AudioCapture
from voxzilla.audio.vad import VADSegment, VoiceActivityDetector
from voxzilla.asr.base import ASREngine, ASRResult
from voxzilla.config import VoxzillaConfig
from voxzilla.correction.base import CorrectionEngine, CorrectionResult
from voxzilla.injection.base import InjectionResult, TextInjector

logger = logging.getLogger(__name__)


class PipelineState(Enum):
    """Current state of the dictation pipeline."""

    IDLE = auto()  # Waiting for hotkey press
    RECORDING = auto()  # Capturing audio
    TRANSCRIBING = auto()  # Running ASR
    CORRECTING = auto()  # Running LLM correction
    INJECTING = auto()  # Pasting text
    CANCELLED = auto()  # Dictation was cancelled


@dataclass
class PipelineResult:
    """Result from a full pipeline run."""

    success: bool
    """Whether the pipeline completed successfully."""

    raw_transcript: str
    """The raw ASR transcript before correction."""

    final_text: str
    """The final text after correction (or raw if correction is disabled)."""

    state: PipelineState
    """The final state of the pipeline."""

    asr_result: ASRResult | None = None
    """The full ASR result, if available."""

    correction_result: CorrectionResult | None = None
    """The full correction result, if available."""

    injection_result: InjectionResult | None = None
    """The injection result, if text was pasted."""

    total_latency_ms: float = 0.0
    """Total end-to-end latency in milliseconds."""

    error: str | None = None
    """Error message if the pipeline failed."""


class PipelineOrchestrator:
    """Orchestrates the full dictation pipeline.

    Coordinates audio capture, VAD, ASR, text correction, and injection
    in response to hotkey events. Manages state transitions and error handling.

    Typical usage:
        orchestrator = PipelineOrchestrator(config, asr, correction, injector)
        orchestrator.start()
        # ... system runs, user presses hotkey ...
        result = await orchestrator.run_dictation()
        orchestrator.stop()
    """

    def __init__(
        self,
        config: VoxzillaConfig,
        asr_engine: ASREngine,
        correction_engine: CorrectionEngine | None,
        injector: TextInjector,
    ) -> None:
        """Initialize the pipeline orchestrator.

        Args:
            config: Full Voxzilla configuration.
            asr_engine: The ASR engine for speech-to-text.
            correction_engine: The correction engine, or None to skip correction.
            injector: The text injector for pasting result.
        """
        self.config = config
        self.asr = asr_engine
        self.correction = correction_engine
        self.injector = injector

        # Subsystems (created on start)
        self._audio: AudioCapture | None = None
        self._vad: VoiceActivityDetector | None = None

        # State
        self._state = PipelineState.IDLE
        self._recording_buffer: list[np.ndarray] = []

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def state(self) -> PipelineState:
        """Current pipeline state."""
        return self._state

    @property
    def is_recording(self) -> bool:
        """Whether the pipeline is currently recording audio."""
        return self._state == PipelineState.RECORDING

    @property
    def is_busy(self) -> bool:
        """Whether the pipeline is actively processing (not idle)."""
        return self._state not in (PipelineState.IDLE, PipelineState.CANCELLED)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Initialize and start all subsystems.

        - Opens the audio stream
        - Loads the VAD model
        - Ensures ASR model is loaded
        """
        logger.info("Starting Voxzilla pipeline orchestrator...")

        # Audio capture
        self._audio = AudioCapture(
            sample_rate=self.config.audio.sample_rate,
            channels=self.config.audio.channels,
            block_size=self.config.audio.block_size,
            device=self.config.audio.device,
        )
        self._audio.start()

        # Voice Activity Detection
        self._vad = VoiceActivityDetector(
            sample_rate=self.config.audio.sample_rate,
            threshold=self.config.vad.threshold,
            min_speech_duration_ms=self.config.vad.min_speech_duration_ms,
            min_silence_duration_ms=self.config.vad.min_silence_duration_ms,
            speech_pad_ms=self.config.vad.speech_pad_ms,
        )

        # Ensure ASR model is loaded
        if not self.asr.is_loaded:
            logger.info(f"Loading ASR model: {self.asr.model_name}")
            self.asr.load()

        self._state = PipelineState.IDLE
        logger.info("Voxzilla pipeline ready.")

    def stop(self) -> None:
        """Stop all subsystems and release resources."""
        logger.info("Stopping Voxzilla pipeline...")
        if self._audio:
            self._audio.stop()
            self._audio = None
        self._vad = None
        self._state = PipelineState.IDLE
        logger.info("Voxzilla pipeline stopped.")

    # ------------------------------------------------------------------
    # Dictation flow
    # ------------------------------------------------------------------

    def start_recording(self) -> None:
        """Begin capturing audio for dictation.

        Called when the user presses the hotkey (push-to-talk mode)
        or toggles recording on.
        """
        if self._state != PipelineState.IDLE:
            logger.warning(f"Cannot start recording in state: {self._state}")
            return

        self._state = PipelineState.RECORDING
        self._recording_buffer = []
        logger.debug("Recording started.")

    def stop_recording(self) -> np.ndarray | None:
        """Stop capturing audio and return the recorded buffer.

        Returns:
            Concatenated audio as float32 numpy array, or None if no audio.
        """
        if self._state != PipelineState.RECORDING:
            logger.warning(f"Cannot stop recording in state: {self._state}")
            return None

        self._state = PipelineState.IDLE

        if not self._recording_buffer:
            logger.debug("No audio recorded.")
            return None

        audio = np.concatenate(self._recording_buffer)
        logger.debug(
            "Recording stopped. Duration: %.1fs, samples: %d",
            len(audio) / self.config.audio.sample_rate,
            len(audio),
        )
        return audio

    def feed_audio(self, chunk: np.ndarray) -> None:
        """Feed an audio chunk to the recording buffer.

        Args:
            chunk: Audio samples as float32 numpy array.
        """
        if self._state == PipelineState.RECORDING:
            self._recording_buffer.append(chunk.copy())

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    async def run_dictation(
        self,
        audio: np.ndarray,
        context: str | None = None,
    ) -> PipelineResult:
        """Run the full dictation pipeline on recorded audio.

        Audio → ASR → Correction → Injection

        Args:
            audio: Recorded audio as float32 numpy array.
            context: Optional context (e.g., active app name) for correction.

        Returns:
            PipelineResult with the final text and metadata.
        """
        t_start = time.perf_counter()

        # --- Stage 1: ASR ---
        self._state = PipelineState.TRANSCRIBING
        logger.info("Transcribing %.1fs of audio...", len(audio) / self.config.audio.sample_rate)

        try:
            asr_result = self.asr.transcribe(audio, self.config.audio.sample_rate)
        except Exception as exc:
            logger.exception("ASR failed")
            return PipelineResult(
                success=False,
                raw_transcript="",
                final_text="",
                state=PipelineState.CANCELLED,
                error=f"ASR failed: {exc}",
                total_latency_ms=(time.perf_counter() - t_start) * 1000,
            )

        raw_text = asr_result.text.strip()
        logger.info("ASR result (%s): %s", asr_result.language, raw_text[:100])

        if not raw_text:
            logger.debug("Empty transcription — nothing to inject.")
            return PipelineResult(
                success=True,
                raw_transcript="",
                final_text="",
                state=PipelineState.IDLE,
                asr_result=asr_result,
                total_latency_ms=(time.perf_counter() - t_start) * 1000,
            )

        # Strip known Whisper hallucinations before correction
        raw_text = self._strip_hallucinations(raw_text)

        # --- Stage 2: Correction ---
        final_text = raw_text
        correction_result: CorrectionResult | None = None

        if self.correction is not None:
            self._state = PipelineState.CORRECTING
            logger.info("Correcting transcript (%d chars)...", len(raw_text))

            try:
                correction_result = await self.correction.correct(raw_text, context=context)
                final_text = correction_result.corrected_text.strip()
                logger.info(
                    "Correction complete (%d chars, %.0fms)",
                    len(final_text),
                    correction_result.latency_ms,
                )
            except Exception as exc:
                logger.warning("Correction failed, using raw transcript: %s", exc)
                # Don't fail — fall back to raw text
                final_text = raw_text

        if not final_text:
            logger.warning(
                "Correction returned empty text — falling back to raw transcript."
            )
            final_text = raw_text

        # --- Stage 3: Injection ---
        self._state = PipelineState.INJECTING
        logger.info("Injecting text (%d chars)...", len(final_text))

        try:
            injection_result = self.injector.inject(final_text)
        except Exception as exc:
            logger.exception("Injection failed")
            return PipelineResult(
                success=False,
                raw_transcript=raw_text,
                final_text=final_text,
                state=PipelineState.CANCELLED,
                asr_result=asr_result,
                correction_result=correction_result,
                error=f"Injection failed: {exc}",
                total_latency_ms=(time.perf_counter() - t_start) * 1000,
            )

        # --- Done ---
        total_ms = (time.perf_counter() - t_start) * 1000
        self._state = PipelineState.IDLE

        logger.info(
            "Pipeline complete in %.0fms: ASR→'%s...' → Correction→'%s...' → %s",
            total_ms,
            raw_text[:50],
            final_text[:50],
            "injected" if injection_result.success else "failed",
        )

        return PipelineResult(
            success=injection_result.success,
            raw_transcript=raw_text,
            final_text=final_text,
            state=PipelineState.IDLE,
            asr_result=asr_result,
            correction_result=correction_result,
            injection_result=injection_result,
            total_latency_ms=total_ms,
        )

    # ------------------------------------------------------------------
    # Pre-assembled text pipeline (streaming path)
    # ------------------------------------------------------------------

    # Common Whisper hallucination phrases to strip before correction
    WHISPER_HALLUCINATIONS: list[str] = [
        "Thank you for watching.",
        "Thanks for watching.",
        "Thank you for watching!",
        "Thanks for watching!",
        "Thank you for listening.",
        "Thanks for listening.",
        "Please subscribe.",
        "Subscribe to my channel.",
        "Like and subscribe.",
        "Don't forget to subscribe.",
        "Thanks for coming.",
        "Thank you for having me.",
        "Thank you very much for watching.",
        "Thanks very much for watching.",
        "Thank you so much for watching.",
        "I hope you enjoyed this video.",
        "See you next time.",
        "See you in the next video.",
    ]

    @staticmethod
    def _strip_hallucinations(text: str) -> str:
        """Remove known Whisper hallucination phrases from transcript text.

        Whisper sometimes fabricates YouTube-style sign-off phrases,
        especially on trailing silence or short audio segments.
        These are not real speech and should be removed.
        """
        result = text
        for phrase in PipelineOrchestrator.WHISPER_HALLUCINATIONS:
            # Case-insensitive removal at end of text (where they typically appear)
            if result.lower().endswith(phrase.lower()):
                result = result[: -len(phrase)].strip()
            # Also check beginning (less common but possible on very short audio)
            if result.lower().startswith(phrase.lower()):
                result = result[len(phrase):].strip()
        return result

    async def run_dictation_from_text(
        self,
        raw_text: str,
        context: str | None = None,
    ) -> PipelineResult:
        """Run correction + injection on pre-transcribed text.

        Used by the streaming daemon path where ASR has already been
        performed per-segment during recording. Skips re-transcription.

        Args:
            raw_text: Assembled raw transcript from streaming segments.
            context: Optional context for correction.

        Returns:
            PipelineResult with final text and metadata.
        """
        t_start = time.perf_counter()

        if not raw_text.strip():
            return PipelineResult(
                success=True,
                raw_transcript="",
                final_text="",
                state=PipelineState.IDLE,
                total_latency_ms=(time.perf_counter() - t_start) * 1000,
            )

        # Strip known Whisper hallucinations before correction
        raw_text = self._strip_hallucinations(raw_text)

        # --- Correction ---
        final_text = raw_text
        correction_result: CorrectionResult | None = None

        if self.correction is not None:
            self._state = PipelineState.CORRECTING
            logger.info("Correcting transcript (%d chars)...", len(raw_text))

            try:
                correction_result = await self.correction.correct(raw_text, context=context)
                final_text = correction_result.corrected_text.strip()
                logger.info(
                    "Correction complete (%d chars, %.0fms)",
                    len(final_text),
                    correction_result.latency_ms,
                )
            except Exception as exc:
                logger.warning("Correction failed, using raw transcript: %s", exc)
                final_text = raw_text

        if not final_text:
            logger.warning(
                "Correction returned empty text — falling back to raw transcript."
            )
            final_text = raw_text

        # --- Injection ---
        self._state = PipelineState.INJECTING
        logger.info("Injecting text (%d chars)...", len(final_text))

        try:
            injection_result = self.injector.inject(final_text)
        except Exception as exc:
            logger.exception("Injection failed")
            return PipelineResult(
                success=False,
                raw_transcript=raw_text,
                final_text=final_text,
                state=PipelineState.CANCELLED,
                correction_result=correction_result,
                error=f"Injection failed: {exc}",
                total_latency_ms=(time.perf_counter() - t_start) * 1000,
            )

        total_ms = (time.perf_counter() - t_start) * 1000
        self._state = PipelineState.IDLE

        logger.info(
            "Pipeline complete in %.0fms: '%s...' → '%s...' → %s",
            total_ms,
            raw_text[:50],
            final_text[:50],
            "injected" if injection_result.success else "failed",
        )

        return PipelineResult(
            success=injection_result.success,
            raw_transcript=raw_text,
            final_text=final_text,
            state=PipelineState.IDLE,
            correction_result=correction_result,
            injection_result=injection_result,
            total_latency_ms=total_ms,
        )

    # ------------------------------------------------------------------
    # Convenience: VAD-based recording
    # ------------------------------------------------------------------

    def record_with_vad(
        self,
        timeout_s: float = 30.0,
    ) -> np.ndarray | None:
        """Record audio with voice activity detection.

        Continuously captures audio until silence is detected or timeout.
        This is used for toggle mode rather than push-to-talk.

        Args:
            timeout_s: Maximum recording duration in seconds.

        Returns:
            Recorded speech audio, or None if no speech detected.
        """
        if not self._audio:
            raise RuntimeError("Pipeline not started. Call start() first.")

        self._state = PipelineState.RECORDING
        self._vad = VoiceActivityDetector(
            sample_rate=self.config.audio.sample_rate,
            threshold=self.config.vad.threshold,
            min_speech_duration_ms=self.config.vad.min_speech_duration_ms,
            min_silence_duration_ms=self.config.vad.min_silence_duration_ms,
            speech_pad_ms=self.config.vad.speech_pad_ms,
        )

        buffer: list[np.ndarray] = []
        t_start = time.perf_counter()

        logger.debug("VAD recording started (timeout: %.0fs)...", timeout_s)

        try:
            for chunk in self._audio.stream():
                self._vad.process(chunk)

                if self._vad.is_speech_active or not self._vad.is_speech_complete:
                    buffer.append(chunk)

                if self._vad.is_speech_complete and self._vad.current_segment:
                    logger.debug(
                        "VAD detected end of speech (%.1fs–%.1fs)",
                        self._vad.current_segment.start_ms / 1000,
                        self._vad.current_segment.end_ms / 1000,
                    )
                    break

                if time.perf_counter() - t_start > timeout_s:
                    logger.debug("VAD recording timed out.")
                    break
        finally:
            self._state = PipelineState.IDLE

        if not buffer:
            return None

        return np.concatenate(buffer)
