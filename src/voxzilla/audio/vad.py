"""Voice Activity Detection using Silero VAD.

Detects speech segments in an audio stream using the Silero VAD model
via ONNX runtime. Provides frame-by-frame speech probability and
segment boundary detection with configurable sensitivity.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VADSegment:
    """A detected speech segment with timing information."""

    start_ms: float
    """Segment start time in milliseconds."""

    end_ms: float
    """Segment end time in milliseconds."""

    confidence: float = 1.0
    """Average speech probability over the segment."""

    audio: np.ndarray | None = None
    """Optional: the audio data for this segment."""

    @property
    def duration_ms(self) -> float:
        """Segment duration in milliseconds."""
        return self.end_ms - self.start_ms

    @property
    def duration_s(self) -> float:
        """Segment duration in seconds."""
        return self.duration_ms / 1000.0


class VoiceActivityDetector:
    """Voice Activity Detection using Silero VAD.

    Processes audio frame-by-frame and detects speech segments.
    Configurable threshold, minimum speech/silence durations, and
    pre-/post-speech padding.

    Typical usage:
        vad = VoiceActivityDetector(sample_rate=16000)
        for chunk in audio_capture.stream():
            vad.process(chunk)
            if vad.speech_just_ended:
                segment = vad.current_segment
                # ... process the segment ...
                vad.reset()
    """

    # Silero VAD model parameters
    FRAME_SIZE_MS = 32  # Silero uses 32ms frames (512 samples at 16kHz)
    MIN_SAMPLES = 512   # Minimum samples Silero requires per inference call

    def __init__(
        self,
        sample_rate: int = 16000,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 500,
        speech_pad_ms: int = 100,
    ) -> None:
        """Initialize the VAD detector.

        Args:
            sample_rate: Audio sample rate in Hz. Silero supports 8000 and 16000.
            threshold: Speech probability threshold (0.0–1.0). Higher = more
                       conservative (only clear speech triggers).
            min_speech_duration_ms: Minimum speech duration in ms. Shorter
                                    utterances are treated as noise.
            min_silence_duration_ms: Minimum silence duration in ms before
                                     considering speech ended.
            speech_pad_ms: Audio padding added before and after detected speech.
        """
        if sample_rate not in (8000, 16000):
            raise ValueError(f"Silero VAD supports 8000 or 16000 Hz, got {sample_rate}")

        self.sample_rate = sample_rate
        self.threshold = threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.speech_pad_ms = speech_pad_ms

        # Frame sizes
        self._frame_size_samples = int(self.FRAME_SIZE_MS * sample_rate / 1000)
        self._min_speech_frames = math.ceil(min_speech_duration_ms / self.FRAME_SIZE_MS)
        self._min_silence_frames = math.ceil(min_silence_duration_ms / self.FRAME_SIZE_MS)
        self._speech_pad_frames = math.ceil(speech_pad_ms / self.FRAME_SIZE_MS)

        # Internal state
        self._model: Any = None
        self._model_loaded = False

        # Audio buffer for partial frames
        self._audio_buffer: np.ndarray = np.array([], dtype=np.float32)
        self._all_audio: list[np.ndarray] = []

        # Speech state tracking
        self._speech_probs: list[float] = []
        self._current_speech: bool = False
        self._speech_active: bool = False
        self._speech_start_frame: int = -1
        self._silence_frame_count: int = 0
        self._total_frame_count: int = 0
        self._current_segment: VADSegment | None = None
        self._speech_just_ended: bool = False

        # Load model
        self._load_model()

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """Load the Silero VAD ONNX model."""
        try:
            from silero_vad import load_silero_vad

            self._model = load_silero_vad()
            self._model_loaded = True
            logger.info("Silero VAD model loaded.")
        except ImportError:
            logger.warning(
                "silero-vad package not found. Install with: pip install silero-vad"
            )
            self._model_loaded = False
        except Exception as exc:
            logger.error("Failed to load Silero VAD model: %s", exc)
            self._model_loaded = False

    @property
    def is_loaded(self) -> bool:
        """Whether the VAD model is loaded and ready."""
        return self._model_loaded

    # ------------------------------------------------------------------
    # State queries
    # ------------------------------------------------------------------

    @property
    def is_speech_active(self) -> bool:
        """Whether speech is currently being detected."""
        return self._speech_active

    @property
    def is_speech_complete(self) -> bool:
        """Whether a speech segment has just ended and is ready for processing."""
        return self._speech_just_ended

    @property
    def current_segment(self) -> VADSegment | None:
        """The most recently completed speech segment, if any."""
        return self._current_segment

    @property
    def speech_probability(self) -> float:
        """The most recent speech probability (0.0–1.0)."""
        if not self._speech_probs:
            return 0.0
        return self._speech_probs[-1]

    @property
    def total_speech_seconds(self) -> float:
        """Total detected speech duration in seconds."""
        speech_frames = sum(1 for p in self._speech_probs if p >= self.threshold)
        return speech_frames * self.FRAME_SIZE_MS / 1000.0

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    def process(self, audio_chunk: np.ndarray) -> list[float]:
        """Process an audio chunk and return speech probabilities.

        This is the main method — call it for each audio chunk from the
        capture stream. It handles partial frames internally.

        Args:
            audio_chunk: Float32 numpy array of audio samples.
                         Can be any length; partial frames are buffered.

        Returns:
            List of speech probabilities for each complete frame in this chunk.
        """
        if not self._model_loaded:
            # Fallback: simple energy-based VAD
            return self._energy_vad(audio_chunk)

        # Flatten to mono if needed
        if audio_chunk.ndim > 1:
            audio_chunk = audio_chunk.mean(axis=1)

        # Concatenate with any buffered partial frame
        if len(self._audio_buffer) > 0:
            audio_chunk = np.concatenate([self._audio_buffer, audio_chunk])
            self._audio_buffer = np.array([], dtype=np.float32)

        # Store all audio for segment extraction
        self._all_audio.append(audio_chunk.copy())

        # Process complete frames
        chunk_probs: list[float] = []
        offset = 0

        while offset + self._frame_size_samples <= len(audio_chunk):
            frame = audio_chunk[offset : offset + self._frame_size_samples]
            offset += self._frame_size_samples

            # Silero expects a torch Tensor of shape (1, samples)
            import torch
            tensor_frame = torch.from_numpy(frame).reshape(1, -1)
            prob = self._model(tensor_frame, self.sample_rate)
            prob = float(prob.item())

            chunk_probs.append(prob)
            self._speech_probs.append(prob)
            self._update_state(prob)

        # Buffer remaining samples for next call
        if offset < len(audio_chunk):
            self._audio_buffer = audio_chunk[offset:].copy()

        return chunk_probs

    def _update_state(self, prob: float) -> None:
        """Update speech state based on a new probability value.

        Implements hysteresis: requires min_speech_frames to trigger
        speech start and min_silence_frames to trigger speech end.
        """
        self._total_frame_count += 1
        is_speech_frame = prob >= self.threshold

        if is_speech_frame:
            self._silence_frame_count = 0
            if not self._current_speech:
                # Check if we've had enough consecutive speech frames
                speech_frames = sum(
                    1 for p in self._speech_probs[-self._min_speech_frames :]
                    if p >= self.threshold
                )
                if speech_frames >= self._min_speech_frames:
                    self._current_speech = True
                    self._speech_active = True
                    self._speech_start_frame = self._total_frame_count - speech_frames
                    self._speech_just_ended = False
                    logger.debug(
                        "Speech started at frame %d",
                        self._speech_start_frame,
                    )
        else:
            if self._current_speech:
                self._silence_frame_count += 1
                if self._silence_frame_count >= self._min_silence_frames:
                    # Speech segment ended
                    self._current_speech = False
                    self._speech_active = False
                    self._speech_just_ended = True
                    self._current_segment = self._build_segment()
                    logger.debug(
                        "Speech ended at frame %d (segment: %.1f–%.1fms)",
                        self._total_frame_count,
                        self._current_segment.start_ms,
                        self._current_segment.end_ms,
                    )

    def _build_segment(self) -> VADSegment:
        """Build a VADSegment from the current state."""
        end_frame = self._total_frame_count - self._silence_frame_count
        start_frame = max(0, self._speech_start_frame - self._speech_pad_frames)
        end_frame_padded = min(
            self._total_frame_count, end_frame + self._speech_pad_frames
        )

        # Calculate timing
        start_ms = start_frame * self.FRAME_SIZE_MS
        end_ms = end_frame_padded * self.FRAME_SIZE_MS

        # Calculate average confidence over the speech segment
        if end_frame > start_frame:
            segment_probs = self._speech_probs[start_frame:end_frame]
            confidence = np.mean(segment_probs) if segment_probs else 0.0
        else:
            confidence = 0.0

        return VADSegment(
            start_ms=float(start_ms),
            end_ms=float(end_ms),
            confidence=float(confidence),
        )

    # ------------------------------------------------------------------
    # Fallback: energy-based VAD (no ML model)
    # ------------------------------------------------------------------

    def _energy_vad(self, audio_chunk: np.ndarray) -> list[float]:
        """Simplistic energy-based VAD fallback when Silero is not available.

        Computes RMS energy per frame and thresholds it. Less accurate
        than Silero but works without any model dependencies.

        Args:
            audio_chunk: Audio samples.

        Returns:
            List of pseudo-probabilities (0.0 or 1.0) per frame.
        """
        if audio_chunk.ndim > 1:
            audio_chunk = audio_chunk.mean(axis=1)

        if len(self._audio_buffer) > 0:
            audio_chunk = np.concatenate([self._audio_buffer, audio_chunk])
            self._audio_buffer = np.array([], dtype=np.float32)

        self._all_audio.append(audio_chunk.copy())

        chunk_probs: list[float] = []
        offset = 0

        while offset + self._frame_size_samples <= len(audio_chunk):
            frame = audio_chunk[offset : offset + self._frame_size_samples]
            offset += self._frame_size_samples

            rms = np.sqrt(np.mean(frame**2))
            # Normalize RMS to ~0-1 range (empirical threshold)
            prob = 1.0 if rms > 0.01 else 0.0
            chunk_probs.append(prob)
            self._speech_probs.append(prob)
            self._update_state(prob)

        if offset < len(audio_chunk):
            self._audio_buffer = audio_chunk[offset:].copy()

        return chunk_probs

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset all VAD state for a new recording session."""
        self._audio_buffer = np.array([], dtype=np.float32)
        self._all_audio = []
        self._speech_probs = []
        self._current_speech = False
        self._speech_active = False
        self._speech_start_frame = -1
        self._silence_frame_count = 0
        self._total_frame_count = 0
        self._current_segment = None
        self._speech_just_ended = False

    def get_segment_audio(self) -> np.ndarray | None:
        """Extract the audio data for the current speech segment.

        Returns:
            Float32 numpy array of the speech segment audio,
            or None if no segment has been detected.
        """
        if self._current_segment is None:
            return None

        if not self._all_audio:
            return None

        full_audio = np.concatenate(self._all_audio)

        start_sample = int(self._current_segment.start_ms * self.sample_rate / 1000)
        end_sample = int(self._current_segment.end_ms * self.sample_rate / 1000)

        start_sample = max(0, start_sample)
        end_sample = min(len(full_audio), end_sample)

        if end_sample <= start_sample:
            return None

        return full_audio[start_sample:end_sample].copy()
