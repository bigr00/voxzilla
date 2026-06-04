"""Audio capture using sounddevice.

Provides low-latency audio input with configurable sample rate,
channels, and block size. Uses a ring buffer for continuous capture
with pre-speech buffering support.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Generator, Iterator

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)


class AudioCapture:
    """Low-latency audio capture with ring buffer.

    Opens an input audio stream and provides methods to read audio chunks
    for processing. Supports streaming iteration and pre-speech buffering.

    Typical usage:
        capture = AudioCapture(sample_rate=16000)
        capture.start()
        for chunk in capture.stream():
            process(chunk)
        capture.stop()
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        block_size: int = 1024,
        device: int | None = None,
        dtype: str = "float32",
        latency: str = "low",
    ) -> None:
        """Initialize the audio capture.

        Args:
            sample_rate: Sample rate in Hz. 16000 is standard for Whisper.
            channels: Number of audio channels. 1 = mono.
            block_size: Number of frames per callback/read.
            device: Input device index or None for system default.
            dtype: Sample format. 'float32' for ML, 'int16' for raw PCM.
            latency: PortAudio latency hint ('low', 'high', or seconds).
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.block_size = block_size
        self.device = device
        self.dtype = dtype
        self.latency = latency

        # Internal state
        self._stream: sd.InputStream | None = None
        self._running = False
        self._lock = threading.Lock()

        # Ring buffer for pre-speech audio (stores ~3 seconds)
        self._ring_buffer: deque[np.ndarray] = deque(maxlen=(3 * sample_rate) // block_size)
        self._ring_buffer_enabled = False

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """Whether the audio stream is active."""
        return self._running

    @property
    def devices(self) -> list[dict[str, object]]:
        """List available audio input devices."""
        devices = sd.query_devices()
        return [d for d in devices if d["max_input_channels"] > 0]  # type: ignore[no-any-return]

    @property
    def default_device(self) -> int | None:
        """Index of the default input device, or None if no devices."""
        try:
            return sd.default.device[0]  # type: ignore[no-any-return]
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Open and start the audio input stream."""
        if self._running:
            logger.warning("Audio capture already running.")
            return

        logger.info(
            "Starting audio capture: %dHz, %dch, blocksize=%d, device=%s",
            self.sample_rate,
            self.channels,
            self.block_size,
            self.device,
        )

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype=self.dtype,
            blocksize=self.block_size,
            device=self.device,
            latency=self.latency,
        )
        self._stream.start()
        self._running = True
        logger.info("Audio capture started.")

    def stop(self) -> None:
        """Stop and close the audio input stream."""
        if not self._running:
            return

        logger.info("Stopping audio capture...")
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        logger.info("Audio capture stopped.")

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def read(self, num_frames: int | None = None) -> np.ndarray:
        """Read a block of audio samples from the stream.

        Args:
            num_frames: Number of frames to read. Defaults to block_size.

        Returns:
            Float32 numpy array of audio samples. Shape: (num_frames, channels).

        Raises:
            RuntimeError: If the stream is not running.
        """
        if not self._running or self._stream is None:
            raise RuntimeError("Audio capture not started. Call start() first.")

        frames = num_frames or self.block_size

        # Read all available data if num_frames is None
        if num_frames is None:
            available = self._stream.read_available
            frames = max(available, self.block_size)

        data, _ = self._stream.read(frames)
        data = np.asarray(data, dtype=np.float32)

        # Store in ring buffer if enabled
        if self._ring_buffer_enabled:
            self._ring_buffer.append(data)

        return data

    def stream(self, num_frames: int | None = None) -> Generator[np.ndarray, None, None]:
        """Iterate over audio chunks from the stream.

        This is the primary interface for continuous audio processing.
        Yields audio chunks until stop() is called.

        Args:
            num_frames: Frames per chunk. Defaults to block_size.

        Yields:
            Float32 numpy arrays of audio samples.
        """
        if not self._running or self._stream is None:
            raise RuntimeError("Audio capture not started. Call start() first.")

        frames = num_frames or self.block_size

        while self._running:
            try:
                data, _ = self._stream.read(frames)
                data = np.asarray(data, dtype=np.float32)

                if self._ring_buffer_enabled:
                    self._ring_buffer.append(data)

                yield data
            except sd.CallbackStop:
                break
            except Exception as exc:
                logger.error("Error reading audio: %s", exc)
                break

    # ------------------------------------------------------------------
    # Ring buffer (pre-speech audio)
    # ------------------------------------------------------------------

    def enable_ring_buffer(self) -> None:
        """Enable the pre-speech ring buffer.

        When enabled, all audio chunks read via read() or stream()
        are stored in a rolling buffer (~3 seconds). Use get_ring_buffer()
        to retrieve pre-speech audio when speech is detected.
        """
        self._ring_buffer_enabled = True
        self._ring_buffer.clear()

    def disable_ring_buffer(self) -> None:
        """Disable the pre-speech ring buffer."""
        self._ring_buffer_enabled = False
        self._ring_buffer.clear()

    def get_ring_buffer(self) -> np.ndarray:
        """Get the contents of the ring buffer as a single array.

        Returns:
            Concatenated audio from the ring buffer. Empty array if empty.
        """
        if not self._ring_buffer:
            return np.array([], dtype=np.float32)
        return np.concatenate(list(self._ring_buffer))

    def clear_ring_buffer(self) -> None:
        """Clear the ring buffer contents."""
        self._ring_buffer.clear()

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def list_devices() -> list[dict[str, object]]:
        """List all available audio input devices.

        Returns:
            List of device info dicts with input channels > 0.
        """
        devices = sd.query_devices()
        return [d for d in devices if d["max_input_channels"] > 0]  # type: ignore[no-any-return]

    @staticmethod
    def print_devices() -> None:
        """Print available audio input devices to stdout."""
        devices = AudioCapture.list_devices()
        if not devices:
            print("No audio input devices found.")
            return

        print("Available audio input devices:")
        for i, d in enumerate(devices):
            print(
                f"  [{i}] {d['name']} — "
                f"{d['max_input_channels']}ch, "
                f"{d['default_samplerate']:.0f}Hz"
                f"{' (default)' if i == sd.default.device[0] else ''}"
            )

    @staticmethod
    def info() -> str:
        """Get a summary of the audio subsystem.

        Returns:
            Human-readable string with host API, device count, etc.
        """
        devices = sd.query_devices()
        host = sd.query_hostapis()
        default_in = sd.default.device[0]

        lines = [
            f"Host APIs: {len(host)}",
            f"Audio devices: {len(devices)}",
            f"Input devices: {len([d for d in devices if d['max_input_channels'] > 0])}",
            f"Default input: device {default_in}",
            f"Default sample rate: {sd.default.samplerate}Hz",
        ]
        return "\n".join(lines)
