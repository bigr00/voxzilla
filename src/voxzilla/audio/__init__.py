"""Audio capture and voice activity detection."""

from voxzilla.audio.capture import AudioCapture
from voxzilla.audio.vad import VADSegment, VoiceActivityDetector

__all__ = ["AudioCapture", "VADSegment", "VoiceActivityDetector"]
