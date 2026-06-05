"""Configuration system using pydantic-settings with YAML file support.

Configuration is loaded from (in priority order, last wins):
1. Bundled default config (config/default.yaml)
2. User config file (~/.config/voxzilla/config.yaml)
3. Environment variables (VOXZILLA_* prefix)
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# =============================================================================
# Enums
# =============================================================================


class ASREngine(str, Enum):
    """Supported ASR backends."""

    MLX_WHISPER = "mlx_whisper"
    FASTER_WHISPER = "faster_whisper"
    WHISPER_CPP = "whisper_cpp"


class CorrectionEngine(str, Enum):
    """Supported text correction backends."""

    LM_STUDIO = "lm_studio"
    OLLAMA = "ollama"
    NONE = "none"


class CorrectionStyle(str, Enum):
    """Correction output style."""

    AUTO = "auto"
    PROFESSIONAL = "professional"
    CASUAL = "casual"
    VERBATIM = "verbatim"


class HotkeyMode(str, Enum):
    """Hotkey trigger mode."""

    PUSH_TO_TALK = "push_to_talk"
    TOGGLE = "toggle"


class LogLevel(str, Enum):
    """Log levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


# =============================================================================
# Sub-models
# =============================================================================


class ASRConfig(BaseModel):
    """ASR engine configuration."""

    engine: ASREngine = ASREngine.FASTER_WHISPER
    model: str = "medium"
    language: str = "auto"
    beam_size: int = Field(default=5, ge=1, le=10)

    # mlx-whisper options
    fp16: bool = True

    # faster-whisper options
    compute_type: str = "int8"
    cpu_threads: int = 0


class CorrectionConfig(BaseModel):
    """Text correction engine configuration."""

    engine: CorrectionEngine = CorrectionEngine.LM_STUDIO
    base_url: str = "http://localhost:1234/v1"
    model: str = "flowscribe-0.5b"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1, le=8192)
    style: CorrectionStyle = CorrectionStyle.AUTO
    timeout: int = Field(default=120, ge=1, le=600)


class HotkeyConfig(BaseModel):
    """Hotkey configuration."""

    key: str = "ctrl"
    mode: HotkeyMode = HotkeyMode.PUSH_TO_TALK


class AudioConfig(BaseModel):
    """Audio capture configuration."""

    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    channels: int = Field(default=1, ge=1, le=2)
    block_size: int = Field(default=1024, ge=256, le=8192)
    device: int | None = None


class VADConfig(BaseModel):
    """Voice activity detection configuration."""

    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    min_speech_duration_ms: int = Field(default=250, ge=100, le=5000)
    min_silence_duration_ms: int = Field(default=500, ge=100, le=5000)
    speech_pad_ms: int = Field(default=100, ge=0, le=1000)


class InjectionConfig(BaseModel):
    """Text injection configuration."""

    restore_clipboard: bool = True
    paste_delay_ms: int = Field(default=50, ge=0, le=500)


class LoggingConfig(BaseModel):
    """Logging configuration."""

    level: LogLevel = LogLevel.INFO
    file: str | None = None
    format: str = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


# =============================================================================
# Main settings class
# =============================================================================


class VoxzillaConfig(BaseSettings):
    """Root configuration for Voxzilla.

    Loaded from YAML files and overridden by environment variables.
    Environment variables use the VOXZILLA_ prefix, e.g.:
        VOXZILLA_ASR__ENGINE=faster_whisper
        VOXZILLA_CORRECTION__MODEL=qwen2.5-7b
    """

    model_config = SettingsConfigDict(
        env_prefix="VOXZILLA_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
    )

    asr: ASRConfig = Field(default_factory=ASRConfig)
    correction: CorrectionConfig = Field(default_factory=CorrectionConfig)
    hotkey: HotkeyConfig = Field(default_factory=HotkeyConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    injection: InjectionConfig = Field(default_factory=InjectionConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    # --- Class methods for loading ---

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> VoxzillaConfig:
        """Load configuration from a YAML file."""
        with open(yaml_path) as f:
            data = yaml.safe_load(f)
        if data is None:
            data = {}
        return cls.model_validate(data)

    @classmethod
    def load(cls, config_path: str | Path | None = None) -> VoxzillaConfig:
        """Load configuration with the standard priority chain.

        1. Bundled default (config/default.yaml)
        2. User config (~/.config/voxzilla/config.yaml) — if exists
        3. Environment variables (VOXZILLA_*)
        """
        # 1. Start with bundled defaults
        bundled = Path(__file__).parent.parent.parent / "config" / "default.yaml"
        if bundled.exists():
            config = cls.from_yaml(bundled)
        else:
            config = cls()

        # 2. Override with user config
        user_path = Path(config_path) if config_path else cls._default_user_path()
        if user_path.exists():
            user_config = cls.from_yaml(user_path)
            config = cls._merge_configs(config, user_config)

        # 3. Environment variables are handled automatically by pydantic-settings
        #    at instantiation time via model_config — we re-validate with env vars
        config = cls.model_validate(config.model_dump())

        return config

    @staticmethod
    def _default_user_path() -> Path:
        """Return the default user config file path."""
        xdg_config = os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))
        return Path(xdg_config) / "voxzilla" / "config.yaml"

    @classmethod
    def _merge_configs(cls, base: VoxzillaConfig, override: VoxzillaConfig) -> VoxzillaConfig:
        """Deep-merge two configs, with override taking precedence."""
        merged = base.model_dump()
        overrides = override.model_dump(exclude_unset=True)

        def _deep_merge(base_dict: dict, override_dict: dict) -> dict:
            for key, value in override_dict.items():
                if isinstance(value, dict) and key in base_dict and isinstance(base_dict[key], dict):
                    base_dict[key] = _deep_merge(base_dict[key], value)
                else:
                    base_dict[key] = value
            return base_dict

        merged = _deep_merge(merged, overrides)
        return cls.model_validate(merged)

    def save_user_config(self) -> Path:
        """Save current config to the user config file, creating dirs if needed."""
        user_path = self._default_user_path()
        user_path.parent.mkdir(parents=True, exist_ok=True)
        yaml_str = yaml.dump(
            self.model_dump(mode="json"),
            default_flow_style=False,
            sort_keys=False,
            indent=2,
        )
        user_path.write_text(yaml_str)
        return user_path
