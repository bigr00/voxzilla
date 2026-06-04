"""Abstract base class for text injectors.

Text injectors take cleaned text and paste it into the currently focused
application using platform-specific mechanisms.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class InjectionResult:
    """Result from a text injection operation."""

    success: bool
    """Whether the injection succeeded."""

    text_length: int
    """Length of the text that was injected."""

    method: str
    """The injection method that was used (e.g., 'cgevent', 'applescript')."""

    error: str | None = None
    """Error message if the injection failed."""

    metadata: dict[str, Any] | None = None
    """Additional method-specific metadata."""


class TextInjector(ABC):
    """Abstract base class for text injection engines.

    Implementations handle pasting text into the active application
    using the best available platform mechanism, with fallbacks.
    """

    def __init__(self, restore_clipboard: bool = True, **kwargs: Any) -> None:
        """Initialize the text injector.

        Args:
            restore_clipboard: Whether to save and restore clipboard contents.
            **kwargs: Engine-specific options.
        """
        self.restore_clipboard = restore_clipboard
        self.options = kwargs

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable injector name (e.g., 'macos-cgevent')."""
        ...

    @abstractmethod
    def inject(self, text: str) -> InjectionResult:
        """Inject text into the currently focused application.

        Args:
            text: The cleaned text to inject.

        Returns:
            InjectionResult indicating success/failure and the method used.
        """
        ...

    @abstractmethod
    def get_active_app_name(self) -> str:
        """Get the name of the currently focused application.

        Returns:
            Application name (e.g., 'Safari', 'Visual Studio Code').
        """
        ...
