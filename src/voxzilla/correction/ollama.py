"""Ollama correction engine — fallback for users without LM Studio.

Connects to Ollama's OpenAI-compatible API for text correction.
Works on macOS, Linux, and Windows with Ollama installed.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from voxzilla.correction.base import (
    CorrectionEngine,
    CorrectionResult,
    CorrectionStyle,
)
from voxzilla.correction.prompts import (
    CORRECTION_SYSTEM_PROMPTS,
    build_correction_prompt,
)

logger = logging.getLogger(__name__)


class OllamaEngine(CorrectionEngine):
    """Text correction via Ollama's API.

    Connects to a local Ollama instance and uses the loaded model
    for transcript cleanup. The API is OpenAI-compatible so the
    client code is similar to LM Studio.
    """

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        base_url: str = "http://localhost:11434/v1",
        style: CorrectionStyle = CorrectionStyle.AUTO,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: int = 30,
        **kwargs: Any,
    ) -> None:
        """Initialize the Ollama correction engine.

        Args:
            model: Model name as known to Ollama (e.g., 'qwen2.5:7b').
            base_url: Ollama API base URL (default: http://localhost:11434/v1).
            style: Correction output style.
            temperature: LLM temperature.
            max_tokens: Maximum correction output tokens.
            timeout: Request timeout in seconds.
            **kwargs: Additional options.
        """
        super().__init__(
            model=model,
            style=style,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client: Any = None
        self._client_initialized = False

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "ollama"

    # ------------------------------------------------------------------
    # Client
    # ------------------------------------------------------------------

    def _get_client(self) -> Any:
        """Get or create the OpenAI client pointed at Ollama."""
        if not self._client_initialized:
            try:
                from openai import AsyncOpenAI

                self._client = AsyncOpenAI(
                    base_url=self.base_url,
                    api_key="ollama",  # Ollama doesn't require a real key
                    timeout=self.timeout,
                )
                self._client_initialized = True
                logger.debug("Ollama client initialized at %s", self.base_url)
            except ImportError:
                raise ImportError(
                    "openai package is not installed. Install it with:\n"
                    "  pip install openai"
                )
        return self._client

    # ------------------------------------------------------------------
    # Correction
    # ------------------------------------------------------------------

    async def correct(
        self,
        transcript: str,
        context: str | None = None,
    ) -> CorrectionResult:
        """Correct a raw ASR transcript using Ollama.

        Args:
            transcript: Raw text from the ASR engine.
            context: Optional context (e.g., active app name).

        Returns:
            CorrectionResult with cleaned text and metadata.
        """
        t_start = time.perf_counter()

        client = self._get_client()
        prompt = build_correction_prompt(
            transcript=transcript,
            style=self.style,
            context=context,
        )

        logger.debug("Sending correction request to Ollama (model=%s)...", self.model)

        try:
            response = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": CORRECTION_SYSTEM_PROMPTS[self.style.value]},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except Exception as exc:
            logger.error("Ollama correction request failed: %s", exc)
            raise

        corrected_text = response.choices[0].message.content or ""
        corrected_text = corrected_text.strip()

        if corrected_text.startswith('"') and corrected_text.endswith('"'):
            corrected_text = corrected_text[1:-1]

        latency_ms = (time.perf_counter() - t_start) * 1000

        logger.debug(
            "Ollama correction complete in %.0fms: %d→%d chars",
            latency_ms,
            len(transcript),
            len(corrected_text),
        )

        return CorrectionResult(
            corrected_text=corrected_text,
            original_text=transcript,
            style=CorrectionStyle(self.style.value),
            model=self.model,
            latency_ms=latency_ms,
            metadata={
                "engine": "ollama",
                "finish_reason": response.choices[0].finish_reason,
            },
        )

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    async def health_check(self) -> bool:
        """Check if Ollama is running and the model is available.

        Returns:
            True if Ollama is reachable and the model exists.
        """
        try:
            import httpx

            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.base_url}/models")
                if response.status_code != 200:
                    return False

                models = response.json()
                model_ids = [m.get("id", "") for m in models.get("data", [])]

                return self.model in model_ids or any(
                    self.model.lower() in mid.lower() for mid in model_ids
                )

        except Exception as exc:
            logger.debug("Ollama health check failed: %s", exc)
            return False
