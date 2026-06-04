"""LM Studio correction engine.

Uses LM Studio's OpenAI-compatible API at http://localhost:1234/v1
to clean and correct raw ASR transcripts. LM Studio runs locally,
so all data stays on-device.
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


class LMStudioEngine(CorrectionEngine):
    """Text correction via LM Studio's local OpenAI-compatible API.

    Connects to LM Studio's built-in HTTP server and uses the loaded
    model to clean up raw dictation transcripts. Supports all
    correction styles (auto, professional, casual, verbatim).

    The correction prompt is carefully designed to:
    - Remove filler words (um, uh, like, you know, etc.)
    - Resolve self-corrections ("make it 5... no, 7" → "make it 7")
    - Fix homophone errors based on context
    - Add proper punctuation and capitalization
    - Structure into paragraphs when appropriate
    - Preserve technical terms, names, and jargon
    """

    def __init__(
        self,
        model: str = "flowscribe-0.5b",
        base_url: str = "http://localhost:1234/v1",
        style: CorrectionStyle = CorrectionStyle.AUTO,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: int = 30,
        **kwargs: Any,
    ) -> None:
        """Initialize the LM Studio correction engine.

        Args:
            model: Model name as known to LM Studio.
            base_url: LM Studio API base URL.
            style: Correction output style.
            temperature: LLM temperature (keep low for consistent output).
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
        return "lm-studio"

    # ------------------------------------------------------------------
    # Client
    # ------------------------------------------------------------------

    def _get_client(self) -> Any:
        """Get or create the OpenAI client pointed at LM Studio."""
        if not self._client_initialized:
            try:
                from openai import AsyncOpenAI

                self._client = AsyncOpenAI(
                    base_url=self.base_url,
                    api_key="lm-studio",  # LM Studio doesn't require a real key
                    timeout=self.timeout,
                )
                self._client_initialized = True
                logger.debug("LM Studio client initialized at %s", self.base_url)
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
        """Correct a raw ASR transcript using LM Studio.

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

        logger.debug("Sending correction request to LM Studio (model=%s)...", self.model)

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
            logger.error("LM Studio correction request failed: %s", exc)
            raise

        choice = response.choices[0]
        corrected_text = choice.message.content or ""
        corrected_text = corrected_text.strip()

        # Detect reasoning models that consumed all tokens on thinking
        reasoning_content = getattr(choice.message, "reasoning_content", None)
        finish_reason = choice.finish_reason
        usage = getattr(response, "usage", None)

        if not corrected_text and reasoning_content and finish_reason == "length":
            logger.error(
                "Correction returned EMPTY content because the reasoning model "
                "consumed all %d tokens on internal thinking (%d reasoning tokens). "
                "Increase max_tokens in your config (e.g. 2048 or 4096) to give "
                "the model room for both reasoning and output.",
                self.max_tokens,
                getattr(usage, "completion_tokens", 0) if usage else 0,
            )
            raise RuntimeError(
                f"Reasoning model exhausted max_tokens ({self.max_tokens}) on "
                f"thinking. Increase correction.max_tokens to at least 2048."
            )

        # Sometimes the model wraps in quotes — strip them
        if corrected_text.startswith('"') and corrected_text.endswith('"'):
            corrected_text = corrected_text[1:-1]

        latency_ms = (time.perf_counter() - t_start) * 1000

        logger.debug(
            "Correction complete in %.0fms: %d→%d chars",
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
                "engine": "lm-studio",
                "finish_reason": finish_reason,
            },
        )

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    async def health_check(self) -> bool:
        """Check if LM Studio is running and the model is available.

        Returns:
            True if LM Studio is reachable and has a model loaded.
        """
        try:
            import httpx

            async with httpx.AsyncClient(timeout=5.0) as client:
                # LM Studio exposes a /v1/models endpoint
                response = await client.get(f"{self.base_url}/models")
                if response.status_code != 200:
                    return False

                models = response.json()
                model_ids = [m.get("id", "") for m in models.get("data", [])]

                # Check if our configured model is loaded
                return self.model in model_ids or any(
                    self.model.lower() in mid.lower() for mid in model_ids
                )

        except Exception as exc:
            logger.debug("LM Studio health check failed: %s", exc)
            return False
