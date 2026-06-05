"""LM Studio correction engine.

Uses LM Studio's OpenAI-compatible API at http://localhost:1234/v1
to clean and correct raw ASR transcripts. LM Studio runs locally,
so all data stays on-device.
"""

from __future__ import annotations

import logging
import re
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


# =============================================================================
# Reasoning model helpers
# =============================================================================


def _extract_from_reasoning(reasoning_text: str) -> str | None:
    """Try to extract the actual answer from a reasoning model's thinking output.

    Reasoning models (qwen3.5, deepseek-r1, etc.) put their chain-of-thought
    in reasoning_content and the final answer in content. When content is
    empty (all tokens burned on thinking), we try to find the answer buried
    in the reasoning text.

    Strategies tried in order:
    1. Look for explicit answer markers at the end
    2. Take the last non-empty paragraph
    3. Look for text after the last code block or separator

    Returns the extracted text, or None if nothing found.
    """
    if not reasoning_text or not reasoning_text.strip():
        return None

    text = reasoning_text.strip()

    # Strategy 1: Common reasoning model answer markers
    answer_patterns = [
        r'(?:^|\n)\s*(?:Final\s+)?Answer\s*:\s*\n?(.+?)(?:\n\n|\Z)',
        r'(?:^|\n)\s*Cleaned\s+text\s*:\s*\n?(.+?)(?:\n\n|\Z)',
        r'(?:^|\n)\s*Output\s*:\s*\n?(.+?)(?:\n\n|\Z)',
        r'(?:^|\n)\s*Corrected\s*:\s*\n?(.+?)(?:\n\n|\Z)',
        r'\n\s*---+\s*\n(.+?)(?:\n\n|\Z)',  # Separator line
        r"(?:^|\n)\s*Here(?:'s| is) the cleaned (?:up )?text\s*:?\s*\n?(.+?)(?:\n\n|\Z)",
    ]

    for pattern in answer_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)
        if matches:
            # Take the last match (most likely to be the final answer)
            candidate = matches[-1].strip()
            # Clean up: remove markdown quotes, extra whitespace
            candidate = re.sub(r'^["\']|["\']$', '', candidate)
            if len(candidate) > 5:  # Must be substantial
                logger.info(
                    "Extracted answer from reasoning_content using pattern: %s",
                    pattern[:50],
                )
                return candidate

    # Strategy 2: Try to find the last substantial paragraph that looks like
    # cleaned text (not meta-commentary about the task)
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    # Filter out paragraphs that look like thinking/analysis
    thinking_markers = [
        r'^(okay|let me|i need|first|now|the user|the speaker|looking at)',
        r'^(here we|we need|we can|we should|let\'s|i\'ll|i will)',
        r'^(the transcript|the raw|the original|the input)',
        r'^[\[\(]',  # Starts with bracket (often meta)
        r'^\d+\.\s',  # Numbered list item (often analysis steps)
    ]
    content_paragraphs = []
    for p in paragraphs:
        if not any(re.match(m, p, re.IGNORECASE) for m in thinking_markers):
            content_paragraphs.append(p)

    if content_paragraphs:
        # Take the last one that's long enough
        for p in reversed(content_paragraphs):
            if len(p) > 10:
                logger.info(
                    "Extracted answer from reasoning_content (last content paragraph)"
                )
                return p

    return None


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
                    max_retries=0,  # Don't retry on timeout (one long wait is enough)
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

        # Build request kwargs — try to disable reasoning if the model supports it
        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": CORRECTION_SYSTEM_PROMPTS[self.style.value]},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        # Attempt to disable reasoning (LM Studio may or may not honor these)
        request_kwargs["extra_body"] = {
            "enable_thinking": False,
            "reasoning": {"enabled": False},
        }

        try:
            response = await client.chat.completions.create(**request_kwargs)
        except Exception as exc:
            # Retry without extra_body if it caused an error
            if "extra_body" in str(exc).lower() or "enable_thinking" in str(exc).lower():
                logger.debug("extra_body rejected, retrying without reasoning-disable params")
                request_kwargs.pop("extra_body", None)
                try:
                    response = await client.chat.completions.create(**request_kwargs)
                except Exception as exc2:
                    logger.error("LM Studio correction request failed: %s", exc2)
                    raise
            else:
                logger.error("LM Studio correction request failed: %s", exc)
                raise

        choice = response.choices[0]
        corrected_text = choice.message.content or ""
        corrected_text = corrected_text.strip()

        # Detect reasoning models
        reasoning_content = getattr(choice.message, "reasoning_content", None)
        finish_reason = choice.finish_reason
        usage = getattr(response, "usage", None)

        # --- Handle empty content from reasoning models ---
        if not corrected_text and reasoning_content:
            logger.warning(
                "Content is empty but reasoning_content present (%d chars). "
                "Trying to extract answer from reasoning output...",
                len(reasoning_content),
            )

            extracted = _extract_from_reasoning(reasoning_content)
            if extracted:
                logger.info(
                    "Successfully extracted answer from reasoning_content (%d chars).",
                    len(extracted),
                )
                corrected_text = extracted
            elif finish_reason == "length":
                reasoning_tokens = (
                    getattr(usage, "completion_tokens", 0) if usage else 0
                )
                logger.error(
                    "Correction returned EMPTY content — reasoning model consumed "
                    "all %d tokens on internal thinking (%d reasoning tokens). "
                    "Could not extract answer from reasoning output.",
                    self.max_tokens,
                    reasoning_tokens,
                )
                raise RuntimeError(
                    f"Reasoning model '{self.model}' used all {self.max_tokens} "
                    f"tokens for thinking and produced no output.\n\n"
                    f"To fix this:\n"
                    f"  1. In LM Studio, load a non-reasoning model like "
                    f"'Qwen2.5-7B-Instruct' or 'Llama 3.2-3B-Instruct'\n"
                    f"  2. OR disable reasoning in LM Studio's model settings (right sidebar)\n"
                    f"  3. OR increase max_tokens to 8192 in "
                    f"~/.config/voxzilla/config.yaml"
                )
            else:
                logger.warning(
                    "Could not extract answer from reasoning_content, "
                    "but finish_reason=%s — using raw transcript as fallback.",
                    finish_reason,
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
