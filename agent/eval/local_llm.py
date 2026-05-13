"""DeepEval-compatible wrapper for the local LM Studio model server."""

from __future__ import annotations

from typing import Any

from deepeval.models import DeepEvalBaseLLM

# Thinking models need more room to finish reasoning before producing the answer.
_SCHEMA_MAX_TOKENS = 1024
_JSON_SUFFIX = (
    "\n\nRespond with ONLY a valid JSON object matching the requested schema. "
    "No explanation, no markdown fences, just raw JSON."
)


class LocalCodeReviewerLLM(DeepEvalBaseLLM):
    """Wraps the local OpenAI-compatible server for use as a DeepEval judge."""

    def __init__(
        self,
        base_url: str = "http://192.168.1.54:1234/v1",
        model: str = "gemma-4-e4b-it",
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ):
        self.base_url = base_url
        self._model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def load_model(self) -> Any:
        from openai import OpenAI
        return OpenAI(base_url=self.base_url, api_key="not-needed")

    @staticmethod
    def _extract_content(message) -> str:
        """Prefer content; fall back to reasoning_content for thinking models."""
        text = (message.content or "").strip()
        if not text:
            text = (getattr(message, "reasoning_content", "") or "").strip()
        return text

    def _build_messages(self, prompt: str, schema: Any) -> tuple[list, int]:
        """Return (messages, max_tokens) adjusted for schema vs. plain calls."""
        if schema is not None:
            return [{"role": "user", "content": prompt + _JSON_SUFFIX}], _SCHEMA_MAX_TOKENS
        return [{"role": "user", "content": prompt}], self.max_tokens

    def generate(self, prompt: str, schema: Any = None) -> str:
        client = self.load_model()
        messages, max_tokens = self._build_messages(prompt, schema)
        response = client.chat.completions.create(
            model=self._model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=self.temperature,
        )
        return self._extract_content(response.choices[0].message)

    async def a_generate(self, prompt: str, schema: Any = None) -> str:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(base_url=self.base_url, api_key="not-needed")
        messages, max_tokens = self._build_messages(prompt, schema)
        response = await client.chat.completions.create(
            model=self._model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=self.temperature,
        )
        return self._extract_content(response.choices[0].message)

    def get_model_name(self) -> str:
        return self._model
