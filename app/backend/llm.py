"""Answer LLM — the single user-facing generation call (Claude Sonnet 4.6 via
OpenRouter).

Reuses the OpenRouter-over-OpenAI-SDK pattern from `indexing.contextualize`, but
keeps one long-lived `AsyncOpenAI` for the process (the server is long-running),
and exposes both a streaming and a non-streaming entry point so the same client
serves the SSE endpoint and the eval pipeline.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from indexing.config import AppConfig


class AnswerLLM:
    def __init__(self, cfg: AppConfig):
        acfg = cfg.models.answer
        if acfg is None:
            raise RuntimeError("config.models.answer is not set; required for the app layer.")
        self.acfg = acfg
        self.client = AsyncOpenAI(
            base_url=acfg.base_url,
            api_key=acfg.api_key,
            default_headers={
                "HTTP-Referer": "https://eliza-edgar-rag.local",
                "X-Title": "Eliza EDGAR RAG",
            },
        )

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        """Yield content deltas. One generative call (streamed)."""
        stream = await self.client.chat.completions.create(
            model=self.acfg.model,
            messages=messages,
            max_tokens=self.acfg.max_tokens,
            temperature=self.acfg.temperature,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20))
    async def complete(self, messages: list[dict]) -> str:
        """Return the full answer in one shot (for eval / non-streaming callers)."""
        resp = await self.client.chat.completions.create(
            model=self.acfg.model,
            messages=messages,
            max_tokens=self.acfg.max_tokens,
            temperature=self.acfg.temperature,
        )
        return (resp.choices[0].message.content or "").strip()

    async def aclose(self) -> None:
        await self.client.close()
