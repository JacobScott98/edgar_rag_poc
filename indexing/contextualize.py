"""Stage 4 — contextual chunking (Anthropic-style), section-scoped + cached.

For each chunk we ask a cheap model (Gemini 2.5 Flash-Lite via OpenRouter) for a
1-2 sentence blurb situating the chunk within its filing/section. The blurb is
prepended to the chunk before DENSE embedding only (BM25 keeps raw text).

Scope is the chunk's SECTION, not the whole filing: the prompt carries the
filing metadata + section label rather than the ~70K-token body, which keeps the
one-time index cheap. The content_hash cache means a chunk-config sweep only pays
to re-contextualize chunks whose text actually changed.
"""

from __future__ import annotations

import asyncio
import hashlib

from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from .config import AppConfig
from .models import Chunk, FilingMeta
from .store import SqliteStore


def _build_prompt(cfg: AppConfig, meta: FilingMeta, chunk: Chunk) -> str:
    return cfg.contextualization.prompt.format(
        form_type=meta.form_type,
        company=meta.company or meta.ticker,
        ticker=meta.ticker,
        report_period=meta.report_period or meta.quarter or "n/a",
        section=chunk.section or "(front matter)",
        chunk_text=chunk.chunk_text,
    )


class Contextualizer:
    def __init__(self, cfg: AppConfig, store: SqliteStore):
        self.cfg = cfg
        self.store = store
        self.ccfg = cfg.models.contextualizer
        self.scope = cfg.contextualization.scope
        self.model = self.ccfg.model
        self._client: AsyncOpenAI | None = None
        # Semaphore is created inside _run() — it must bind to the event loop
        # that asyncio.run() creates per filing, not to one made at construction.
        self._sem: asyncio.Semaphore | None = None

    def preflight(self) -> None:
        """Fail fast (and clearly) if the key is missing, before any async work."""
        _ = self.ccfg.api_key

    @property
    def client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(
                base_url=self.ccfg.base_url,
                api_key=self.ccfg.api_key,
                default_headers={
                    "HTTP-Referer": "https://eliza-edgar-rag.local",
                    "X-Title": "Eliza EDGAR RAG",
                },
            )
        return self._client

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20))
    async def _call(self, prompt: str) -> str:
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.ccfg.max_tokens,
            temperature=self.ccfg.temperature,
        )
        return (resp.choices[0].message.content or "").strip()

    async def _one(self, meta: FilingMeta, chunk: Chunk) -> tuple[str, str, str, bool]:
        """Return (chunk_id, cache_key, blurb, from_cache).

        The cache key is a hash of the full prompt (company + period + section +
        chunk text), not the chunk text alone: companies reuse boilerplate
        verbatim across years, so identical text in two filings must still get
        distinct, period-correct blurbs.
        """
        prompt = _build_prompt(self.cfg, meta, chunk)
        key = hashlib.sha256(prompt.encode()).hexdigest()
        cached = self.store.get_cached_blurb(key, self.scope, self.model)
        if cached is not None:
            return chunk.chunk_id, key, cached, True
        async with self._sem:
            blurb = await self._call(prompt)
        return chunk.chunk_id, key, blurb, False

    async def _process_filing(self, meta: FilingMeta, chunks: list[Chunk]) -> dict[str, int]:
        results = await asyncio.gather(*(self._one(meta, c) for c in chunks))
        hits = 0
        by_id = {c.chunk_id: c for c in chunks}
        for chunk_id, key, blurb, from_cache in results:
            hits += from_cache
            c = by_id[chunk_id]
            c.context_blurb = blurb
            self.store.set_blurb(chunk_id, blurb)
            if not from_cache:
                self.store.put_cached_blurb(key, self.scope, self.model, blurb)
        self.store.commit()
        return {"total": len(chunks), "cache_hits": hits, "api_calls": len(chunks) - hits}

    async def _run_all(self, filing_ids: list[str], progress=None) -> dict[str, int]:
        # One event loop + one client + one semaphore for the whole stage; chunks
        # are fetched per filing (memory-safe) and written as each filing finishes.
        self._sem = asyncio.Semaphore(self.ccfg.max_concurrency)
        agg = {"total": 0, "cache_hits": 0, "api_calls": 0}
        try:
            for fid in filing_ids:
                meta = self.store.get_meta(fid)
                chunks = self.store.chunks_for_filing(fid)
                r = await self._process_filing(meta, chunks)
                for k in agg:
                    agg[k] += r[k]
                if progress:
                    progress(fid, agg)
        finally:
            if self._client is not None:
                await self._client.close()
                self._client = None
        return agg

    def run(self, filing_ids: list[str], progress=None) -> dict[str, int]:
        if not self.cfg.contextualization.enabled or self.scope == "none":
            return {"total": 0, "cache_hits": 0, "api_calls": 0}
        self.preflight()
        return asyncio.run(self._run_all(filing_ids, progress=progress))
