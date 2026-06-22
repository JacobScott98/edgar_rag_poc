"""Stage 5 — dense embedding with Voyage, with a content_hash vector cache.

The dense input is `context_blurb + chunk_text` (the contextualized text); BM25
sparse vectors are built later, Qdrant-side, from the RAW chunk text. Vectors are
cached on (content_hash, model, dim) so re-embedding an unchanged chunk — or
re-running after a crash — costs nothing.
"""

from __future__ import annotations

import hashlib

from tenacity import retry, stop_after_attempt, wait_exponential

import voyageai

from .config import AppConfig
from .models import Chunk
from .store import SqliteStore
from .tokenizer import Tokenizer


class Embedder:
    def __init__(self, cfg: AppConfig, store: SqliteStore, tok: Tokenizer):
        self.cfg = cfg
        self.store = store
        self.tok = tok
        self.ecfg = cfg.models.embedding
        self._client: voyageai.Client | None = None

    @property
    def client(self) -> voyageai.Client:
        if self._client is None:
            self._client = voyageai.Client(api_key=self.ecfg.api_key)
        return self._client

    def _dense_input(self, chunk: Chunk) -> str:
        if chunk.context_blurb:
            return self.cfg.contextualization.prepend_template.format(
                blurb=chunk.context_blurb, chunk_text=chunk.chunk_text
            )
        return chunk.chunk_text

    @staticmethod
    def _cache_key(dense_input: str) -> str:
        # Key on what is actually embedded (blurb + chunk), so a changed blurb
        # correctly invalidates the cached vector.
        return hashlib.sha256(dense_input.encode()).hexdigest()

    @retry(stop=stop_after_attempt(6), wait=wait_exponential(min=2, max=60))
    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        resp = self.client.embed(
            texts,
            model=self.ecfg.model,
            input_type=self.ecfg.input_type,
            output_dimension=self.ecfg.dim,
        )
        return resp.embeddings

    def _batches(self, chunks: list[Chunk]) -> list[list[Chunk]]:
        """Group by both count and a token budget (Voyage caps tokens/request).

        Count the ACTUAL dense input (blurb + chunk_text), not just chunk_text:
        the prepended blurb adds tokens, and at large chunk_tokens a 128-count
        batch otherwise overflows Voyage's 120k/request limit. The 0.85 factor is
        headroom for Voyage tokenizing heavier than tiktoken (our offline proxy).
        """
        budget = self.ecfg.max_batch_tokens * 0.85
        batches: list[list[Chunk]] = []
        cur: list[Chunk] = []
        cur_tok = 0
        for c in chunks:
            t = self.tok.count(self._dense_input(c))
            if cur and (len(cur) >= self.ecfg.batch_size or cur_tok + t > budget):
                batches.append(cur)
                cur, cur_tok = [], 0
            cur.append(c)
            cur_tok += t
        if cur:
            batches.append(cur)
        return batches

    def embed_filing(self, chunks: list[Chunk]) -> dict[str, object]:
        """Return {'vectors': {chunk_id: vec}, 'cache_hits': n, 'api_calls': n}."""
        vectors: dict[str, list[float]] = {}
        model, dim = self.ecfg.model, self.ecfg.dim
        keys: dict[str, str] = {}  # chunk_id -> cache key (hash of embedded input)
        todo: list[Chunk] = []
        hits = 0
        for c in chunks:
            key = self._cache_key(self._dense_input(c))
            keys[c.chunk_id] = key
            cached = self.store.get_cached_vector(key, model, dim)
            if cached is not None:
                vectors[c.chunk_id] = cached
                hits += 1
            else:
                todo.append(c)

        api_calls = 0
        for batch in self._batches(todo):
            embs = self._embed_batch([self._dense_input(c) for c in batch])
            api_calls += len(batch)
            for c, vec in zip(batch, embs):
                vectors[c.chunk_id] = vec
                self.store.put_cached_vector(keys[c.chunk_id], model, dim, vec)
        self.store.commit()
        return {"vectors": vectors, "cache_hits": hits, "api_calls": api_calls}
