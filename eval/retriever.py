"""Retriever plug — the seam between the eval harness and a retrieval backend.

The harness scores `ranked_chunk_ids`; it must not care *how* they were produced.
`load_retriever(cfg)` resolves a callable `retrieve(question) -> RetrievalOutput`:

  - default: wraps the real app.backend.rag.Retriever (built by the backend).
  - EVAL_RETRIEVER="pkg.mod:factory" override: import a different builder
    (factory(cfg) -> object with .retrieve(question)) without touching the harness.
  - mock=True: an in-process, gold-aware retriever to self-test the metric path
    with no network / no Qdrant.

`RetrievalOutput` carries the reranked top-k `ranked_chunk_ids` (what the metrics
score) plus `expanded_chunk_ids` — the ids reachable after ±N neighbour
expansion — so expansion's effect on recall can be reported separately.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from typing import Protocol

from indexing.config import AppConfig


@dataclass(slots=True)
class RetrievalOutput:
    ranked_chunk_ids: list[str]            # reranked top-k, the ranking we score
    expanded_chunk_ids: set[str] = field(default_factory=set)  # ranked + neighbours


class Retriever(Protocol):
    def retrieve(self, question: str) -> RetrievalOutput: ...


# --------------------------------------------------------------------------- #
# Adapter over the real backend retriever
# --------------------------------------------------------------------------- #


class BackendRetriever:
    """Wraps app.backend.rag.Retriever, projecting its rich result to chunk_ids.

    The backend folds neighbour text into each hit (it doesn't surface neighbour
    chunk_ids as separate hits), so we re-derive the expanded id set from the
    same filing_id:index arithmetic the backend uses, driven by the same config.
    """

    def __init__(self, cfg: AppConfig):
        from app.backend.rag import Retriever as _Backend  # lazy: needs voyage/qdrant

        self.cfg = cfg
        self._inner = _Backend(cfg)
        exp = cfg.retrieval.expansion
        self._neighbors = exp.neighbors if exp.mode == "neighbors" else 0

    def retrieve(self, question: str) -> RetrievalOutput:
        res = self._inner.retrieve(question)
        ranked = [h.chunk_id for h in res.hits]
        expanded: set[str] = set(ranked)
        if self._neighbors > 0:
            for h in res.hits:
                fid = h.payload.get("filing_id", "")
                idx = h.payload.get("chunk_index")
                if fid and idx is not None:
                    lo = max(0, idx - self._neighbors)
                    hi = idx + self._neighbors
                    expanded.update(f"{fid}:{i}" for i in range(lo, hi + 1))
        return RetrievalOutput(ranked_chunk_ids=ranked, expanded_chunk_ids=expanded)


# --------------------------------------------------------------------------- #
# Mock retriever (metric self-test; no network)
# --------------------------------------------------------------------------- #


class MockRetriever:
    """Deterministic, gold-aware retriever for harness self-test.

    Given a {question: gold_chunk_ids} map, it returns a ranking that places the
    gold chunks at a fixed, known offset among decoys — so the resulting
    aggregate metrics are predictable and the harness can be exercised end-to-end
    with no Qdrant/Voyage. NOT a quality signal; only proves the plumbing/math.
    """

    def __init__(self, gold_by_question: dict[str, list[str]], top_k: int = 10, offset: int = 1):
        self._gold = gold_by_question
        self._k = top_k
        self._offset = offset  # rank index (0-based) of the first gold hit

    def retrieve(self, question: str) -> RetrievalOutput:
        gold = self._gold.get(question, [])
        ranked: list[str] = [f"_decoy_{i}" for i in range(self._offset)]
        ranked.extend(gold)
        while len(ranked) < self._k:
            ranked.append(f"_decoy_{len(ranked)}")
        ranked = ranked[: self._k]
        return RetrievalOutput(ranked_chunk_ids=ranked, expanded_chunk_ids=set(ranked))


# --------------------------------------------------------------------------- #
# Resolver
# --------------------------------------------------------------------------- #


def load_retriever(
    cfg: AppConfig,
    *,
    mock: bool = False,
    gold_by_question: dict[str, list[str]] | None = None,
) -> Retriever:
    if mock:
        return MockRetriever(gold_by_question or {}, top_k=cfg.retrieval.top_k)

    override = os.environ.get("EVAL_RETRIEVER")
    if override:
        # "package.module:factory" -> factory(cfg) -> retriever
        mod_name, _, attr = override.partition(":")
        if not attr:
            raise ValueError(
                f"EVAL_RETRIEVER must be 'module:factory', got {override!r}"
            )
        factory = getattr(importlib.import_module(mod_name), attr)
        return factory(cfg)

    return BackendRetriever(cfg)
