"""Answerer plug — the seam between the app-level eval and the generation backend.

Mirror of `eval.retriever`. The harness scores an answer + its citations; it must
not care *how* they were produced. `load_answerer(cfg)` resolves an object exposing
`async answer(question) -> AnswerOut`:

  - default: wraps the real app.backend.chat.ChatService (retrieval + one LLM call).
  - EVAL_ANSWERER="pkg.mod:factory" override: import a different builder
    (factory(cfg) -> object with .answer(question)) without touching the harness.
  - mock=True: an in-process, gold-aware answerer to self-test the scoring path with
    no network (no Voyage, no Qdrant, no OpenRouter).

`AnswerOut.citations` carries the `citations_payload` shape (index, chunk_id, snippet,
tag, …) — the [n] -> source-chunk join the judge and the citation metrics both need.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from typing import Protocol

from indexing.config import AppConfig


@dataclass(slots=True)
class AnswerOut:
    answer: str                       # generated answer text, with inline [n] markers
    citations: list[dict] = field(default_factory=list)  # citations_payload entries


class Answerer(Protocol):
    async def answer(self, question: str) -> AnswerOut: ...
    async def aclose(self) -> None: ...


# --------------------------------------------------------------------------- #
# Adapter over the real backend (ChatService)
# --------------------------------------------------------------------------- #


class BackendAnswerer:
    """Wraps app.backend.chat.ChatService — one retrieval + one LLM call per question."""

    def __init__(self, cfg: AppConfig):
        # lazy: pulls in voyage/qdrant/openrouter clients
        from app.backend.chat import ChatService, citations_payload

        self._svc = ChatService(cfg)
        self._payload = citations_payload

    async def answer(self, question: str) -> AnswerOut:
        res = await self._svc.ask(question)
        return AnswerOut(answer=res.answer, citations=self._payload(res.retrieval.hits))

    async def aclose(self) -> None:
        await self._svc.aclose()


# --------------------------------------------------------------------------- #
# Mock answerer (scoring self-test; no network)
# --------------------------------------------------------------------------- #


class MockAnswerer:
    """Deterministic, gold-aware answerer for harness self-test.

    Given a {question: gold_chunk_ids} map, it returns an answer that cites every
    gold chunk exactly once via inline [n] markers, with a citations payload whose
    source order matches — so citation precision/recall/F1 are perfect and the
    plumbing/math can be exercised with no backend. NOT a quality signal.
    """

    def __init__(self, gold_by_question: dict[str, list[str]]):
        self._gold = gold_by_question

    async def answer(self, question: str) -> AnswerOut:
        gold = self._gold.get(question, [])
        citations = [
            {"index": i, "chunk_id": cid, "snippet": f"mock snippet for {cid}",
             "tag": f"[MOCK {i}]"}
            for i, cid in enumerate(gold, start=1)
        ]
        markers = "".join(f"[{i}]" for i in range(1, len(gold) + 1))
        answer = f"Mock answer to: {question} {markers}".strip()
        return AnswerOut(answer=answer, citations=citations)

    async def aclose(self) -> None:
        return None


# --------------------------------------------------------------------------- #
# Resolver
# --------------------------------------------------------------------------- #


def load_answerer(
    cfg: AppConfig,
    *,
    mock: bool = False,
    gold_by_question: dict[str, list[str]] | None = None,
) -> Answerer:
    if mock:
        return MockAnswerer(gold_by_question or {})

    override = os.environ.get("EVAL_ANSWERER")
    if override:
        # "package.module:factory" -> factory(cfg) -> answerer
        mod_name, _, attr = override.partition(":")
        if not attr:
            raise ValueError(f"EVAL_ANSWERER must be 'module:factory', got {override!r}")
        factory = getattr(importlib.import_module(mod_name), attr)
        return factory(cfg)

    return BackendAnswerer(cfg)
