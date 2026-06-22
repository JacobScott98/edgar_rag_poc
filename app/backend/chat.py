"""ChatService — the end-to-end flow, reusable inside or outside the ASGI server.

    user message → RAG retrieval → prompt template → one streaming LLM call

Exactly one generative call per question (`llm.stream` / `llm.complete`). Retrieval
(embedding, BM25, fusion, rerank, expansion) is synchronous and CPU/IO-bound, so
it runs in a worker thread to avoid blocking the event loop. The eval pipeline can
import this directly and call `ask()`; the server uses `ask_stream()`.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass

from indexing.config import AppConfig

from .llm import AnswerLLM
from .prompt import build_messages
from .rag import Citation, Hit, RetrievalResult, Retriever


@dataclass(slots=True)
class AnswerResult:
    answer: str
    citations: list[Citation]
    retrieval: RetrievalResult


def citations_payload(hits: list[Hit]) -> list[dict]:
    """Citations as plain dicts for SSE / JSON / persistence.

    Each entry is the full Citation plus `index` (the 1-based source number the
    answer LLM cites as [n], matching `rag._assemble`) and `snippet` (the chunk
    text shown in the frontend's citation tooltip / source card).
    """
    out: list[dict] = []
    for i, h in enumerate(hits, start=1):
        d = asdict(h.citation)
        d["index"] = i
        d["snippet"] = h.text
        out.append(d)
    return out


class ChatService:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.retriever = Retriever(cfg)
        self.llm = AnswerLLM(cfg)

    async def _retrieve(self, question: str) -> RetrievalResult:
        return await asyncio.to_thread(self.retriever.retrieve, question)

    async def ask(self, question: str, history: list[dict] | None = None) -> AnswerResult:
        """Non-streaming: full answer + citations. One LLM call."""
        rr = await self._retrieve(question)
        messages = build_messages(question, rr.context, history)
        answer = await self.llm.complete(messages)
        return AnswerResult(answer=answer, citations=rr.citations, retrieval=rr)

    async def ask_stream(
        self, question: str, history: list[dict] | None = None
    ) -> AsyncIterator[dict]:
        """Streaming: yields a 'meta' event (citations) then 'token' events, and a
        final 'done' event carrying the full answer. One LLM call."""
        rr = await self._retrieve(question)
        messages = build_messages(question, rr.context, history)
        yield {"type": "meta", "citations": citations_payload(rr.hits),
               "filter": rr.filter_applied}
        parts: list[str] = []
        async for delta in self.llm.stream(messages):
            parts.append(delta)
            yield {"type": "token", "text": delta}
        yield {"type": "done", "answer": "".join(parts)}

    async def aclose(self) -> None:
        await self.llm.aclose()
