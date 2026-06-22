"""FastAPI app: the one-process backend for the chat frontend.

Endpoints:
  POST /api/ask                 ask a question; streams the answer over SSE
  GET  /api/conversations       list conversations
  POST /api/conversations       create an empty conversation
  GET  /api/conversations/{id}  full message history
  GET  /api/health              liveness

The Next.js static export is mounted at "/" when present (built later). Run from
the repo root:  uvicorn app.backend.server:app
"""

from __future__ import annotations

import csv
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from indexing.config import load_config

from ..db.conversations import ConversationStore
from .chat import ChatService

load_dotenv()  # OPENROUTER_API_KEY / VOYAGE_API_KEY from repo-root .env

# Optional Next.js static export (built in a later phase); mounted only if present.
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend" / "out"

# Eval artifacts live at repo root (backend → app → root). Resolve from __file__,
# never CWD, so the server serves them regardless of where it was launched.
RESULTS_DIR = Path(__file__).resolve().parents[2] / "eval" / "results"
_LEADERBOARDS = {"retrieval": "leaderboard.csv", "answer": "answer_leaderboard.csv"}


def _safe_results_path(name: str, *rest: str) -> Path | None:
    """Resolve RESULTS_DIR/name[/rest...] iff it stays within RESULTS_DIR (no
    traversal via '..'/absolute components). Returns None on escape."""
    base = RESULTS_DIR.resolve()
    target = (base / name).joinpath(*rest).resolve()
    if base != target and base not in target.parents:
        return None
    return target


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    app.state.cfg = cfg
    app.state.chat = ChatService(cfg)
    app.state.store = ConversationStore(cfg.storage.chat_db)
    try:
        yield
    finally:
        await app.state.chat.aclose()


app = FastAPI(title="EDGAR RAG", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev: the Next dev server runs on a different port
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str
    conversation_id: str | None = None


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok", "collection": app.state.cfg.qdrant_collection}


@app.get("/api/conversations")
async def list_conversations() -> list[dict]:
    return [asdict(c) for c in app.state.store.list_conversations()]


@app.post("/api/conversations")
async def create_conversation() -> dict:
    return asdict(app.state.store.create_conversation())


@app.get("/api/conversations/{conversation_id}")
async def get_conversation(conversation_id: str) -> dict:
    store = app.state.store
    conv = store.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    return {
        "conversation": asdict(conv),
        "messages": [asdict(m) for m in store.get_messages(conversation_id)],
    }


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


@app.post("/api/ask")
async def ask(req: AskRequest) -> StreamingResponse:
    store: ConversationStore = app.state.store
    chat: ChatService = app.state.chat
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is empty")

    conv_id = req.conversation_id
    if conv_id is None:
        conv_id = store.create_conversation(title=question[:80]).id
    elif store.get_conversation(conv_id) is None:
        raise HTTPException(status_code=404, detail="conversation not found")

    history = store.history_for_llm(conv_id)  # prior turns, before this question
    store.add_message(conv_id, "user", question)

    async def event_stream() -> AsyncIterator[str]:
        citations: list[dict] = []
        # Tell the client which conversation this belongs to (esp. for new ones).
        yield _sse({"type": "conversation", "conversation_id": conv_id})
        async for event in chat.ask_stream(question, history=history):
            if event["type"] == "meta":
                citations = event["citations"]
            if event["type"] == "done":
                store.add_message(conv_id, "assistant", event["answer"], citations)
            yield _sse(event)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/api/eval/leaderboard")
async def eval_leaderboard(kind: str) -> list[dict]:
    """Rows of a leaderboard CSV (kind = retrieval | answer). Values are strings;
    the frontend coerces metrics. Missing file → empty list."""
    fname = _LEADERBOARDS.get(kind)
    if fname is None:
        raise HTTPException(status_code=400, detail=f"unknown kind: {kind!r}")
    path = RESULTS_DIR / fname
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


@app.get("/api/eval/runs/{run_id}/config")
async def eval_run_config(run_id: str) -> dict:
    """The verbatim config.yaml snapshot saved for a run."""
    path = _safe_results_path(run_id, "config.yaml")
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="run config not found")
    return {"run_id": run_id, "config": path.read_text()}


@app.get("/api/eval/prompts/{prompt_hash}")
async def eval_prompt(prompt_hash: str) -> dict:
    """The content-addressed answer prompt text for a given hash."""
    path = _safe_results_path("prompts", f"{prompt_hash}.txt")
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="prompt not found")
    return {"hash": prompt_hash, "text": path.read_text()}


if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
