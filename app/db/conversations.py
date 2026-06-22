"""Conversation + message persistence for the chat app.

Stdlib sqlite3, a separate DB file from the corpus store. A fresh connection is
opened per call (`check_same_thread=False`, WAL) so it's safe to use from the
async server's worker threads without sharing a connection. Deliberately thin —
just enough to back a chat UI's history.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

_SCHEMA = Path(__file__).resolve().parent / "schema.sql"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


@dataclass(slots=True)
class Message:
    id: str
    conversation_id: str
    role: str
    content: str
    citations: list[dict]
    created_at: str


@dataclass(slots=True)
class Conversation:
    id: str
    title: str | None
    created_at: str


class ConversationStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA.read_text())

    # -- conversations ------------------------------------------------------

    def create_conversation(self, title: str | None = None) -> Conversation:
        conv = Conversation(id=_new_id("conv"), title=title, created_at=_now())
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO conversations (id, title, created_at) VALUES (?,?,?)",
                (conv.id, conv.title, conv.created_at),
            )
        return conv

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id=?", (conversation_id,)
            ).fetchone()
        return Conversation(row["id"], row["title"], row["created_at"]) if row else None

    def list_conversations(self) -> list[Conversation]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM conversations ORDER BY created_at DESC"
            ).fetchall()
        return [Conversation(r["id"], r["title"], r["created_at"]) for r in rows]

    # -- messages -----------------------------------------------------------

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        citations: list[dict] | None = None,
    ) -> Message:
        msg = Message(
            id=_new_id("msg"),
            conversation_id=conversation_id,
            role=role,
            content=content,
            citations=citations or [],
            created_at=_now(),
        )
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO messages
                   (id, conversation_id, role, content, citations_json, created_at)
                   VALUES (?,?,?,?,?,?)""",
                (msg.id, conversation_id, role, content,
                 json.dumps(msg.citations), msg.created_at),
            )
        return msg

    def get_messages(self, conversation_id: str) -> list[Message]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id=? ORDER BY created_at",
                (conversation_id,),
            ).fetchall()
        return [
            Message(
                id=r["id"],
                conversation_id=r["conversation_id"],
                role=r["role"],
                content=r["content"],
                citations=json.loads(r["citations_json"]) if r["citations_json"] else [],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def history_for_llm(self, conversation_id: str) -> list[dict]:
        """Prior turns as OpenAI-style {role, content} dicts for prompt continuity."""
        return [{"role": m.role, "content": m.content} for m in self.get_messages(conversation_id)]
