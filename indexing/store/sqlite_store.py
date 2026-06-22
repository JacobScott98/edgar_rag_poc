"""Canonical SQLite store + contextualization/embedding caches.

This is the source of truth. Stages read their inputs from here (not memory), so
the pipeline is resumable: a crash mid-embed restarts by querying which chunks
still lack vectors. Qdrant holds only the derived search index.
"""

from __future__ import annotations

import array
import sqlite3
from pathlib import Path

from ..models import Chunk, FilingMeta, ParsedFiling

_SCHEMA = Path(__file__).resolve().parent.parent / "schema.sql"


def _vec_to_blob(vec: list[float]) -> bytes:
    return array.array("f", vec).tobytes()


def _blob_to_vec(blob: bytes) -> list[float]:
    a = array.array("f")
    a.frombytes(blob)
    return list(a)


class SqliteStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA busy_timeout = 30000")  # wait out concurrent writers
        self.init_schema()

    def init_schema(self) -> None:
        self.conn.executescript(_SCHEMA.read_text())
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # -- documents ----------------------------------------------------------

    def upsert_document(self, parsed: ParsedFiling) -> None:
        m = parsed.meta
        self.conn.execute(
            """
            INSERT INTO documents (filing_id, ticker, company, form_type, filing_date,
                report_period, quarter, cik, url, source_path, content_sha, cleaned_body)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(filing_id) DO UPDATE SET
                ticker=excluded.ticker, company=excluded.company, form_type=excluded.form_type,
                filing_date=excluded.filing_date, report_period=excluded.report_period,
                quarter=excluded.quarter, cik=excluded.cik, url=excluded.url,
                source_path=excluded.source_path, content_sha=excluded.content_sha,
                cleaned_body=excluded.cleaned_body
            """,
            (m.filing_id, m.ticker, m.company, m.form_type, m.filing_date, m.report_period,
             m.quarter, m.cik, m.url, m.source_path, parsed.content_sha, parsed.body),
        )
        self.conn.commit()

    def document_sha(self, filing_id: str) -> str | None:
        row = self.conn.execute(
            "SELECT content_sha FROM documents WHERE filing_id=?", (filing_id,)
        ).fetchone()
        return row["content_sha"] if row else None

    def get_meta(self, filing_id: str) -> FilingMeta | None:
        row = self.conn.execute(
            "SELECT * FROM documents WHERE filing_id=?", (filing_id,)
        ).fetchone()
        if not row:
            return None
        return FilingMeta(
            filing_id=row["filing_id"], ticker=row["ticker"], company=row["company"],
            form_type=row["form_type"], filing_date=row["filing_date"],
            report_period=row["report_period"], quarter=row["quarter"], cik=row["cik"],
            url=row["url"], source_path=row["source_path"],
        )

    # -- chunks -------------------------------------------------------------

    def replace_chunks(self, filing_id: str, chunks: list[Chunk]) -> None:
        """Replace all chunks for a filing (the active chunk config wins)."""
        with self.conn:
            self.conn.execute("DELETE FROM chunks WHERE filing_id=?", (filing_id,))
            self.conn.executemany(
                """
                INSERT INTO chunks (chunk_id, filing_id, chunk_index, section, page,
                    char_start, char_end, chunk_text, context_blurb, is_table, token_count,
                    prev_chunk_id, next_chunk_id, content_hash, chunk_config)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                [
                    (c.chunk_id, c.filing_id, c.chunk_index, c.section, c.page,
                     c.char_start, c.char_end, c.chunk_text, c.context_blurb,
                     int(c.is_table), c.token_count, c.prev_chunk_id, c.next_chunk_id,
                     c.content_hash, c.chunk_config)
                    for c in chunks
                ],
            )

    def _row_to_chunk(self, row: sqlite3.Row) -> Chunk:
        c = Chunk(
            filing_id=row["filing_id"], chunk_index=row["chunk_index"],
            chunk_text=row["chunk_text"], char_start=row["char_start"],
            char_end=row["char_end"], token_count=row["token_count"],
            section=row["section"], page=row["page"], is_table=bool(row["is_table"]),
            chunk_config=row["chunk_config"], context_blurb=row["context_blurb"],
            prev_chunk_id=row["prev_chunk_id"], next_chunk_id=row["next_chunk_id"],
        )
        c._content_hash = row["content_hash"]
        return c

    def chunks_for_filing(self, filing_id: str) -> list[Chunk]:
        rows = self.conn.execute(
            "SELECT * FROM chunks WHERE filing_id=? ORDER BY chunk_index", (filing_id,)
        ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        row = self.conn.execute(
            "SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,)
        ).fetchone()
        return self._row_to_chunk(row) if row else None

    def set_blurb(self, chunk_id: str, blurb: str) -> None:
        self.conn.execute(
            "UPDATE chunks SET context_blurb=? WHERE chunk_id=?", (blurb, chunk_id)
        )

    def all_filing_ids(self) -> list[str]:
        return [r["filing_id"] for r in
                self.conn.execute("SELECT filing_id FROM documents ORDER BY filing_id")]

    # -- contextualization cache -------------------------------------------

    def get_cached_blurb(self, content_hash: str, scope: str, model: str) -> str | None:
        row = self.conn.execute(
            "SELECT blurb FROM context_cache WHERE content_hash=? AND scope=? AND model=?",
            (content_hash, scope, model),
        ).fetchone()
        return row["blurb"] if row else None

    def put_cached_blurb(self, content_hash: str, scope: str, model: str, blurb: str) -> None:
        self.conn.execute(
            """INSERT INTO context_cache (content_hash, scope, model, blurb)
               VALUES (?,?,?,?)
               ON CONFLICT(content_hash, scope, model) DO UPDATE SET blurb=excluded.blurb""",
            (content_hash, scope, model, blurb),
        )

    # -- embedding cache ----------------------------------------------------

    def get_cached_vector(self, content_hash: str, model: str, dim: int) -> list[float] | None:
        row = self.conn.execute(
            "SELECT vector FROM chunk_vectors WHERE content_hash=? AND model=? AND dim=?",
            (content_hash, model, dim),
        ).fetchone()
        return _blob_to_vec(row["vector"]) if row else None

    def put_cached_vector(self, content_hash: str, model: str, dim: int, vec: list[float]) -> None:
        self.conn.execute(
            """INSERT INTO chunk_vectors (content_hash, model, dim, vector)
               VALUES (?,?,?,?)
               ON CONFLICT(content_hash, model, dim) DO UPDATE SET vector=excluded.vector""",
            (content_hash, model, dim, _vec_to_blob(vec)),
        )

    def commit(self) -> None:
        self.conn.commit()

    # -- stats --------------------------------------------------------------

    def counts(self) -> dict[str, int]:
        q = self.conn.execute
        return {
            "documents": q("SELECT COUNT(*) n FROM documents").fetchone()["n"],
            "chunks": q("SELECT COUNT(*) n FROM chunks").fetchone()["n"],
            "chunks_with_blurb": q(
                "SELECT COUNT(*) n FROM chunks WHERE context_blurb IS NOT NULL").fetchone()["n"],
            "context_cache": q("SELECT COUNT(*) n FROM context_cache").fetchone()["n"],
            "vector_cache": q("SELECT COUNT(*) n FROM chunk_vectors").fetchone()["n"],
        }
