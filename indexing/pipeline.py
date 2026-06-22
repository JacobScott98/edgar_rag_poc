"""Pipeline orchestration — wires the stages and keeps them resumable.

Each stage reads its inputs from SQLite, so stages can run independently and a
crash mid-run resumes via the content_hash caches. The CLI (cli.py) exposes both
per-stage commands and an end-to-end `run`.
"""

from __future__ import annotations

import glob
from pathlib import Path

from .chunk import chunk_segments
from .config import AppConfig
from .parse import parse_file
from .segment import segment
from .store import SqliteStore
from .store.qdrant_store import QdrantStore
from .tokenizer import Tokenizer


def corpus_files(cfg: AppConfig, glob_pat: str | None, limit: int | None) -> list[str]:
    pattern = str(Path(cfg.corpus.dir) / (glob_pat or cfg.corpus.glob))
    files = sorted(glob.glob(pattern))
    limit = limit if limit is not None else cfg.run.limit
    return files[:limit] if limit else files


class Pipeline:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.tok = Tokenizer(cfg.chunking.tokenizer)
        self.store = SqliteStore(cfg.storage.sqlite.path)

    # -- stage 1-3: parse -> segment -> chunk -> SQLite (no API cost) --------

    def ingest_file(self, path: str, force: bool = False) -> dict:
        parsed = parse_file(path)
        fid = parsed.meta.filing_id
        if not force and self.store.document_sha(fid) == parsed.content_sha:
            existing = self.store.chunks_for_filing(fid)
            if existing:
                return {"filing_id": fid, "chunks": len(existing), "skipped": True}
        self.store.upsert_document(parsed)
        segs, pages = segment(parsed.body, parsed.meta, self.cfg.chunking)
        chunks = chunk_segments(parsed.meta, segs, pages, self.cfg.chunking, self.tok)
        self.store.replace_chunks(fid, chunks)
        return {"filing_id": fid, "chunks": len(chunks), "sections": sum(1 for s in segs if s.section),
                "pages": bool(pages), "skipped": False}

    def ingest(self, files: list[str], force: bool = False) -> list[dict]:
        return [self.ingest_file(f, force=force) for f in files]

    # -- stage 4: contextualize (OpenRouter $) ------------------------------

    def contextualize(self, filing_ids: list[str]) -> dict:
        from .contextualize import Contextualizer

        ctx = Contextualizer(self.cfg, self.store)
        return ctx.run(filing_ids)

    # -- stage 5+9: embed (Voyage $) + Qdrant upsert (local) ----------------

    def index(self, filing_ids: list[str], recreate: bool = False) -> dict:
        from .embed import Embedder

        embedder = Embedder(self.cfg, self.store, self.tok)
        qdrant = QdrantStore(self.cfg)
        qdrant.ensure_collection(recreate=recreate)
        agg = {"chunks": 0, "embedded": 0, "cache_hits": 0, "upserted": 0}
        for fid in filing_ids:
            meta = self.store.get_meta(fid)
            chunks = self.store.chunks_for_filing(fid)
            res = embedder.embed_filing(chunks)
            n = qdrant.upsert_filing(meta, chunks, res["vectors"])
            agg["chunks"] += len(chunks)
            agg["embedded"] += res["api_calls"]
            agg["cache_hits"] += res["cache_hits"]
            agg["upserted"] += n
        return agg

    # -- end to end ---------------------------------------------------------

    def run(self, files: list[str], recreate: bool = False, force: bool = False) -> dict:
        ingested = self.ingest(files, force=force)
        fids = [r["filing_id"] for r in ingested]
        ctx = self.contextualize(fids)
        idx = self.index(fids, recreate=recreate)
        return {"files": len(files), "chunks": sum(r["chunks"] for r in ingested),
                "contextualize": ctx, "index": idx}
