"""Qdrant search index — dense (Voyage) + sparse (BM25) hybrid, metadata filters.

This store holds ONLY the derived index. One collection per chunk-config (the
name carries the config hash) so swept configs sit side by side. Each point keeps
a copy of chunk_text + context_blurb in its payload so a reranked top-K is a
single round trip; context expansion joins back to SQLite by chunk_id.
"""

from __future__ import annotations

import uuid

from qdrant_client import QdrantClient, models

from ..config import AppConfig
from ..models import Chunk, FilingMeta

# BM25 sparse vectors are computed locally (client-side); the server only stores
# them and applies IDF at query time. Lazily constructed (downloads a small
# tokenizer model on first use).
_bm25 = None


def _bm25_model():
    global _bm25
    if _bm25 is None:
        from fastembed import SparseTextEmbedding

        _bm25 = SparseTextEmbedding(model_name=_BM25_MODEL)
    return _bm25

# Stable namespace so a chunk_id always maps to the same Qdrant point id.
_NS = uuid.UUID("6f0d9c2e-7a1b-4c3d-8e5f-000000000001")

_DENSE = "dense"
_SPARSE = "sparse"
_BM25_MODEL = "Qdrant/bm25"
_UPSERT_BATCH = 128  # points per upsert request (keeps payloads well under timeout)


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NS, chunk_id))


class QdrantStore:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.qcfg = cfg.storage.qdrant
        self.collection = cfg.qdrant_collection
        self.dim = cfg.models.embedding.dim
        # Generous timeout: big filings upsert hundreds of points (dense+sparse+
        # full-text payload) and the default ~5s read timeout can trip.
        self.client = QdrantClient(url=self.qcfg.url, timeout=120)

    def ensure_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    _DENSE: models.VectorParams(
                        size=self.dim,
                        distance=models.Distance[self.qcfg.distance.upper()],
                    )
                },
                sparse_vectors_config={
                    _SPARSE: models.SparseVectorParams(
                        modifier=models.Modifier.IDF  # server applies IDF at query time
                    )
                },
            )
        self.ensure_payload_indexes()

    def ensure_payload_indexes(self) -> None:
        for field in self.qcfg.payload_indexes:
            try:
                self.client.create_payload_index(
                    self.collection, field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except Exception:
                pass  # already exists

    def _payload(self, meta: FilingMeta, chunk: Chunk) -> dict:
        return {
            "chunk_id": chunk.chunk_id,
            "filing_id": chunk.filing_id,
            "ticker": meta.ticker,
            "company": meta.company,
            "form_type": meta.form_type,
            "filing_date": meta.filing_date,
            "report_period": meta.report_period,
            "quarter": meta.quarter,
            "section": chunk.section,
            "page": chunk.page,
            "chunk_index": chunk.chunk_index,
            "is_table": chunk.is_table,
            "prev_chunk_id": chunk.prev_chunk_id,
            "next_chunk_id": chunk.next_chunk_id,
            "char_start": chunk.char_start,
            "char_end": chunk.char_end,
            "context_blurb": chunk.context_blurb,
            "chunk_text": chunk.chunk_text,
        }

    def upsert_filing(
        self, meta: FilingMeta, chunks: list[Chunk], vectors: dict[str, list[float]]
    ) -> int:
        usable = [c for c in chunks if vectors.get(c.chunk_id) is not None]
        if not usable:
            return 0

        sparse_by_id: dict[str, models.SparseVector] = {}
        if self.qcfg.sparse_bm25:
            embs = _bm25_model().embed([c.chunk_text for c in usable])
            for c, emb in zip(usable, embs):
                sparse_by_id[c.chunk_id] = models.SparseVector(
                    indices=emb.indices.tolist(), values=emb.values.tolist()
                )

        points: list[models.PointStruct] = []
        for c in usable:
            named: dict[str, object] = {_DENSE: vectors[c.chunk_id]}
            if c.chunk_id in sparse_by_id:
                named[_SPARSE] = sparse_by_id[c.chunk_id]
            points.append(
                models.PointStruct(
                    id=point_id(c.chunk_id),
                    vector=named,
                    payload=self._payload(meta, c),
                )
            )
        # Upsert in sub-batches so a large filing never sends one oversized request.
        for i in range(0, len(points), _UPSERT_BATCH):
            self.client.upsert(self.collection, points=points[i : i + _UPSERT_BATCH], wait=True)
        return len(points)

    def info(self) -> dict:
        if not self.client.collection_exists(self.collection):
            return {"exists": False, "collection": self.collection}
        c = self.client.get_collection(self.collection)
        return {
            "exists": True,
            "collection": self.collection,
            "points": c.points_count,
            "status": str(c.status),
        }
