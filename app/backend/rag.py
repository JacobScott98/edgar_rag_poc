"""RAG retrieval — the single automatic (non-agentic) path.

    question
      → metadata pre-filter   (deterministic string matching, no LLM)
      → hybrid search         dense (Voyage) + sparse (BM25), Qdrant
      → fusion                RRF over the two lists (Qdrant native)
      → rerank                Voyage rerank-2.5 on the fused top-N → top-K
      → context expansion     ±N neighbour chunks (via Qdrant point ids)
      → assemble + cite       one citation-tagged block per kept chunk

All knobs come from `config.retrieval`. No LLM call happens here — the embedding,
sparse vector, filter, and rerank are deterministic/model-but-not-generative, so
the app's "exactly one LLM call per question" guarantee is preserved.

The Retriever is sync and reusable: the eval harness can call `.retrieve()`
directly; the async server wraps it in a thread (see `app.backend.chat`).
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import voyageai
from qdrant_client import QdrantClient, models

from indexing.config import AppConfig
from indexing.store.qdrant_store import _DENSE, _SPARSE, _bm25_model, point_id

# Cheap deterministic cues for the metadata pre-filter.
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
# A Q1–Q4 token adjacent to a 4-digit year, in either order. Pairing them
# positionally (rather than matching Q and year independently) avoids
# fabricating a quarter nobody asked about when a question names several periods.
_QY_RE = re.compile(
    r"Q([1-4])\D{0,5}((?:19|20)\d{2})|((?:19|20)\d{2})\D{0,5}Q([1-4])",
    re.IGNORECASE,
)
_TICKER_RE = re.compile(r"\b[A-Z]{1,5}\b")  # candidate uppercase tickers
# Company-name first words too generic to use as an alias (would match normal
# prose). These issuers are then only detected via their ticker symbol.
_GENERIC_NAME_WORDS = {
    "the", "bank", "general", "american", "united", "international", "advanced",
}


@dataclass(slots=True)
class Citation:
    tag: str  # e.g. "[AAPL 10-K FY2024 · Item 7 — MD&A · p.25]"
    filing_id: str
    ticker: str
    company: str | None
    form_type: str
    period: str | None
    section: str | None
    page: int | None
    chunk_id: str


@dataclass(slots=True)
class Hit:
    chunk_id: str
    score: float  # rerank relevance score if reranked, else fusion score
    text: str  # text used in the assembled context (expanded if enabled)
    payload: dict
    citation: Citation


@dataclass(slots=True)
class RetrievalResult:
    question: str
    context: str  # assembled, citation-tagged blocks, ready to drop into the prompt
    citations: list[Citation]
    hits: list[Hit]
    filter_applied: dict | None = field(default=None)  # what the pre-filter detected


def _fiscal(period: str | None, filing_date: str | None) -> str | None:
    """A compact period label for citations: 'FY2024' / 'Q3 2024' best-effort."""
    src = period or filing_date
    if not src:
        return None
    m = _YEAR_RE.search(src)
    return f"FY{m.group(0)}" if m else src


def _citation(payload: dict) -> Citation:
    ticker = payload.get("ticker") or "?"
    form = payload.get("form_type") or "?"
    period = _fiscal(payload.get("report_period"), payload.get("filing_date"))
    section = payload.get("section")
    page = payload.get("page")
    parts = [f"{ticker} {form}"]
    if period:
        parts.append(period)
    if section:
        parts.append(section)
    if page:
        parts.append(f"p.{page}")
    tag = "[" + " · ".join(parts) + "]"
    return Citation(
        tag=tag,
        filing_id=payload.get("filing_id", ""),
        ticker=ticker,
        company=payload.get("company"),
        form_type=form,
        period=payload.get("report_period"),
        section=section,
        page=page,
        chunk_id=payload.get("chunk_id", ""),
    )


def _detect_quarters(question: str) -> list[str]:
    """Every 'YYYYQn' a question mentions (e.g. 'Q1 2024 vs Q3 2024' -> both)."""
    found: set[str] = set()
    for m in _QY_RE.finditer(question):
        q, y = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
        found.add(f"{y}Q{q}")
    return sorted(found)


class Retriever:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.rcfg = cfg.retrieval
        self.ecfg = cfg.models.embedding
        self.collection = cfg.qdrant_collection
        self.client = QdrantClient(url=cfg.storage.qdrant.url, timeout=120)
        self._voyage = voyageai.Client(api_key=self.ecfg.api_key)
        self._tickers, self._company_aliases = self._load_aliases(cfg.storage.sqlite.path)

    # -- setup --------------------------------------------------------------

    def _load_aliases(self, sqlite_path) -> tuple[set[str], dict[str, str]]:
        """ticker set + {lowercased company word -> ticker} for the pre-filter.

        Read once at construction (single-threaded). Used only to confidently
        detect a company/ticker mention; never an LLM call.
        """
        tickers: set[str] = set()
        aliases: dict[str, str] = {}
        try:
            conn = sqlite3.connect(f"file:{Path(sqlite_path)}?mode=ro", uri=True)
            rows = conn.execute("SELECT DISTINCT ticker, company FROM documents").fetchall()
            conn.close()
        except sqlite3.Error:
            return tickers, aliases
        for ticker, company in rows:
            if not ticker:
                continue
            tickers.add(ticker.upper())
            if company:
                words = [w for w in re.split(r"[\s,.]+", company.strip()) if w]
                if words and words[0].lower() == "the":
                    words = words[1:]  # "The Coca-Cola Company" -> "Coca-Cola"
                if words:
                    word = words[0].lower()  # e.g. "apple", "coca-cola", "jpmorgan"
                    if len(word) >= 3 and word not in _GENERIC_NAME_WORDS:
                        aliases.setdefault(word, ticker.upper())
        return tickers, aliases

    # -- query encoders -----------------------------------------------------

    def _embed_query(self, text: str) -> list[float]:
        # input_type MUST be "query" here (the index-time Embedder hardcodes "document").
        resp = self._voyage.embed(
            [text], model=self.ecfg.model, input_type="query", output_dimension=self.ecfg.dim
        )
        return resp.embeddings[0]

    def _sparse_query(self, text: str) -> models.SparseVector:
        emb = next(iter(_bm25_model().embed([text])))
        return models.SparseVector(indices=emb.indices.tolist(), values=emb.values.tolist())

    # -- metadata pre-filter (deterministic) --------------------------------

    def _detect(self, question: str) -> tuple[list[str], list[models.FieldCondition], dict]:
        """Deterministic metadata detection (no LLM).

        Returns (tickers, base_conditions, detected):
          - tickers          each drives an *independent* filtered search, so a
                             multi-company question gets balanced per-company hits
                             rather than one pooled list dominated by one issuer.
          - base_conditions  applied to every search (currently just quarter,
                             OR'd over all detected quarters).
          - detected         human-readable summary of what fired.
        """
        if not self.rcfg.metadata_prefilter:
            return [], [], {}
        detected: dict = {}
        base: list[models.FieldCondition] = []

        # ticker: an uppercase token that's a known ticker, or a company-name word.
        hits: set[str] = set()
        for tok in _TICKER_RE.findall(question):
            if tok in self._tickers:
                hits.add(tok)
        low = question.lower()
        for word, ticker in self._company_aliases.items():
            if re.search(rf"\b{re.escape(word)}\b", low):
                hits.add(ticker)
        tickers = sorted(hits)
        if tickers:
            detected["ticker"] = tickers

        # quarter: OR over every "YYYYQn" the question mentions.
        quarters = _detect_quarters(question)
        if quarters:
            detected["quarter"] = quarters
            base.append(
                models.FieldCondition(key="quarter", match=models.MatchAny(any=quarters))
            )

        return tickers, base, detected

    # -- search -------------------------------------------------------------

    def _hybrid(self, question: str, qfilter: models.Filter | None) -> list[models.ScoredPoint]:
        dense = self._embed_query(question)
        sparse = self._sparse_query(question)
        prefetch = [
            models.Prefetch(query=dense, using=_DENSE, limit=self.rcfg.prefetch, filter=qfilter),
            models.Prefetch(query=sparse, using=_SPARSE, limit=self.rcfg.prefetch, filter=qfilter),
        ]
        fusion = (
            models.Fusion.DBSF if self.rcfg.fusion == "dbsf" else models.Fusion.RRF
        )
        res = self.client.query_points(
            collection_name=self.collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=fusion),
            limit=self.rcfg.rerank.top_n_in if self.rcfg.rerank.enabled else self.rcfg.top_k,
            with_payload=True,
        )
        return res.points

    def _rerank(self, question: str, points: list[models.ScoredPoint], k: int) -> list[Hit]:
        docs = [p.payload.get("chunk_text", "") for p in points]
        if self.rcfg.rerank.enabled and docs:
            r = self._voyage.rerank(
                question, docs, model=self.rcfg.rerank.model, top_k=k
            )
            order = [(res.index, res.relevance_score) for res in r.results]
        else:
            order = [(i, p.score) for i, p in enumerate(points[:k])]
        out: list[Hit] = []
        for idx, score in order:
            p = points[idx]
            payload = p.payload or {}
            out.append(
                Hit(
                    chunk_id=payload.get("chunk_id", ""),
                    score=float(score),
                    text=payload.get("chunk_text", ""),
                    payload=payload,
                    citation=_citation(payload),
                )
            )
        return out

    # -- context expansion --------------------------------------------------

    def _expand(self, hits: list[Hit]) -> None:
        """Widen each hit with ±N neighbour chunks (mode='neighbors').

        Neighbours are fetched from Qdrant by deterministic point id, so no SQLite
        round trip is needed. Mutates each Hit.text in place. 'page'/'document'
        modes are left as future work; 'none' is a no-op.
        """
        if self.rcfg.expansion.mode != "neighbors" or self.rcfg.expansion.neighbors <= 0:
            return
        n = self.rcfg.expansion.neighbors
        # Collect the neighbour chunk_ids we need.
        wanted: set[str] = set()
        for h in hits:
            wanted.update(self._neighbor_ids(h.payload, n))
        wanted -= {h.chunk_id for h in hits}
        if not wanted:
            return
        recs = self.client.retrieve(
            self.collection, ids=[point_id(c) for c in wanted], with_payload=True
        )
        by_id = {r.payload["chunk_id"]: r.payload.get("chunk_text", "") for r in recs if r.payload}
        for h in hits:
            ids = self._neighbor_ids(h.payload, n)
            ordered = [c for c in ids if c == h.chunk_id or c in by_id]
            texts = [h.text if c == h.chunk_id else by_id.get(c, "") for c in ordered]
            h.text = "\n".join(t for t in texts if t)

    @staticmethod
    def _neighbor_ids(payload: dict, n: int) -> list[str]:
        """chunk_ids for [prev*n, self, next*n] using filing_id:index arithmetic."""
        filing_id = payload.get("filing_id", "")
        idx = payload.get("chunk_index")
        if idx is None or not filing_id:
            return [payload.get("chunk_id", "")]
        lo, hi = max(0, idx - n), idx + n
        return [f"{filing_id}:{i}" for i in range(lo, hi + 1)]

    # -- assembly -----------------------------------------------------------

    def _assemble(self, hits: list[Hit]) -> str:
        # Number each source so the answer LLM can cite it as [1], [2], … — a
        # stable handle the frontend resolves back to this exact chunk. The
        # descriptive tag is kept as a human-readable label.
        blocks = []
        for i, h in enumerate(hits, start=1):
            blocks.append(f"Source [{i}] — {h.citation.tag}\n{h.text.strip()}")
        return "\n\n".join(blocks)

    # -- public entry point -------------------------------------------------

    def _search(
        self, question: str, tickers: list[str], base: list[models.FieldCondition]
    ) -> list[Hit]:
        """Hybrid+rerank search, fanning out to one independent query per ticker.

        With >1 ticker the top_k budget is split evenly so each company gets a
        fair share of the assembled context (a single pooled MatchAny query would
        let the higher-scoring issuer crowd the other out). 1 ticker is identical
        to the old single-query path; 0 tickers is a single (optionally base-
        filtered) search.
        """
        if tickers:
            per_k = max(1, self.rcfg.top_k // len(tickers))
            out: list[Hit] = []
            for t in tickers:
                qfilter = models.Filter(
                    must=[
                        *base,
                        models.FieldCondition(key="ticker", match=models.MatchValue(value=t)),
                    ]
                )
                out.extend(self._rerank(question, self._hybrid(question, qfilter), per_k))
            return out
        qfilter = models.Filter(must=base) if base else None
        return self._rerank(question, self._hybrid(question, qfilter), self.rcfg.top_k)

    def retrieve(self, question: str) -> RetrievalResult:
        tickers, base, detected = self._detect(question)
        hits = self._search(question, tickers, base)
        # If a confident filter wiped out all candidates, retry unfiltered so the
        # user still gets an answer rather than an empty context.
        if not hits and (tickers or base):
            hits = self._search(question, [], [])
            detected = None
        self._expand(hits)
        context = self._assemble(hits)
        return RetrievalResult(
            question=question,
            context=context,
            citations=[h.citation for h in hits],
            hits=hits,
            filter_applied=detected,
        )
