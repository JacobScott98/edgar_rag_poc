"""Rough API-cost estimate for the indexing pipeline.

Shared by `indexing.cli stats` (full corpus) and the experiment runner
(`eval.experiments.run_variant`, scoped to the subset filings, as a worst-case
budget guard). The numbers are deliberately upper bounds — they assume every
chunk needs a fresh contextualize + embed, ignoring cache hits — so a run that
passes the guard can only come in cheaper.

Ballpark $/Mtok: contextualizer in $0.10 / out $0.40 (Flash-Lite class), embed
$0.06 (Voyage). Per-chunk overheads (prompt scaffold ~220 in / ~80 out tokens,
~16 query tokens for embed) mirror the original cli.stats estimate.
"""

from __future__ import annotations

CTX_IN_PER_CHUNK = 220
CTX_OUT_PER_CHUNK = 80
EMBED_OVERHEAD_PER_CHUNK = 16
CTX_IN_RATE = 0.10
CTX_OUT_RATE = 0.40
EMBED_RATE = 0.06


def estimate(store, filing_ids: list[str] | None = None) -> dict:
    """Worst-case contextualize/embed cost for the chunks currently in SQLite.

    filing_ids restricts the estimate to those filings (e.g. a subset sweep);
    None = whole corpus.
    """
    if filing_ids:
        qmarks = ",".join("?" * len(filing_ids))
        rows = store.conn.execute(
            f"SELECT token_count FROM chunks WHERE filing_id IN ({qmarks})",
            tuple(filing_ids),
        ).fetchall()
    else:
        rows = store.conn.execute("SELECT token_count FROM chunks").fetchall()

    n = len(rows)
    chunk_tok = sum(r["token_count"] for r in rows)
    ctx_in = chunk_tok + n * CTX_IN_PER_CHUNK
    ctx_out = n * CTX_OUT_PER_CHUNK
    ctx_cost = ctx_in / 1e6 * CTX_IN_RATE + ctx_out / 1e6 * CTX_OUT_RATE
    embed_cost = (chunk_tok + n * EMBED_OVERHEAD_PER_CHUNK) / 1e6 * EMBED_RATE
    return {
        "n_chunks": n,
        "chunk_tokens": chunk_tok,
        "ctx_cost": ctx_cost,
        "embed_cost": embed_cost,
        "total": ctx_cost + embed_cost,
    }
