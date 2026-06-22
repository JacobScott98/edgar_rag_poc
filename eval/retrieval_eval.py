"""Retrieval eval harness (final_design.md §5.1).

Runs the gold set through a retriever (the real backend by default; see
eval.retriever) and reports recall@10 / nDCG@10 / MRR, overall and per question
type, plus an expansion-aware recall@10 (gold ∩ the ±N-neighbour set).

We score at k=10 only: the answer LLM is fed the full top_k (=10) context
(rag._assemble numbers every hit), so recall@10 is the cutoff that matches what
the app actually sees. recall@5 would also unfairly penalise the multi-company
fanout, which splits the top_k budget per ticker and pushes each company's
chunks past rank 5.

One *iteration* == one run of one config. Each iteration writes:
  eval/results/<run_id>/config.yaml     verbatim snapshot of the config used
  eval/results/<run_id>/metrics.csv     per-group metrics
  eval/results/<run_id>/per_question.csv per-question diagnostics
and appends one row (serialized retrieval config + headline metrics) to
  eval/results/leaderboard.csv          so sweeps compare apples-to-apples.

Run:
  python -m eval.retrieval_eval --run-id smoke --mock      # plumbing/math, no network
  python -m eval.retrieval_eval --run-id baseline          # real retriever
Sweep a knob by editing config.yaml (or EVAL_RETRIEVER) and re-running with a new
--run-id; rows accumulate in leaderboard.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

from indexing.config import DEFAULT_CONFIG_PATH, load_config
from indexing.store.sqlite_store import SqliteStore
from eval import metrics as M
from eval import relevance as R
from eval.retriever import load_retriever


# thematic-sector questions name a sector, not tickers: their gold is a small
# sample of the many chunks that legitimately answer them, so recall@k structurally
# understates retrieval. They are scored by the app-level eval (answer quality),
# not here.
RETRIEVAL_EXCLUDE_TYPES = {"thematic-sector"}


def _load_gold(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("question_type") not in RETRIEVAL_EXCLUDE_TYPES]
    if not rows:
        raise SystemExit(f"no gold questions in {path}")
    return rows


def _filing_ids(row: dict) -> set[str]:
    """Distinct gold filings a question depends on (from the gold array)."""
    return {g["filing_id"] for g in row.get("gold", []) if g.get("filing_id")}


def _filter_subset(rows: list[dict], subset_path: Path) -> list[dict]:
    """Keep only questions whose gold filings are ALL inside the subset — a question
    whose gold lives partly outside can never reach full recall on a subset index."""
    subset = {ln.strip() for ln in subset_path.read_text().splitlines() if ln.strip()}
    kept = [r for r in rows if _filing_ids(r) and _filing_ids(r) <= subset]
    if not kept:
        raise SystemExit(f"no gold questions survive subset {subset_path}")
    return kept


def _load_offsets(cfg) -> R.Offsets:
    """chunk_id -> (filing_id, char_start, char_end) for the CURRENT chunking, read
    once from SQLite (thread-safe to share read-only across the scoring threads)."""
    store = SqliteStore(cfg.storage.sqlite.path)
    rows = store.conn.execute(
        "SELECT chunk_id, filing_id, char_start, char_end FROM chunks"
    ).fetchall()
    store.close()
    return {r["chunk_id"]: (r["filing_id"], r["char_start"], r["char_end"]) for r in rows}


def _metric_keys(ks: list[int]) -> list[str]:
    """Ordered metric columns: recall@k/ndcg@k per k, then the k-independent ones.

    MRR is not truncated to k, and the expanded set isn't a ranking, so both are
    reported once rather than per-k.
    """
    keys: list[str] = []
    for k in ks:
        keys += [f"recall@{k}", f"ndcg@{k}"]
    keys += ["mrr", "recall_expanded"]
    return keys


def _score_row(out_ids: list[str], expanded: set[str], gold: set[str], ks: list[int]) -> dict:
    s: dict = {}
    for k in ks:
        s[f"recall@{k}"] = M.recall_at_k(out_ids, gold, k)
        s[f"ndcg@{k}"] = M.ndcg_at_k(out_ids, gold, k)
    s["mrr"] = M.mrr(out_ids, gold)  # k-independent (first gold hit)
    s["recall_expanded"] = len(expanded & gold) / len(gold) if gold else 0.0
    # first gold rank (1-based) for diagnostics; 0 == not found
    s["_first_gold_rank"] = next((i + 1 for i, c in enumerate(out_ids) if c in gold), 0)
    return s


_TRANSIENT = ("rate limit", "tpm", "rpm", "429", "timeout", "temporarily", "overloaded")


def _is_transient(e: Exception) -> bool:
    msg = str(e).lower()
    return any(t in msg for t in _TRANSIENT)


def _retrieve_with_retry(retriever, question: str, attempts: int = 6):
    """Backend rerank/embed calls can hit Voyage TPM limits under load; back off
    and retry transient errors so a busy minute doesn't score a question zero."""
    for i in range(attempts):
        try:
            return retriever.retrieve(question)
        except Exception as e:  # noqa: BLE001
            if not _is_transient(e) or i == attempts - 1:
                raise
            time.sleep(min(45.0, 2.0 ** i + random.uniform(0, 2)))  # jittered backoff


def _flat_retrieval_cfg(cfg) -> dict:
    r = cfg.retrieval
    return {
        "ret_enabled": r.enabled, "prefetch": r.prefetch, "fusion": r.fusion,
        "top_k": r.top_k, "rerank_enabled": r.rerank.enabled,
        "rerank_model": r.rerank.model, "rerank_top_n_in": r.rerank.top_n_in,
        "expansion_mode": r.expansion.mode, "expansion_neighbors": r.expansion.neighbors,
        "metadata_prefilter": r.metadata_prefilter,
        "embedding_model": cfg.models.embedding.model,
        "embedding_dim": cfg.models.embedding.dim,
        "chunk_config": cfg.chunking.config_hash(),
        "collection": cfg.qdrant_collection,
    }


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Retrieval eval: recall@k / nDCG@k / MRR.")
    ap.add_argument("--run-id", required=True, help="iteration name (-> eval/results/<run-id>/)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--gold", default="eval/data/gold_set.jsonl")
    ap.add_argument("--out-dir", default="eval/results")
    ap.add_argument("--k", default="10",
                    help="comma-separated cutoffs to score (default '10' — matches the "
                         "top_k context fed to the answer LLM)")
    ap.add_argument("--mock", action="store_true", help="use the in-process MockRetriever")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N questions")
    ap.add_argument("--concurrency", type=int, default=3,
                    help="parallel queries; keep low to respect Voyage rerank TPM limits")
    ap.add_argument("--relevance", choices=["exact", "overlap"], default="overlap",
                    help="exact = gold chunk_id membership (chunking-fixed); overlap = "
                         "gold char-span overlap (robust to re-chunking; needs --gold-spans)")
    ap.add_argument("--gold-spans", default="eval/data/gold_spans.json",
                    help="span snapshot from eval.snapshot_gold_spans (overlap relevance)")
    ap.add_argument("--gold-subset", default="",
                    help="file of filing_ids; keep only questions whose gold is all in-subset")
    ap.add_argument("--min-overlap", type=float, default=0.5,
                    help="min overlap fraction (of shorter span) to count a chunk relevant")
    ap.add_argument("--notes", default="", help="free-text note recorded in the leaderboard row")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ks = [int(x) for x in args.k.split(",") if x.strip()]
    if not ks:
        raise SystemExit("--k must list at least one cutoff, e.g. '5,10'")
    gold_rows = _load_gold(Path(args.gold))
    if args.gold_subset:
        gold_rows = _filter_subset(gold_rows, Path(args.gold_subset))
    if args.limit:
        gold_rows = gold_rows[: args.limit]

    # overlap relevance needs the span snapshot + current chunk offsets; mock has no
    # real offsets, so it always falls back to exact chunk_id membership.
    use_overlap = args.relevance == "overlap" and not args.mock
    gold_spans: dict = {}
    offsets: R.Offsets = {}
    if use_overlap:
        gold_spans = json.loads(Path(args.gold_spans).read_text())
        offsets = _load_offsets(cfg)

    gold_by_q = {r["question"]: r["gold_chunk_ids"] for r in gold_rows}
    retriever = load_retriever(cfg, mock=args.mock, gold_by_question=gold_by_q)

    print(f"scoring {len(gold_rows)} questions "
          f"({'mock' if args.mock else 'backend'}) @k={ks} relevance={args.relevance} ...")

    def _prep(row: dict, out) -> tuple[list, set, set]:
        """(ranked, expanded, gold) for scoring, in whichever relevance space."""
        if use_overlap:
            spans = gold_spans.get(row["id"], [])
            gold = {f"s{i}" for i in range(len(spans))}
            if out is None:
                return [], set(), gold
            ranked, gold = R.map_ranked_to_spans(
                out.ranked_chunk_ids, spans, offsets, args.min_overlap)
            expanded = R.expanded_span_hits(
                out.expanded_chunk_ids, spans, offsets, args.min_overlap)
            return ranked, expanded, gold
        gold = set(row["gold_chunk_ids"])
        if out is None:
            return [], set(), gold
        return list(out.ranked_chunk_ids), set(out.expanded_chunk_ids), gold

    def work(row: dict) -> dict:
        try:
            out = _retrieve_with_retry(retriever, row["question"])
            err = None
        except Exception as e:  # noqa: BLE001 — a failed query scores zero, run continues
            out = None
            err = str(e)
            print(f"  ! {row['id']} failed: {e}")
        ranked, expanded, gold = _prep(row, out)
        s = _score_row(ranked, expanded, gold, ks)
        return {"id": row["id"], "type": row["question_type"], "n_gold": len(gold),
                "error": err, **s}

    # MockRetriever is instant; the backend is network-bound and sync -> threads.
    if args.mock:
        per_q = [work(r) for r in gold_rows]
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            per_q = list(ex.map(work, gold_rows))

    metric_keys = _metric_keys(ks)

    def aggregate(rows: list[dict]) -> dict:
        if not rows:
            return {m: 0.0 for m in metric_keys} | {"n": 0}
        return {m: mean(r[m] for r in rows) for m in metric_keys} | {"n": len(rows)}

    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in per_q:
        by_type[r["type"]].append(r)
    overall = aggregate(per_q)
    groups = {"overall": overall} | {t: aggregate(by_type[t]) for t in sorted(by_type)}

    # -- write iteration artifacts --
    run_dir = Path(args.out_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.config, run_dir / "config.yaml")  # serialized config snapshot

    with (run_dir / "metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "n", *metric_keys])
        for name, g in groups.items():
            w.writerow([name, g["n"], *(f"{g[m]:.4f}" for m in metric_keys)])

    with (run_dir / "per_question.csv").open("w", newline="") as f:
        cols = ["id", "type", "n_gold", "_first_gold_rank", *metric_keys, "error"]
        w = csv.writer(f)
        w.writerow(cols)
        for r in per_q:
            w.writerow([r.get(c, "") for c in cols])

    # -- append leaderboard row (config + headline metrics, one line per iteration) --
    created = datetime.now(timezone.utc).isoformat()
    lb_row = {
        "run_id": args.run_id, "created_at": created, "mock": args.mock,
        "n_questions": overall["n"], "k": ",".join(map(str, ks)),
        **{m: round(overall[m], 4) for m in metric_keys},
        **_flat_retrieval_cfg(cfg),
        "relevance": "overlap" if use_overlap else "exact", "notes": args.notes,
    }
    lb_path = Path(args.out_dir) / "leaderboard.csv"
    lb_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not lb_path.exists()
    with lb_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lb_row))
        if write_header:
            w.writeheader()
        w.writerow(lb_row)

    # -- console summary --
    print(f"\n=== {args.run_id} ({'mock' if args.mock else 'backend'}) ===")
    hdr = f"{'group':14s} {'n':>4s}  " + "  ".join(f"{m:>16s}" for m in metric_keys)
    print(hdr)
    for name, g in groups.items():
        print(f"{name:14s} {g['n']:>4d}  " + "  ".join(f"{g[m]:>16.4f}" for m in metric_keys))
    print(f"\nartifacts: {run_dir}/  (+ {lb_path})")


if __name__ == "__main__":
    main()
