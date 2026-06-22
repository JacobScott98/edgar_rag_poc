"""Snapshot gold chunk_ids -> char spans from the CURRENT baseline index.

The gold set labels questions with positional chunk_ids (`filing_id:index`).
Those ids point at *different text* the moment we re-chunk with a new chunk_tokens,
so they cannot be used to compare chunking variants. The durable ground truth is
the character span the answer lives in. This script resolves each gold chunk_id to
its `(filing_id, char_start, char_end)` via SQLite and writes them to
`eval/data/gold_spans.json`, which the retrieval eval then scores by offset overlap
(see eval/relevance.py).

MUST run while the baseline (current chunk config) index is still intact — i.e.
before any `ingest --force`. A missing gold chunk_id is a hard error: it means the
SQLite chunks no longer match the gold set and the snapshot would be wrong.

Run:
  python -m eval.snapshot_gold_spans
  python -m eval.snapshot_gold_spans --gold eval/data/gold_set.jsonl --out eval/data/gold_spans.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from indexing.config import DEFAULT_CONFIG_PATH, load_config
from indexing.store.sqlite_store import SqliteStore


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Snapshot gold chunk_ids -> char spans.")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--gold", default="eval/data/gold_set.jsonl")
    ap.add_argument("--out", default="eval/data/gold_spans.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    store = SqliteStore(cfg.storage.sqlite.path)

    gold_rows = [
        json.loads(line)
        for line in Path(args.gold).read_text().splitlines()
        if line.strip()
    ]

    # Each question maps to a list of [filing_id, char_start, char_end] gold spans.
    # Multi-gold questions (cross-company / cross-period / multi-year) span DIFFERENT
    # filings, so the filing_id is per-span, not per-question.
    out: dict[str, list] = {}
    missing: list[str] = []
    total_spans = 0
    for row in gold_rows:
        qid = row["id"]
        spans: list[list] = []
        for cid in row["gold_chunk_ids"]:
            chunk = store.get_chunk(cid)
            if chunk is None:
                missing.append(f"{qid}:{cid}")
                continue
            spans.append([chunk.filing_id, chunk.char_start, chunk.char_end])
            total_spans += 1
        out[qid] = spans

    store.close()

    if missing:
        raise SystemExit(
            f"{len(missing)} gold chunk_ids not found in SQLite — the index is stale, "
            f"snapshot would be wrong. Re-run BEFORE any re-chunk. First few: {missing[:5]}"
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=0))
    print(f"wrote {len(out)} questions, {total_spans} gold spans -> {args.out}")


if __name__ == "__main__":
    main()
