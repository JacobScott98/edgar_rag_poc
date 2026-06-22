"""Single-variant experiment runner — one fully-specified config, end to end.

The autoresearch loop is adaptive (phase N+1 depends on phase N), so this is a
thin, idempotent orchestrator for ONE variant that I invoke between decisions,
not a batch script. It:

  1. (subset) symlinks the subset filings into a private corpus dir and rewrites
     the config's corpus.dir to it, so the existing CLIs process exactly those
     filings (glob can't select an arbitrary set).
  2. ingest --force        re-chunk (free; guarantees SQLite matches this config)
  3. cost guard            worst-case ctx+embed estimate for the subset; abort > budget
  4. contextualize         OpenRouter blurbs (cache makes unchanged work ~free)
  5. index --recreate      Voyage embed + Qdrant upsert into this config's collection
  6. retrieval_eval        recall@10/ndcg@10/mrr (overlap relevance) + leaderboard row
  7. append cost_log.csv

--stage eval skips 2-5 (reranker-only / RRF-only variants reuse an existing
collection). Re-chunking is free, so we always --force on build to avoid stale
SQLite chunks from a previous variant's chunk size.

Run:
  python -m eval.experiments.run_variant --config eval/experiments/configs/p1/chunk384.yaml \
      --run-id p1_chunk384 --subset eval/experiments/subset_filings.txt \
      --notes "phase1: 384 tok, default ctx/prompt"
  python -m eval.experiments.run_variant --config <cfg> --run-id <id> --stage eval --notes "..."
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

from indexing import cost
from indexing.config import load_config
from indexing.store.sqlite_store import SqliteStore

RESOLVED_DIR = Path("eval/experiments/configs/_resolved")
SUBSET_CORPUS_ROOT = Path("eval/experiments/_subset_corpus")
COST_LOG = Path("eval/experiments/cost_log.csv")


def _run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def _build_subset_corpus(base_corpus_dir: Path, fids: list[str], run_id: str) -> Path:
    d = SUBSET_CORPUS_ROOT / run_id
    if d.exists():
        for p in d.iterdir():
            p.unlink()
    d.mkdir(parents=True, exist_ok=True)
    missing = []
    for fid in fids:
        src = (base_corpus_dir / f"{fid}.txt").resolve()
        if not src.exists():
            missing.append(fid)
            continue
        (d / f"{fid}.txt").symlink_to(src)
    # the manifest is read for corpus metadata; symlink it too if present
    man = base_corpus_dir / "manifest.json"
    if man.exists():
        (d / "manifest.json").symlink_to(man.resolve())
    if missing:
        raise SystemExit(f"subset filings missing .txt under {base_corpus_dir}: {missing[:5]}")
    return d


def _effective_config(variant_path: Path, subset_dir: Path | None, run_id: str) -> Path:
    """Variant config, optionally with corpus.dir rewritten to the subset symlink dir."""
    if subset_dir is None:
        return variant_path
    raw = yaml.safe_load(variant_path.read_text())
    raw["corpus"]["dir"] = str(subset_dir)
    raw["corpus"]["manifest"] = str(subset_dir / "manifest.json")
    RESOLVED_DIR.mkdir(parents=True, exist_ok=True)
    out = RESOLVED_DIR / f"{run_id}.yaml"
    out.write_text(yaml.safe_dump(raw, sort_keys=False, width=100))
    return out


def _log_cost(run_id: str, est: dict, collection: str, notes: str) -> None:
    COST_LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not COST_LOG.exists()
    with COST_LOG.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run_id", "created_at", "n_chunks", "chunk_tokens",
                        "est_ctx_usd", "est_embed_usd", "est_total_usd", "collection", "notes"])
        w.writerow([run_id, datetime.now(timezone.utc).isoformat(),
                    est["n_chunks"], est["chunk_tokens"],
                    f"{est['ctx_cost']:.3f}", f"{est['embed_cost']:.3f}",
                    f"{est['total']:.3f}", collection, notes])


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Run one experiment variant end to end.")
    ap.add_argument("--config", required=True, help="variant config (full snapshot)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--notes", default="")
    ap.add_argument("--subset", default="", help="file of filing_ids; omit = full corpus")
    ap.add_argument("--stage", choices=["all", "eval"], default="all",
                    help="all = build+eval; eval = reuse existing collection (RRF/reranker sweeps)")
    ap.add_argument("--budget", type=float, default=15.0, help="hard $ cap (worst-case estimate)")
    ap.add_argument("--force-budget", action="store_true", help="run even if estimate exceeds budget")
    ap.add_argument("--gold-spans", default="eval/data/gold_spans.json")
    ap.add_argument("--concurrency", type=int, default=3)
    args = ap.parse_args()

    cfg = load_config(args.config)
    variant_path = Path(args.config)
    collection = cfg.qdrant_collection
    print(f"=== variant {args.run_id} -> {collection} (stage={args.stage}) ===")

    subset_dir = None
    subset_fids = None
    gold_subset_args: list[str] = []
    if args.subset:
        subset_fids = [l.strip() for l in Path(args.subset).read_text().splitlines() if l.strip()]
        subset_dir = _build_subset_corpus(Path(cfg.corpus.dir), subset_fids, args.run_id)
        gold_subset_args = ["--gold-subset", args.subset]
        print(f"subset: {len(subset_fids)} filings -> {subset_dir}")

    eff = _effective_config(variant_path, subset_dir, args.run_id)

    est = {"n_chunks": 0, "chunk_tokens": 0, "ctx_cost": 0.0, "embed_cost": 0.0, "total": 0.0}
    if args.stage == "all":
        _run([sys.executable, "-m", "indexing.cli", "ingest", "-c", str(eff), "--force"])

        store = SqliteStore(cfg.storage.sqlite.path)
        est = cost.estimate(store, subset_fids)
        store.close()
        print(f"cost estimate (worst case): ctx ${est['ctx_cost']:.2f} + embed "
              f"${est['embed_cost']:.2f} = ${est['total']:.2f} over {est['n_chunks']} chunks")
        if est["total"] > args.budget and not args.force_budget:
            raise SystemExit(f"estimate ${est['total']:.2f} > budget ${args.budget:.2f}; "
                             f"raise --budget or pass --force-budget")

        _run([sys.executable, "-m", "indexing.cli", "contextualize", "-c", str(eff)])
        _run([sys.executable, "-m", "indexing.cli", "index", "-c", str(eff), "--recreate"])

    _run([sys.executable, "-m", "eval.retrieval_eval", "--config", str(eff),
          "--run-id", args.run_id, "--notes", args.notes, "--relevance", "overlap",
          "--gold-spans", args.gold_spans, "--concurrency", str(args.concurrency),
          *gold_subset_args])

    _log_cost(args.run_id, est, collection, args.notes)
    print(f"\n=== {args.run_id} done. leaderboard: eval/results/leaderboard.csv ===")


if __name__ == "__main__":
    main()
