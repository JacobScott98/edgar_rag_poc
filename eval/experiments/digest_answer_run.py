"""'Look at the data' surface for one answer-eval run (the Karpathy step).

Reads eval/results/<run-id>/{metrics.csv,per_question.csv} and prints:
  * per-question-type metric breakdown (which type is dragging the score)
  * the N worst questions by correctness then groundedness, with the judge rationale
  * any error rows (generation/judge failures) separately
  * --vs <other-run>: per-question regressions between two variants on the same metric

    python -m eval.experiments.digest_answer_run --run-id a1_v2_deepseekv4pro_t01
    python -m eval.experiments.digest_answer_run --run-id a1_v2_... --vs a1_v1_... --metric correctness
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

RESULTS = Path("eval/results")
ANSWER_KEYS = ["correctness", "groundedness", "completeness", "pass_rate"]


def _per_q(run_id: str) -> list[dict]:
    p = RESULTS / run_id / "per_question.csv"
    if not p.exists():
        raise SystemExit(f"no per_question.csv for {run_id} ({p})")
    return list(csv.DictReader(p.open()))


def _f(row: dict, k: str) -> float | None:
    v = row.get(k, "")
    if v in ("", "None", None):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def _print_metrics(run_id: str) -> None:
    p = RESULTS / run_id / "metrics.csv"
    if not p.exists():
        return
    print(f"=== {run_id}: per-type metrics ===")
    rows = list(csv.DictReader(p.open()))
    cols = ["group", "n", "n_judged", *ANSWER_KEYS, "cite_f1", "cite_support_rate", "dangling"]
    print("  ".join(f"{c:>16s}" if i else f"{c:18s}" for i, c in enumerate(cols)))
    for r in rows:
        print("  ".join(
            (f"{r.get(c,''):18s}" if i == 0 else f"{r.get(c,''):>16s}")
            for i, c in enumerate(cols)))


def _worst(run_id: str, n: int, metric: str) -> None:
    rows = _per_q(run_id)
    graded = [r for r in rows if _f(r, metric) is not None]
    graded.sort(key=lambda r: (_f(r, metric), _f(r, "groundedness") or 0))
    print(f"\n=== {run_id}: {n} worst by {metric} (then groundedness) ===")
    for r in graded[:n]:
        cg = "  ".join(f"{k[:4]}={r.get(k,'')}" for k in (metric, "groundedness", "cite_f1", "dangling"))
        rationale = (r.get("rationale") or "").strip().replace("\n", " ")
        print(f"\n[{r['id']} · {r['type']}] {cg}")
        print(f"  {rationale[:600]}")
    errs = [r for r in rows if (r.get("error") or "").strip()]
    if errs:
        print(f"\n=== {run_id}: {len(errs)} error row(s) ===")
        for r in errs:
            print(f"  [{r['id']} · {r['type']}] {r['error']}")


def _diff(run_id: str, other: str, metric: str) -> None:
    a = {r["id"]: r for r in _per_q(run_id)}
    b = {r["id"]: r for r in _per_q(other)}
    rows = []
    for qid in sorted(set(a) & set(b)):
        va, vb = _f(a[qid], metric), _f(b[qid], metric)
        if va is None or vb is None:
            continue
        rows.append((qid, a[qid]["type"], vb, va, va - vb))
    rows.sort(key=lambda x: x[4])  # most negative (regression) first
    print(f"\n=== {metric} change: {other} (base) -> {run_id} ===")
    print(f"{'id':22s} {'type':18s} {'base':>6s} {'new':>6s} {'delta':>7s}")
    for qid, typ, vb, va, d in rows:
        if d != 0:
            print(f"{qid:22s} {typ:18s} {vb:>6.2f} {va:>6.2f} {d:>+7.2f}")
    mean_b = sum(r[2] for r in rows) / len(rows) if rows else 0
    mean_a = sum(r[3] for r in rows) / len(rows) if rows else 0
    print(f"{'MEAN':22s} {'':18s} {mean_b:>6.3f} {mean_a:>6.3f} {mean_a-mean_b:>+7.3f}  (n={len(rows)})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Digest an answer-eval run for the iterate step.")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--worst", type=int, default=10)
    ap.add_argument("--metric", default="correctness")
    ap.add_argument("--vs", default="", help="other run-id; show per-question regressions")
    args = ap.parse_args()

    _print_metrics(args.run_id)
    _worst(args.run_id, args.worst, args.metric)
    if args.vs:
        _diff(args.run_id, args.vs, args.metric)


if __name__ == "__main__":
    main()
