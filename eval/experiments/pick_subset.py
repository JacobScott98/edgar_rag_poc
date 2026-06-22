"""Pick a representative subset of filings that maximizes gold-question coverage.

Chunking/contextualization sweeps are the expensive phases, so we iterate them on
a small corpus subset and confirm winners later. A question is "covered" by a
subset only if ALL its gold filings are inside the subset (a question whose gold
lives partly outside can never reach full recall on the subset index — see
retrieval_eval._filter_subset). We greedily add the filing that newly-covers the
most questions until we hit the target size.

Excludes thematic-sector (retrieval-excluded). Writes filing_ids (one per line) to
eval/experiments/subset_filings.txt and prints per-type coverage.

Run:  python -m eval.experiments.pick_subset --target 14
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

RETRIEVAL_EXCLUDE_TYPES = {"thematic-sector"}


def _filings(row: dict) -> set[str]:
    return {g["filing_id"] for g in row.get("gold", []) if g.get("filing_id")}


def main() -> None:
    ap = argparse.ArgumentParser(description="Pick coverage-maximizing filing subset.")
    ap.add_argument("--gold", default="eval/data/gold_set.jsonl")
    ap.add_argument("--out", default="eval/experiments/subset_filings.txt")
    ap.add_argument("--target", type=int, default=14, help="number of filings to pick")
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.gold).read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("question_type") not in RETRIEVAL_EXCLUDE_TYPES]
    q_filings = [(r, _filings(r)) for r in rows if _filings(r)]

    chosen: set[str] = set()
    while len(chosen) < args.target:
        # candidate filings = those that appear in some not-yet-fully-covered question
        gain: Counter[str] = Counter()
        for _, fs in q_filings:
            if fs <= chosen:
                continue  # already covered
            missing = fs - chosen
            # adding any single missing filing helps only if it's the LAST one missing
            if len(missing) == 1:
                gain[next(iter(missing))] += 1
            else:
                # partial credit so we still make progress toward 2-filing questions
                for f in missing:
                    gain[f] += 1.0 / (len(missing) * 4)
        if not gain:
            break
        best = max(gain, key=lambda f: (gain[f],))
        chosen.add(best)

    covered = [r for r, fs in q_filings if fs <= chosen]
    by_type: Counter[str] = Counter(r["question_type"] for r in covered)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(sorted(chosen)) + "\n")

    print(f"chose {len(chosen)} filings -> {args.out}")
    for f in sorted(chosen):
        print(f"  {f}")
    print(f"\ncovered {len(covered)}/{len(q_filings)} retrieval questions:")
    for t, n in sorted(by_type.items()):
        print(f"  {t:20s} {n}")


if __name__ == "__main__":
    main()
