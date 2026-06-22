"""Pick a fixed, stratified, seeded sample of gold questions for the answer autoresearch loop.

The whole loop compares prompt/model variants on the *same* questions, so the sample
must be frozen on disk (one question id per line) and reused via `answer_eval.py
--id-subset`. Stratifying across the 7 `question_type`s keeps every type represented
(proportional allocation, floor >=1 per type), and seeding makes the pick reproducible.

Only rows with a non-empty `golden_answer` are eligible — those are the rows the judge
can actually grade (answer_eval skips quality scoring when there's no reference).

    python -m eval.experiments.pick_answer_sample --target 50 --seed 0 \
        --out eval/experiments/answer_sample_50.txt
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def _load_eligible(gold_path: Path) -> list[dict]:
    rows = []
    for ln in gold_path.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        r = json.loads(ln)
        if (r.get("golden_answer") or "").strip():
            rows.append(r)
    if not rows:
        raise SystemExit(f"no rows with a golden_answer in {gold_path}")
    return rows


def _allocate(strata: dict[str, list], target: int) -> dict[str, int]:
    """Proportional allocation with floor >=1 per non-empty type, summing to exactly target."""
    total = sum(len(v) for v in strata.values())
    # largest-remainder on proportional shares, floored at 1
    raw = {t: max(1, round(target * len(v) / total)) for t, v in strata.items()}
    # fix drift to hit `target` exactly, nudging the types with most/least headroom
    diff = target - sum(raw.values())
    order = sorted(strata, key=lambda t: len(strata[t]), reverse=True)
    i = 0
    while diff != 0 and order:
        t = order[i % len(order)]
        if diff > 0 and raw[t] < len(strata[t]):
            raw[t] += 1
            diff -= 1
        elif diff < 0 and raw[t] > 1:
            raw[t] -= 1
            diff += 1
        i += 1
        if i > 10000:  # safety; can't happen with sane targets
            break
    return raw


def main() -> None:
    ap = argparse.ArgumentParser(description="Pick a fixed stratified seeded answer-eval sample.")
    ap.add_argument("--gold", default="eval/data/gold_set.jsonl")
    ap.add_argument("--target", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="eval/experiments/answer_sample_50.txt")
    args = ap.parse_args()

    rows = _load_eligible(Path(args.gold))
    strata: dict[str, list] = defaultdict(list)
    for r in rows:
        strata[r["question_type"]].append(r)

    alloc = _allocate(strata, args.target)
    rng = random.Random(args.seed)
    picked: list[dict] = []
    for t in sorted(strata):
        pool = sorted(strata[t], key=lambda r: r["id"])  # deterministic order before shuffle
        rng.shuffle(pool)
        picked.extend(pool[: alloc[t]])

    picked.sort(key=lambda r: r["id"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(r["id"] for r in picked) + "\n")

    print(f"wrote {len(picked)} ids -> {out}  (seed={args.seed})")
    print(f"{'question_type':22s} {'eligible':>8s} {'picked':>7s}")
    for t in sorted(strata):
        print(f"{t:22s} {len(strata[t]):>8d} {alloc[t]:>7d}")
    print(f"{'TOTAL':22s} {len(rows):>8d} {len(picked):>7d}")


if __name__ == "__main__":
    main()
