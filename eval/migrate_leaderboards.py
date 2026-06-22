"""One-time leaderboard migration: add the new trailing columns to existing CSVs.

The eval entrypoints now append wider rows (retrieval gains `relevance` + `notes`;
answer gains `notes`). csv.DictWriter only writes a header when the file doesn't
exist, so appending a wider dict to an old narrow-header CSV silently mis-aligns
columns. This rewrites both leaderboards with the new header and back-fills the new
cells on existing rows, archiving the originals as `*.pre_notes.csv`.

Idempotent: if a CSV already has the new columns, it's left untouched.

Run:  python -m eval.migrate_leaderboards
"""

from __future__ import annotations

import csv
from pathlib import Path

# leaderboard path -> {new_col: backfill_value} (appended in this order)
TARGETS = {
    "eval/results/leaderboard.csv": {"relevance": "exact", "notes": ""},
    "eval/results/answer_leaderboard.csv": {"notes": ""},
}


def migrate(path: Path, new_cols: dict[str, str]) -> None:
    if not path.exists():
        print(f"skip (absent): {path}")
        return
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    header = list(rows[0].keys()) if rows else []
    missing = [c for c in new_cols if c not in header]
    if not missing:
        print(f"skip (already migrated): {path}")
        return

    backup = path.with_suffix(".pre_notes.csv")
    path.rename(backup)
    fieldnames = header + missing
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            for c in missing:
                r[c] = new_cols[c]
            w.writerow(r)
    print(f"migrated {path} (+{missing}, {len(rows)} rows); backup -> {backup}")


def main() -> None:
    for p, cols in TARGETS.items():
        migrate(Path(p), cols)


if __name__ == "__main__":
    main()
