"""Orchestrator for the answer autoresearch loop (prompt + model sweeps).

Reads a JSON cohort spec, runs each variant as its own `python -m eval.answer_eval`
subprocess on the FIXED sample, with the prompt swapped via the EVAL_ANSWERER factory
and (when a model/temp is given) the model swapped via a derived variant config. The
judge is pinned identically across every run — it is the measuring instrument.

Each variant is a fresh subprocess: clean prompt-module globals (no monkeypatch bleed)
and isolated async clients. Runs are SERIAL to respect Voyage rerank TPM.

Spec file (eval/experiments/specs/<cohort>.json):
    {
      "phase": "a1",
      "judge_model": "deepseek/deepseek-v4-pro",
      "sample": "eval/experiments/answer_sample_50.txt",
      "specs": [
        {"variant": "v1", "notes": "control"},
        {"variant": "v2", "notes": "xml-structured"},
        {"variant": "v3", "model": "google/gemini-2.5-flash", "temp": 0.1, "notes": "..."}
      ]
    }
`model`/`temp` omitted -> use base config.yaml. `variant` omitted -> live baseline prompt.

    python -m eval.experiments.autoresearch_answer --specs eval/experiments/specs/a1.json --dry-run
    python -m eval.experiments.autoresearch_answer --specs eval/experiments/specs/a1.json --budget 25
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from indexing.config import DEFAULT_CONFIG_PATH, load_config

FACTORY = "eval.experiments.answer_variant_answerer:factory"
CONFIG_DIR = Path("eval/experiments/configs/answer")
COST_LOG = Path("eval/experiments/answer_cost_log.csv")
LEADERBOARD = Path("eval/results/answer_leaderboard.csv")
RESULTS_DIR = Path("eval/results")
RANK_KEYS = ["pass_rate", "groundedness", "correctness", "completeness", "cite_f1"]


def _slug(model: str) -> str:
    """Short stable alias for a model id, for the run-id."""
    tail = model.split("/")[-1]
    return re.sub(r"[^a-z0-9]", "", tail.lower())[:14]


def _temp_tag(temp: float) -> str:
    return "t" + str(temp).replace(".", "").replace("-", "m")


def _run_id(phase: str, variant: str | None, model_slug: str, temp: float) -> str:
    v = variant or "live"
    return f"{phase}_{v}_{model_slug}_{_temp_tag(temp)}"


def _resolve_spec(spec: dict, base_cfg, base_path: str) -> dict:
    """Fill model/temp defaults from base config; compute run_id + variant config path."""
    variant = spec.get("variant")
    model = spec.get("model") or base_cfg.models.answer.model
    temp = base_cfg.models.answer.temperature if spec.get("temp") is None else float(spec["temp"])
    uses_base = spec.get("model") is None and spec.get("temp") is None
    cfg_path = base_path
    if not uses_base:
        cfg_path = str(CONFIG_DIR / f"{_slug(model)}_{_temp_tag(temp)}.yaml")
    return {
        "variant": variant, "model": model, "temp": temp,
        "uses_base": uses_base, "cfg_path": cfg_path,
        "run_id": _run_id(spec["phase"], variant, _slug(model), temp),
        "notes": spec.get("notes", ""),
    }


def _est_cost(n_specs: int, sample_n: int, per_q: float) -> float:
    # answer call + judge call per question; per_q is a conservative blended $/question
    return n_specs * sample_n * per_q


def _sample_size(sample_file: str) -> int:
    return sum(1 for ln in Path(sample_file).read_text().splitlines() if ln.strip())


def _log_cost(run_id: str, phase: str, r: dict, notes: str) -> None:
    COST_LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not COST_LOG.exists()
    with COST_LOG.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run_id", "created_at", "phase", "variant", "model", "temp", "notes"])
        w.writerow([run_id, datetime.now(timezone.utc).isoformat(), phase,
                    r["variant"] or "live", r["model"], r["temp"], notes])


def _summary(run_ids: set[str]) -> None:
    if not LEADERBOARD.exists():
        return
    rows = list(csv.DictReader(LEADERBOARD.open()))
    # last occurrence wins (append-only; a re-run appends a newer row)
    latest: dict[str, dict] = {}
    for row in rows:
        if row["run_id"] in run_ids:
            latest[row["run_id"]] = row
    if not latest:
        return

    def fval(row, k):
        try:
            return float(row.get(k, "") or 0)
        except ValueError:
            return 0.0

    ranked = sorted(latest.values(), key=lambda r: tuple(-fval(r, k) for k in RANK_KEYS))
    cols = ["run_id", "n_judged", *RANK_KEYS, "cite_support_rate", "dangling",
            "answer_model", "answer_temp", "prompt_hash"]
    print("\n=== cohort summary (ranked by " + ", ".join(RANK_KEYS) + ") ===")
    print("  ".join(f"{c:>14s}" if i else f"{c:22s}" for i, c in enumerate(cols)))
    for r in ranked:
        cells = [f"{r['run_id']:22s}"]
        for c in cols[1:]:
            v = r.get(c, "")
            cells.append(f"{v:>14s}")
        print("  ".join(cells))


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Run an answer-autoresearch cohort.")
    ap.add_argument("--specs", required=True, help="cohort spec JSON")
    ap.add_argument("--base", default=str(DEFAULT_CONFIG_PATH), help="base config.yaml")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--budget", type=float, default=25.0, help="hard $ cap (rough estimate)")
    ap.add_argument("--est-per-q", type=float, default=0.05,
                    help="conservative blended $/question (answer+judge) for the guard")
    ap.add_argument("--force-budget", action="store_true")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow re-running a run-id whose results dir already exists")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cohort = json.loads(Path(args.specs).read_text())
    phase = cohort["phase"]
    judge_model = cohort["judge_model"]
    sample = cohort.get("sample", "eval/experiments/answer_sample_50.txt")
    sample_n = _sample_size(sample)
    base_cfg = load_config(args.base)

    specs = []
    for s in cohort["specs"]:
        s = {**s, "phase": phase}
        specs.append(_resolve_spec(s, base_cfg, args.base))

    est = _est_cost(len(specs), sample_n, args.est_per_q)
    print(f"cohort {phase}: {len(specs)} specs x {sample_n} q  (judge={judge_model})")
    print(f"rough cost estimate: ${est:.2f}  (budget ${args.budget:.2f})")
    if est > args.budget and not args.force_budget and not args.dry_run:
        raise SystemExit(f"estimate ${est:.2f} > budget ${args.budget:.2f}; "
                         "raise --budget or pass --force-budget")

    # pre-flight: unique run-ids, no clobber
    seen, collisions = set(), []
    for r in specs:
        if r["run_id"] in seen:
            collisions.append(r["run_id"])
        seen.add(r["run_id"])
        if (RESULTS_DIR / r["run_id"]).exists() and not args.overwrite and not args.dry_run:
            raise SystemExit(f"results dir exists for {r['run_id']}; pass --overwrite to replace")
    if collisions:
        raise SystemExit(f"duplicate run-ids in cohort: {collisions}")

    run_ids = set()
    for r in specs:
        # derive a variant config if model/temp differ from base
        if not r["uses_base"]:
            from eval.experiments._make_variant import derive

            derive(args.base,
                   {"models.answer.model": r["model"], "models.answer.temperature": r["temp"]},
                   out_path=r["cfg_path"])

        env = dict(os.environ)
        env["EVAL_ANSWERER"] = FACTORY
        if r["variant"]:
            env["ANSWER_PROMPT_VARIANT"] = r["variant"]
        else:
            env.pop("ANSWER_PROMPT_VARIANT", None)

        notes = (f"{phase}: prompt={r['variant'] or 'live'} model={r['model']} "
                 f"temp={r['temp']} sample={sample_n} | {r['notes']}").strip()
        cmd = [sys.executable, "-m", "eval.answer_eval",
               "--run-id", r["run_id"], "--config", r["cfg_path"],
               "--id-subset", sample, "--judge-model", judge_model,
               "--concurrency", str(args.concurrency), "--notes", notes]

        print(f"\n--- {r['run_id']} ---")
        print("env: EVAL_ANSWERER, ANSWER_PROMPT_VARIANT=" + (r["variant"] or "<unset>"))
        print("$ " + " ".join(cmd))
        if args.dry_run:
            continue

        subprocess.run(cmd, env=env, check=True)
        _log_cost(r["run_id"], phase, r, r["notes"])
        run_ids.add(r["run_id"])

    if not args.dry_run:
        _summary(run_ids)
        print(f"\ncohort {phase} done -> {LEADERBOARD}  (cost log: {COST_LOG})")


if __name__ == "__main__":
    main()
