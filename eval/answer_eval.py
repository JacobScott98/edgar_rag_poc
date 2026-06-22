"""App-level eval harness — LLM-as-judge on final answers + citations.

The retrieval eval (eval.retrieval_eval) scores the *retriever*; this scores the
whole app: it drives `app.backend.chat.ChatService.ask(question)` once per gold
question (one Sonnet generation call — the project's "one LLM call per question"
rule) and grades the produced answer + citations.

Two scores per question:
  - ANSWER quality — a DeepSeek judge rates correctness / groundedness /
    completeness (1-5) against the row's `golden_answer`.
  - CITATIONS — deterministic precision/recall/F1 of the answer's cited chunk_ids
    (its inline [n] markers mapped back to the retrieved sources) vs the gold
    chunk_ids, PLUS the judge's per-[n] "does this source support its claim"
    verdict (citation_support_rate).

One *iteration* == one run of one config. Each iteration writes, mirroring the
retrieval harness:
  eval/results/<run_id>/config.yaml         verbatim snapshot of the config used
  eval/results/<run_id>/metrics.csv         per-group metrics
  eval/results/<run_id>/per_question.csv    per-question diagnostics (+ rationale)
and appends one row to
  eval/results/answer_leaderboard.csv       answer/judge config + headline metrics

Run:
  python -m eval.answer_eval --run-id smoke --mock --limit 5    # plumbing, no network
  python -m eval.answer_eval --run-id dev --limit 5             # real gen + judge
  python -m eval.answer_eval --run-id baseline                  # full 250-q run
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import random
import re
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from indexing.config import DEFAULT_CONFIG_PATH, load_config
from app.backend.prompt import ANSWER_PROMPT_TEXT, answer_prompt_hash
from eval import metrics as M
from eval.answerer import AnswerOut, load_answerer

# answer-quality metrics (judged), then citation metrics (deterministic + judged)
ANSWER_KEYS = ["correctness", "groundedness", "completeness", "pass_rate"]
CITE_KEYS = ["cite_precision", "cite_recall", "cite_f1", "cite_support_rate", "dangling"]
METRIC_KEYS = ANSWER_KEYS + CITE_KEYS

_MARKER_RE = re.compile(r"\[(\d+)\]")
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


# --------------------------------------------------------------------------- #
# parsing helpers
# --------------------------------------------------------------------------- #


def _parse_json(raw: str) -> dict | None:
    """Tolerant JSON extraction — strips ``` fences and pulls the first {...}."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{"):]
    m = _JSON_RE.search(raw)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _cited_chunk_ids(answer: str, citations: list[dict]) -> tuple[set[str], int]:
    """Map the answer's inline [n] markers back to source chunk_ids.

    Returns (cited_chunk_ids, dangling_marker_count). A marker whose number has no
    matching source (n < 1 or n > len(citations)) is "dangling" — it cites nothing
    real and counts against precision/support.
    """
    by_index = {c["index"]: c["chunk_id"] for c in citations}
    cited: set[str] = set()
    dangling = 0
    for n in {int(x) for x in _MARKER_RE.findall(answer)}:
        cid = by_index.get(n)
        if cid is None:
            dangling += 1
        else:
            cited.add(cid)
    return cited, dangling


def _clamp_score(v) -> float | None:
    try:
        return float(max(1, min(5, int(v))))
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# the judge (DeepSeek V4 Pro via OpenRouter)
# --------------------------------------------------------------------------- #

_JUDGE_SYSTEM = (
    "You are a strict grader for a financial-analyst RAG assistant that answers "
    "questions about SEC 10-K/10-Q filings. You are given the QUESTION, a GOLD "
    "reference answer, the ASSISTANT answer to grade (with inline [n] citation "
    "markers), and the numbered SOURCES the assistant retrieved. Grade ONLY against "
    "the gold answer and the sources — not outside knowledge.\n\n"
    "Score three dimensions, each an integer 1-5:\n"
    "  correctness  — does the answer match the gold answer's facts/figures? "
    "(5 = fully correct, 3 = partially, 1 = wrong or contradicts gold)\n"
    "  groundedness — is every claim supported by the cited sources, with no "
    "fabrication? (5 = fully grounded, 1 = mostly unsupported)\n"
    "  completeness — does it cover what the gold answer covers? "
    "(5 = complete, 1 = misses the substance)\n\n"
    "Then, for EACH distinct [n] marker in the assistant answer, judge whether "
    "SOURCE [n] actually supports the specific claim it is attached to "
    "(supported: true/false). If [n] has no matching source, mark it false.\n\n"
    "Respond with ONLY a JSON object, no prose, no markdown fences:\n"
    '{"correctness": int, "groundedness": int, "completeness": int, '
    '"rationale": "one or two sentences", '
    '"citations": [{"n": int, "supported": true|false}]}'
)


def _sources_block(citations: list[dict]) -> str:
    if not citations:
        return "(the assistant retrieved no sources)"
    return "\n\n".join(
        f"Source [{c['index']}] — {c.get('tag', '')}\n{(c.get('snippet') or '').strip()}"
        for c in citations
    )


class Judge:
    def __init__(self, cfg, model: str, concurrency: int):
        jc = cfg.models.judge
        if jc is None:
            raise SystemExit("config models.judge is not set; required for the judge")
        self.client = AsyncOpenAI(
            base_url=jc.base_url,
            api_key=os.environ[jc.api_key_env],
            default_headers={"HTTP-Referer": "https://eliza-edgar-rag.local",
                             "X-Title": "Eliza EDGAR RAG (answer eval)"},
        )
        self.model = model
        self.max_tokens = jc.max_tokens
        self.temperature = jc.temperature
        self.sem = asyncio.Semaphore(concurrency)

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20))
    async def _call(self, prompt: str) -> str:
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": _JUDGE_SYSTEM},
                      {"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            response_format={"type": "json_object"},  # force parseable JSON (belt + suspenders)
        )
        return resp.choices[0].message.content or ""

    async def grade(self, question: str, golden: str, answer: str,
                    citations: list[dict]) -> dict | None:
        prompt = (
            f"QUESTION:\n{question}\n\n"
            f"GOLD REFERENCE ANSWER:\n{golden}\n\n"
            f"ASSISTANT ANSWER (grade this):\n{answer}\n\n"
            f"SOURCES:\n{_sources_block(citations)}\n\n"
            "Grade now. Respond with ONLY the JSON object."
        )
        async with self.sem:
            raw = await self._call(prompt)
        return _parse_json(raw)


def _mock_verdict(answer: str, citations: list[dict]) -> dict:
    """Canned judge output for --mock: perfect scores, every marker supported."""
    ns = sorted({int(x) for x in _MARKER_RE.findall(answer)})
    return {"correctness": 5, "groundedness": 5, "completeness": 5,
            "rationale": "mock verdict", "citations": [{"n": n, "supported": True} for n in ns]}


# --------------------------------------------------------------------------- #
# scoring one question
# --------------------------------------------------------------------------- #


def _support_rate(answer: str, verdict: dict) -> float | None:
    """Fraction of the answer's distinct [n] markers the judge marked supported."""
    markers = {int(x) for x in _MARKER_RE.findall(answer)}
    if not markers:
        return None
    supported = {c.get("n") for c in verdict.get("citations", []) if c.get("supported")}
    return sum(1 for n in markers if n in supported) / len(markers)


def _score(out: AnswerOut, verdict: dict | None, gold: set[str]) -> dict:
    cited, dangling = _cited_chunk_ids(out.answer, out.citations)
    cs = M.citation_scores(cited, gold)
    rec: dict = {
        "cite_precision": cs["precision"], "cite_recall": cs["recall"],
        "cite_f1": cs["f1"], "dangling": float(dangling),
        "correctness": None, "groundedness": None, "completeness": None,
        "pass_rate": None, "cite_support_rate": None, "rationale": "",
    }
    if verdict is not None:
        corr = _clamp_score(verdict.get("correctness"))
        rec["correctness"] = corr
        rec["groundedness"] = _clamp_score(verdict.get("groundedness"))
        rec["completeness"] = _clamp_score(verdict.get("completeness"))
        rec["pass_rate"] = (1.0 if corr is not None and corr >= 4 else 0.0) \
            if corr is not None else None
        rec["cite_support_rate"] = _support_rate(out.answer, verdict)
        rec["rationale"] = str(verdict.get("rationale", ""))[:500]
    return rec


# --------------------------------------------------------------------------- #
# transient-retry around generation (Voyage rerank TPM under load, etc.)
# --------------------------------------------------------------------------- #

_TRANSIENT = ("rate limit", "tpm", "rpm", "429", "timeout", "temporarily", "overloaded")


def _is_transient(e: Exception) -> bool:
    msg = str(e).lower()
    return any(t in msg for t in _TRANSIENT)


async def _answer_with_retry(answerer, question: str, attempts: int = 6) -> AnswerOut:
    for i in range(attempts):
        try:
            return await answerer.answer(question)
        except Exception as e:  # noqa: BLE001
            if not _is_transient(e) or i == attempts - 1:
                raise
            await asyncio.sleep(min(45.0, 2.0 ** i + random.uniform(0, 2)))
    raise RuntimeError("unreachable")


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #


def _aggregate(rows: list[dict]) -> dict:
    """Mean over non-None values per key (judged-only metrics skip unjudged rows)."""
    g: dict = {"n": len(rows)}
    g["n_judged"] = sum(1 for r in rows if r.get("correctness") is not None)
    for k in METRIC_KEYS:
        vals = [r[k] for r in rows if r.get(k) is not None]
        g[k] = mean(vals) if vals else 0.0
    return g


def _flat_answer_cfg(cfg, judge_model: str) -> dict:
    a = cfg.models.answer
    r = cfg.retrieval
    return {
        "answer_model": a.model if a else "", "answer_temp": a.temperature if a else "",
        "answer_max_tokens": a.max_tokens if a else "",
        "judge_model": judge_model,
        "judge_temp": cfg.models.judge.temperature if cfg.models.judge else "",
        "top_k": r.top_k, "fusion": r.fusion, "rerank_model": r.rerank.model,
        "expansion_mode": r.expansion.mode, "expansion_neighbors": r.expansion.neighbors,
        "metadata_prefilter": r.metadata_prefilter,
        "embedding_model": cfg.models.embedding.model,
        "chunk_config": cfg.chunking.config_hash(), "collection": cfg.qdrant_collection,
        "prompt_hash": answer_prompt_hash(),
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def _load_gold(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"no gold questions in {path}")
    return rows


async def _run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    gold_rows = _load_gold(Path(args.gold))
    if args.gold_subset:
        subset = {ln.strip() for ln in Path(args.gold_subset).read_text().splitlines() if ln.strip()}
        gold_rows = [r for r in gold_rows
                     if {g["filing_id"] for g in r.get("gold", []) if g.get("filing_id")} <= subset
                     and r.get("gold")]
    if args.id_subset:
        ids = {ln.strip() for ln in Path(args.id_subset).read_text().splitlines() if ln.strip()}
        gold_rows = [r for r in gold_rows if r["id"] in ids]
    if args.limit:
        gold_rows = gold_rows[: args.limit]

    gold_by_q = {r["question"]: r["gold_chunk_ids"] for r in gold_rows}
    answerer = load_answerer(cfg, mock=args.mock, gold_by_question=gold_by_q)

    judge_model = args.judge_model or (cfg.models.judge.model if cfg.models.judge else "")
    judge = None if args.mock else Judge(cfg, judge_model, args.concurrency)
    sem = asyncio.Semaphore(args.concurrency)

    n_golden = sum(1 for r in gold_rows if (r.get("golden_answer") or "").strip())
    print(f"scoring {len(gold_rows)} questions ({'mock' if args.mock else 'backend'}); "
          f"{n_golden} have a golden_answer"
          + ("" if args.mock else f"; judge={judge_model}"))
    if not args.mock and n_golden == 0 and not args.reference_fallback:
        print("  ! no rows have a golden_answer yet — re-run with --reference-fallback "
              "to grade against the short reference_answer until they land")

    async def work(row: dict) -> dict:
        qid, qtype = row["id"], row["question_type"]
        gold = set(row["gold_chunk_ids"])
        # pick the reference the judge grades against
        golden = (row.get("golden_answer") or "").strip()
        if golden:
            reference_used = "golden"
        elif args.reference_fallback and (row.get("reference_answer") or "").strip():
            golden = row["reference_answer"].strip()
            reference_used = "reference"
        else:
            golden, reference_used = "", "none"

        base = {"id": qid, "type": qtype, "reference_used": reference_used, "error": None}
        try:
            async with sem:
                out = await _answer_with_retry(answerer, row["question"])
        except Exception as e:  # noqa: BLE001 — gen failure: zero scores, run continues
            print(f"  ! {qid} generation failed: {e}")
            return {**base, "error": str(e),
                    **{k: 0.0 for k in CITE_KEYS}, **{k: None for k in ANSWER_KEYS},
                    "rationale": ""}

        verdict = None
        if reference_used != "none":  # nothing to grade answer quality against otherwise
            if args.mock:
                verdict = _mock_verdict(out.answer, out.citations)
            else:
                try:
                    verdict = await judge.grade(row["question"], golden, out.answer, out.citations)
                    if verdict is None:
                        base["error"] = "judge returned unparseable JSON"
                        print(f"  ! {qid} judge JSON parse failed")
                except Exception as e:  # noqa: BLE001 — judge failure: citations still score
                    base["error"] = f"judge: {e}"
                    print(f"  ! {qid} judge failed: {e}")
        return {**base, **_score(out, verdict, gold)}

    per_q = await asyncio.gather(*(work(r) for r in gold_rows))

    try:
        await answerer.aclose()
    except Exception:  # noqa: BLE001
        pass
    if judge is not None:
        try:
            await judge.client.close()
        except Exception:  # noqa: BLE001
            pass

    # -- group: overall + per question type --
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in per_q:
        by_type[r["type"]].append(r)
    overall = _aggregate(per_q)
    groups = {"overall": overall} | {t: _aggregate(by_type[t]) for t in sorted(by_type)}

    # -- write iteration artifacts (mirror retrieval_eval) --
    run_dir = Path(args.out_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.config, run_dir / "config.yaml")

    # content-addressed prompt store: dedupes by hash, keeps full history on disk so
    # any past run's exact answer prompt is recoverable via its leaderboard prompt_hash
    prompts_dir = Path(args.out_dir) / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    prompt_file = prompts_dir / f"{answer_prompt_hash()}.txt"
    if not prompt_file.exists():
        prompt_file.write_text(ANSWER_PROMPT_TEXT)

    with (run_dir / "metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "n", "n_judged", *METRIC_KEYS])
        for name, g in groups.items():
            w.writerow([name, g["n"], g["n_judged"], *(f"{g[m]:.4f}" for m in METRIC_KEYS)])

    with (run_dir / "per_question.csv").open("w", newline="") as f:
        cols = ["id", "type", "reference_used", *METRIC_KEYS, "rationale", "error"]
        w = csv.writer(f)
        w.writerow(cols)
        for r in per_q:
            w.writerow([r.get(c, "") for c in cols])

    # -- append leaderboard row --
    created = datetime.now(timezone.utc).isoformat()
    lb_row = {
        "run_id": args.run_id, "created_at": created, "mock": args.mock,
        "n_questions": overall["n"], "n_judged": overall["n_judged"],
        **{m: round(overall[m], 4) for m in METRIC_KEYS},
        **_flat_answer_cfg(cfg, judge_model),
        "notes": args.notes,
    }
    lb_path = Path(args.out_dir) / "answer_leaderboard.csv"
    lb_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not lb_path.exists()
    with lb_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lb_row))
        if write_header:
            w.writeheader()
        w.writerow(lb_row)

    # -- console summary --
    print(f"\n=== {args.run_id} ({'mock' if args.mock else 'backend'}) ===")
    hdr = f"{'group':14s} {'n':>4s} {'jdg':>4s}  " + "  ".join(f"{m:>16s}" for m in METRIC_KEYS)
    print(hdr)
    for name, g in groups.items():
        print(f"{name:14s} {g['n']:>4d} {g['n_judged']:>4d}  "
              + "  ".join(f"{g[m]:>16.4f}" for m in METRIC_KEYS))
    errs = sum(1 for r in per_q if r.get("error"))
    print(f"\nartifacts: {run_dir}/  (+ {lb_path}){'' if not errs else f'   [{errs} row error(s)]'}")


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description="App-level eval: answer quality + citation accuracy.")
    ap.add_argument("--run-id", required=True, help="iteration name (-> eval/results/<run-id>/)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--gold", default="eval/data/gold_set.jsonl")
    ap.add_argument("--out-dir", default="eval/results")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N questions")
    ap.add_argument("--concurrency", type=int, default=3,
                    help="parallel questions; keep low to respect Voyage rerank TPM limits")
    ap.add_argument("--judge-model", default=None, help="override config models.judge.model")
    ap.add_argument("--mock", action="store_true",
                    help="in-process gold-aware answerer + canned judge (no network)")
    ap.add_argument("--notes", default="", help="free-text note recorded in the leaderboard row")
    ap.add_argument("--gold-subset", default="",
                    help="file of filing_ids; keep only questions whose gold is all in-subset")
    ap.add_argument("--id-subset", default="",
                    help="file of question ids; keep only these (fixed stratified answer sample)")
    ap.add_argument("--reference-fallback", action="store_true",
                    help="grade against reference_answer for rows lacking a golden_answer")
    asyncio.run(_run(ap.parse_args()))


if __name__ == "__main__":
    main()
