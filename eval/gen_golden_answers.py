"""Golden-answer pass for the agent-layer (app-level) eval.

Adds a grounded ``golden_answer`` to every row of ``eval/data/gold_set.jsonl``.
The golden answer is what a perfect RAG system *should* produce: it is written
ONLY from each question's gold chunks (the deterministic labels), with inline
``[n]`` citations to the numbered sources — mirroring how ``rag._assemble``
numbers ``Source [n] — TAG`` and how the app prompt cites ``[n]``. A future
LLM-as-judge runner drives ``ChatService.ask()`` and scores its answer against
this reference (and its citations against ``gold_chunk_ids``).

Idempotent: a row that already has a non-empty ``golden_answer`` is skipped, so
this can be re-run cheaply to fill only new rows (e.g. after regenerating the
broad questions). ``--force`` regenerates all.

Run:
  python -m eval.gen_golden_answers --limit 6     # cheap smoke test
  python -m eval.gen_golden_answers               # fill every missing row
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from indexing.config import load_config

DEFAULT_MODEL = "anthropic/claude-sonnet-4.6"
OUT_DEFAULT = Path("eval/data/gold_set.jsonl")

_SYSTEM = (
    "You write the GOLD reference answer used to grade a financial-analyst RAG "
    "assistant. Answer the question using ONLY the numbered sources provided — no "
    "outside knowledge. Cite every claim inline as [n] using the source numbers. "
    "Be specific: quote the exact figures, periods, and terms from the sources. If "
    "the sources only partially support the question, answer what they support and "
    "say what is not covered. Write a direct, well-structured answer (a few "
    "sentences to a short paragraph), no preamble."
)


def _tag(g: dict) -> str:
    parts = [g.get("ticker") or "?", g.get("form_type") or ""]
    if g.get("report_period"):
        parts.append(str(g["report_period"]))
    sec = (g.get("section") or "").strip()
    if sec:
        parts.append(sec[:70])
    return " · ".join(p for p in parts if p)


class _Texts:
    """chunk_id -> chunk_text, read-only from the canonical SQLite store."""

    def __init__(self, sqlite_path: Path):
        self.conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
        self.conn.row_factory = sqlite3.Row

    def get(self, chunk_id: str) -> str:
        row = self.conn.execute(
            "SELECT chunk_text FROM chunks WHERE chunk_id=?", (chunk_id,)
        ).fetchone()
        return row["chunk_text"] if row else ""


def _sources_block(texts: _Texts, row: dict) -> str:
    blocks = []
    gold = row.get("gold") or []
    for i, cid in enumerate(row["gold_chunk_ids"], start=1):
        g = gold[i - 1] if i - 1 < len(gold) else {"chunk_id": cid}
        blocks.append(f"Source [{i}] — {_tag(g)}:\n{texts.get(cid)}")
    return "\n\n".join(blocks)


class Judge:
    def __init__(self, model: str, concurrency: int):
        cfg = load_config()
        ctx = cfg.models.contextualizer  # reuse OpenRouter base_url + key env
        self.client = AsyncOpenAI(
            base_url=ctx.base_url,
            api_key=os.environ[ctx.api_key_env],
            default_headers={"HTTP-Referer": "https://eliza-edgar-rag.local",
                             "X-Title": "Eliza EDGAR RAG (golden answers)"},
        )
        self.model = model
        self.sem = asyncio.Semaphore(concurrency)

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20))
    async def _call(self, question: str, sources: str) -> str:
        prompt = (
            f"QUESTION:\n{question}\n\nSOURCES:\n{sources}\n\n"
            "Write the ideal grounded answer, citing sources inline as [n]."
        )
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": _SYSTEM},
                      {"role": "user", "content": prompt}],
            max_tokens=900,
            temperature=0.1,
        )
        return (resp.choices[0].message.content or "").strip()

    async def answer(self, texts: _Texts, row: dict) -> None:
        async with self.sem:
            try:
                ans = await self._call(row["question"], _sources_block(texts, row))
            except Exception as e:  # noqa: BLE001 — log and leave the row unfilled
                print(f"  ! golden answer failed ({row.get('id')}): {e}")
                return
        if ans:
            row["golden_answer"] = ans
            row["golden_model"] = self.model


async def run(args: argparse.Namespace) -> None:
    out = Path(args.out)
    rows = [json.loads(ln) for ln in out.read_text().splitlines() if ln.strip()]

    todo = [r for r in rows if args.force or not (r.get("golden_answer") or "").strip()]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(rows)} rows; generating golden answers for {len(todo)} "
          f"({'force' if args.force else 'missing only'})")
    if not todo:
        print("nothing to do.")
        return

    cfg = load_config()
    texts = _Texts(cfg.storage.sqlite.path)
    judge = Judge(args.model, args.concurrency)

    await asyncio.gather(*(judge.answer(texts, r) for r in todo))

    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    have = sum(1 for r in rows if (r.get("golden_answer") or "").strip())
    print(f"\nwrote {out}: {have}/{len(rows)} rows have a golden_answer")
    missing = len(rows) - have
    if missing:
        print(f"  {missing} still missing — re-run to retry the failures")


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Generate grounded golden answers for the gold set.")
    ap.add_argument("--out", default=str(OUT_DEFAULT), help="gold_set.jsonl to fill in place")
    ap.add_argument("--force", action="store_true", help="regenerate even rows that already have one")
    ap.add_argument("--limit", type=int, default=0, help="only fill the first N missing rows")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--concurrency", type=int, default=8)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
