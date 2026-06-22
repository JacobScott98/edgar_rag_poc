"""Synthetic gold-set generator (final_design.md §5.1).

Works *backwards* from indexed chunks: we sample chunk(s) of a known type, then
ask an LLM to write a question whose answer lives in those chunk(s). The sampled
chunk_id(s) are the gold labels — deterministic, never hallucinated by the model
(the model only writes the question + a short reference answer, or declines).

Seven types. The first four are narrow retrieval probes (a precise-recall floor);
the last three are the broad, problem-statement-style questions the app must
actually handle, each still grounded in sampled gold chunks:

  single-fact     one prose chunk                       gold = 1 chunk
  table-lookup    one table chunk                       gold = 1 chunk
  cross-period    same ticker+form+item, 2 periods      gold = 2 chunks
  cross-company   2 tickers, same form+item             gold = 2 chunks
  multi-company   3 tickers, same form+item             gold = 3 chunks
  multi-year-trend same ticker+form+item, 2-3 periods   gold = 2-3 chunks
  thematic-sector N companies in one sector, same item  gold = 3-4 chunks

By default we PRESERVE the surviving slice of the existing narrow types verbatim
(``--keep-each``) and (re)generate only the broad types, so reruns refresh the
broad questions without disturbing the retained floor. ``--no-preserve-existing``
regenerates everything from scratch.

Golden answers (for the agent-layer eval) are a separate idempotent pass:
``python -m eval.gen_golden_answers``.

Run:
  python -m eval.gen_questions --limit 6     # cheap smoke test (few per type)
  python -m eval.gen_questions               # full set (~250)
Output: eval/data/gold_set.jsonl (one JSON object per line).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from eval.sectors import SECTOR_LABEL, sector_of
from indexing.config import AppConfig, load_config

# Substantive sections worth asking about (skip boilerplate like Item 4 Controls).
_GOOD_ITEMS = {"1", "1A", "2", "3", "5", "7", "7A", "8"}
# Thematic questions need sector-wide risk/strategy prose, not statement tables.
_THEMATIC_ITEMS = {"1", "1A", "7", "7A"}
_ITEM_RE = re.compile(r"\s*Item\s+(\d+[A-Z]?)", re.IGNORECASE)

EXISTING_TYPES = ["single-fact", "table-lookup", "cross-period", "cross-company"]
NEW_TYPES = ["multi-company", "multi-year-trend", "thematic-sector"]
TYPES = EXISTING_TYPES + NEW_TYPES

# Default per-type targets (~250 total): a small narrow-probe floor + broad bulk.
DEFAULT_KEEP_EACH = 21          # retained per existing type -> 84
DEFAULT_NEW_TARGETS = {"multi-company": 55, "multi-year-trend": 55, "thematic-sector": 56}

DEFAULT_MODEL = "anthropic/claude-sonnet-4.6"
OUT_DEFAULT = Path("eval/data/gold_set.jsonl")


def _item_code(section: str | None) -> str | None:
    if not section:
        return None
    m = _ITEM_RE.match(section)
    return m.group(1).upper() if m else None


@dataclass(slots=True)
class ChunkMeta:
    chunk_id: str
    filing_id: str
    ticker: str
    company: str | None
    form_type: str
    report_period: str | None
    section: str | None
    page: int | None
    is_table: bool
    item: str | None


# --------------------------------------------------------------------------- #
# Sampling (deterministic given --seed)
# --------------------------------------------------------------------------- #


class Corpus:
    def __init__(self, sqlite_path: Path):
        self.conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
        self.conn.row_factory = sqlite3.Row
        self.meta: dict[str, ChunkMeta] = {}
        rows = self.conn.execute(
            """SELECT c.chunk_id, c.filing_id, c.section, c.page, c.is_table, c.token_count,
                      d.ticker, d.company, d.form_type, d.report_period
               FROM chunks c JOIN documents d ON c.filing_id = d.filing_id"""
        ).fetchall()
        for r in rows:
            self.meta[r["chunk_id"]] = ChunkMeta(
                chunk_id=r["chunk_id"], filing_id=r["filing_id"], ticker=r["ticker"],
                company=r["company"], form_type=r["form_type"],
                report_period=r["report_period"], section=r["section"], page=r["page"],
                is_table=bool(r["is_table"]), item=_item_code(r["section"]),
            )
        self._tok = {r["chunk_id"]: r["token_count"] for r in rows}
        # per-type dedup sets persist across re-sampling rounds within a single run
        self._seen: dict[str, set[frozenset]] = defaultdict(set)

    def text(self, chunk_id: str) -> str:
        row = self.conn.execute(
            "SELECT chunk_text FROM chunks WHERE chunk_id=?", (chunk_id,)
        ).fetchone()
        return row["chunk_text"] if row else ""

    def gold_record(self, chunk_id: str) -> dict:
        m = self.meta[chunk_id]
        return {
            "chunk_id": m.chunk_id, "filing_id": m.filing_id, "ticker": m.ticker,
            "form_type": m.form_type, "report_period": m.report_period,
            "section": m.section, "page": m.page,
        }

    # -- candidate pools --

    def single_pool(self, rng: random.Random) -> list[str]:
        pool = [c for c, m in self.meta.items()
                if not m.is_table and self._tok[c] >= 120 and m.item in _GOOD_ITEMS]
        rng.shuffle(pool)
        return pool

    def table_pool(self, rng: random.Random) -> list[str]:
        pool = [c for c, m in self.meta.items() if m.is_table and self._tok[c] >= 40]
        rng.shuffle(pool)
        return pool

    def _draw_tuples(self, rng: random.Random, n: int,
                     groups: dict[tuple, dict[str, list[str]]],
                     seen: set[frozenset], k_min: int, k_max: int) -> list[tuple[str, ...]]:
        """Draw up to n *distinct* chunk tuples by repeatedly sampling a random
        eligible group then k distinct buckets (period or ticker) within it.

        k is chosen per draw in [k_min, k_max], capped by how many buckets the
        group actually has. Drawing with replacement on groups gives an
        effectively unbounded supply of distinct tuples even when the group set
        is small; `seen` dedupes across rounds so re-sampling never re-emits a
        tuple already generated.
        """
        eligible = [g for g, by in groups.items() if len(by) >= k_min]
        if not eligible:
            return []
        out: list[tuple[str, ...]] = []
        tries = 0
        while len(out) < n and tries < n * 40:
            tries += 1
            by = groups[rng.choice(eligible)]
            k = min(rng.randint(k_min, k_max), len(by))
            keys = rng.sample(sorted(by), k)
            ids = tuple(rng.choice(by[key]) for key in keys)
            if len(set(ids)) != len(ids):
                continue
            key = frozenset(ids)
            if key in seen:
                continue
            seen.add(key)
            out.append(ids)
        return out

    # -- group builders (bucket -> chunk ids) --

    def _period_groups(self) -> dict[tuple, dict[str, list[str]]]:
        """(ticker, form, item) -> {report_period: [chunk_ids]}."""
        g: dict[tuple, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for c, m in self.meta.items():
            if m.item in _GOOD_ITEMS and m.report_period and self._tok[c] >= 120:
                g[(m.ticker, m.form_type, m.item)][m.report_period].append(c)
        return g

    def _company_groups(self) -> dict[tuple, dict[str, list[str]]]:
        """(form, item) -> {ticker: [chunk_ids]}."""
        g: dict[tuple, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for c, m in self.meta.items():
            if m.item in _GOOD_ITEMS and self._tok[c] >= 120:
                g[(m.form_type, m.item)][m.ticker].append(c)
        return g

    def _sector_groups(self) -> dict[tuple, dict[str, list[str]]]:
        """(sector, form, item) -> {ticker: [chunk_ids]}, risk/strategy items only."""
        g: dict[tuple, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for c, m in self.meta.items():
            sec = sector_of(m.ticker)
            if sec and m.item in _THEMATIC_ITEMS and self._tok[c] >= 120:
                g[(sec, m.form_type, m.item)][m.ticker].append(c)
        return g

    # -- per-type samplers --

    def cross_period_pairs(self, rng, n):
        return self._draw_tuples(rng, n, self._period_groups(), self._seen["cross-period"], 2, 2)

    def cross_company_pairs(self, rng, n):
        return self._draw_tuples(rng, n, self._company_groups(), self._seen["cross-company"], 2, 2)

    def multi_company_tuples(self, rng, n):
        return self._draw_tuples(rng, n, self._company_groups(), self._seen["multi-company"], 3, 3)

    def multi_year_tuples(self, rng, n):
        return self._draw_tuples(rng, n, self._period_groups(), self._seen["multi-year-trend"], 2, 3)

    def thematic_tuples(self, rng, n):
        return self._draw_tuples(rng, n, self._sector_groups(), self._seen["thematic-sector"], 3, 4)


# --------------------------------------------------------------------------- #
# Prompting
# --------------------------------------------------------------------------- #

_SYSTEM = (
    "You write evaluation questions for a retrieval system over SEC 10-K/10-Q "
    "filings. A question is shown to the system ALONE (no chunk), so it must be "
    "self-contained: name the company/companies and the period/year explicitly "
    "(unless told otherwise). Respond with ONLY a JSON object, no prose, no "
    "markdown fences."
)

_JSON_HINT = 'JSON: {"usable": true|false, "question": "...", "reference_answer": "..."}'
_LABELS = "ABCDEFGH"


def _block(c: Corpus, chunk_id: str) -> str:
    m = c.meta[chunk_id]
    return (
        f"[{m.ticker} {m.form_type} · period {m.report_period} · {m.section}]\n"
        f"{c.text(chunk_id)}"
    )


def _blocks(c: Corpus, ids: list[str]) -> str:
    return "\n\n".join(f"CHUNK {_LABELS[i]}:\n{_block(c, cid)}" for i, cid in enumerate(ids))


def _prompt(c: Corpus, qtype: str, ids: list[str]) -> str:
    if qtype == "single-fact":
        return (
            "From the chunk below, write ONE specific question whose answer is "
            "contained ENTIRELY within it. Prefer a concrete fact or figure. Name "
            "the company and period in the question. If the chunk is boilerplate "
            "with no answerable fact, set usable=false.\n\n"
            f"{_block(c, ids[0])}\n\n{_JSON_HINT}"
        )
    if qtype == "table-lookup":
        return (
            "The chunk below is a table. Write ONE question that requires looking "
            "up a SPECIFIC value in it (a particular line item / column / period). "
            "Name the company and period in the question. If it is not a usable "
            f"table, set usable=false.\n\n{_block(c, ids[0])}\n\n{_JSON_HINT}"
        )
    if qtype == "cross-period":
        return (
            "Two chunks below are from the SAME company in two different periods. "
            "Write ONE question that requires information from BOTH (e.g. the "
            "change or trend in a metric between the two periods). Name the company "
            "and both periods. If they share no comparable metric, set usable=false."
            f"\n\n{_blocks(c, ids)}\n\n{_JSON_HINT}"
        )
    if qtype == "cross-company":
        return (
            "Two chunks below are from TWO DIFFERENT companies, same section. Write "
            "ONE question that compares the SAME metric or topic across both "
            "companies. Name both companies (and the period if relevant). If they "
            f"share no comparable metric, set usable=false.\n\n{_blocks(c, ids)}\n\n{_JSON_HINT}"
        )
    if qtype == "multi-company":
        return (
            f"The {len(ids)} chunks below are from {len(ids)} DIFFERENT companies, "
            "same section/topic. Write ONE question that compares the SAME risk, "
            "metric, or topic across ALL of them and asks how they compare. Name "
            "EVERY company explicitly. If they share no comparable theme, set "
            f"usable=false.\n\n{_blocks(c, ids)}\n\n{_JSON_HINT}"
        )
    if qtype == "multi-year-trend":
        return (
            f"The {len(ids)} chunks below are the SAME company across {len(ids)} "
            "different periods. Write ONE question about the change, trend, or "
            "outlook across ALL the periods (e.g. 'over the last two years'). Name "
            "the company and describe the time span. If they share no comparable "
            f"metric, set usable=false.\n\n{_blocks(c, ids)}\n\n{_JSON_HINT}"
        )
    # thematic-sector
    sector = SECTOR_LABEL.get(sector_of(c.meta[ids[0]].ticker) or "", "this")
    return (
        f"The {len(ids)} chunks below are from {len(ids)} companies in the "
        f"{sector} sector. Write ONE thematic question about what companies in the "
        f"{sector} sector face or do (e.g. 'what regulatory risks do the major "
        "pharmaceutical companies face, and how are they addressing them?'). "
        "Describe the sector; DO NOT name the individual companies. If they share "
        f"no comparable theme, set usable=false.\n\n{_blocks(c, ids)}\n\n{_JSON_HINT}"
    )


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse(raw: str) -> dict | None:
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


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #


class Generator:
    def __init__(self, cfg: AppConfig, model: str, concurrency: int):
        ctx = cfg.models.contextualizer  # reuse the OpenRouter base_url + key env
        self.client = AsyncOpenAI(
            base_url=ctx.base_url,
            api_key=os.environ[ctx.api_key_env],
            default_headers={"HTTP-Referer": "https://eliza-edgar-rag.local",
                             "X-Title": "Eliza EDGAR RAG (eval gen)"},
        )
        self.model = model
        self.sem = asyncio.Semaphore(concurrency)

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20))
    async def _call(self, prompt: str) -> str:
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": _SYSTEM},
                      {"role": "user", "content": prompt}],
            max_tokens=400,
            temperature=0.4,
        )
        return resp.choices[0].message.content or ""

    async def one(self, c: Corpus, qtype: str, ids: list[str]) -> dict | None:
        async with self.sem:
            try:
                raw = await self._call(_prompt(c, qtype, ids))
            except Exception as e:  # noqa: BLE001 — log and drop a single candidate
                print(f"  ! call failed ({qtype} {ids}): {e}")
                return None
        parsed = _parse(raw)
        if not parsed or not parsed.get("usable") or not parsed.get("question"):
            return None
        return {
            "question_type": qtype,
            "question": parsed["question"].strip(),
            "reference_answer": (parsed.get("reference_answer") or "").strip(),
            "gold_chunk_ids": ids,
            "gold": [c.gold_record(i) for i in ids],
        }


async def _gather(gen: Generator, c: Corpus, qtype: str, batches: list[list[str]]) -> list[dict]:
    tasks = [gen.one(c, qtype, ids) for ids in batches]
    return [r for r in await asyncio.gather(*tasks) if r]


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


def _resolve_targets(args: argparse.Namespace) -> dict[str, int]:
    """Per-type generation targets for the NEW types (existing types are retained
    by subsampling, not generation). --limit caps every type for smoke tests."""
    t = dict(DEFAULT_NEW_TARGETS)
    if args.multi_company is not None:
        t["multi-company"] = args.multi_company
    if args.multi_year is not None:
        t["multi-year-trend"] = args.multi_year
    if args.thematic is not None:
        t["thematic-sector"] = args.thematic
    if args.limit:
        t = {k: min(v, args.limit) for k, v in t.items()}
    return t


def _subsample_existing(path: Path, keep_each: int, rng: random.Random) -> list[dict]:
    """Keep `keep_each` rows of each EXISTING type from the current gold set,
    verbatim. New-type rows from a prior run are dropped (regenerated fresh)."""
    if not path.exists():
        print(f"  preserve-existing: {path} not found — generating all types fresh")
        return []
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("question_type") in EXISTING_TYPES:
            by_type[r["question_type"]].append(r)
    kept: list[dict] = []
    for qtype in EXISTING_TYPES:
        pool = by_type.get(qtype, [])
        rng.shuffle(pool)
        take = pool[:keep_each]
        kept.extend(take)
        print(f"  retained {qtype:16s} {len(take)}/{len(pool)}")
    return kept


async def run(args: argparse.Namespace) -> None:
    cfg = load_config()
    c = Corpus(cfg.storage.sqlite.path)
    rng = random.Random(args.seed)
    gen = Generator(cfg, args.model, args.concurrency)

    records: list[dict] = []

    if args.preserve_existing:
        keep_each = min(args.keep_each, args.limit) if args.limit else args.keep_each
        records.extend(_subsample_existing(Path(args.out), keep_each, rng))
        gen_types = list(NEW_TYPES)
    else:
        gen_types = list(TYPES)

    targets = _resolve_targets(args)
    if not args.preserve_existing:  # regenerate the narrow floor too
        floor = min(args.keep_each, args.limit) if args.limit else args.keep_each
        for qt in EXISTING_TYPES:
            targets[qt] = floor

    singles = c.single_pool(rng)
    tables = c.table_pool(rng)

    def supply(qtype: str, k: int) -> list[list[str]]:
        if qtype == "single-fact":
            ids, singles[:] = singles[:k], singles[k:]
            return [[i] for i in ids]
        if qtype == "table-lookup":
            ids, tables[:] = tables[:k], tables[k:]
            return [[i] for i in ids]
        sampler = {
            "cross-period": c.cross_period_pairs,
            "cross-company": c.cross_company_pairs,
            "multi-company": c.multi_company_tuples,
            "multi-year-trend": c.multi_year_tuples,
            "thematic-sector": c.thematic_tuples,
        }[qtype]
        return [list(t) for t in sampler(rng, k)]

    for qtype in gen_types:
        want = targets[qtype]
        kept: list[dict] = []
        attempts = 0
        while len(kept) < want and attempts < 4:
            need = want - len(kept)
            batches = supply(qtype, int(need * 1.6) + 2)
            if not batches:
                break
            print(f"[{qtype}] round {attempts+1}: generating {len(batches)} "
                  f"candidates ({len(kept)}/{want} kept)")
            kept.extend(await _gather(gen, c, qtype, batches))
            attempts += 1
        kept = kept[:want]
        if len(kept) < want:
            print(f"  WARNING: {qtype} only reached {len(kept)}/{want}")
        records.extend(kept)

    created = datetime.now(timezone.utc).isoformat()
    for i, r in enumerate(records):
        r["id"] = f"{r['question_type']}-{i:04d}"
        r.setdefault("gen_model", args.model)   # retained rows keep their stamp
        r.setdefault("created_at", created)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    counts: dict[str, int] = defaultdict(int)
    for r in records:
        counts[r["question_type"]] += 1
    print(f"\nwrote {len(records)} questions -> {out}")
    for t in TYPES:
        print(f"  {t:16s} {counts[t]}")
    print("\nnext: python -m eval.gen_golden_answers   (adds golden_answer to every row)")


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Generate the synthetic retrieval gold set.")
    ap.add_argument("--keep-each", type=int, default=DEFAULT_KEEP_EACH,
                    help="rows retained per existing narrow type (default 21)")
    ap.add_argument("--multi-company", type=int, default=None, help="override multi-company target")
    ap.add_argument("--multi-year", type=int, default=None, help="override multi-year-trend target")
    ap.add_argument("--thematic", type=int, default=None, help="override thematic-sector target")
    ap.add_argument("--no-preserve-existing", dest="preserve_existing", action="store_false",
                    help="regenerate every type from scratch instead of keeping the existing floor")
    ap.add_argument("--limit", type=int, default=0, help="cap every type to N for smoke tests")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.set_defaults(preserve_existing=True)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
