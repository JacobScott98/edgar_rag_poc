# EDGAR RAG

A retrieval-augmented chat application over the SEC EDGAR **10-K / 10-Q** corpus
(`edgar_corpus/`, 246 filings). Ask questions in natural language and get grounded,
**inline-cited** answers drawn only from the filings.

A proof-of-concept RAG solution. Operator detail is in `indexing/README.md`,
`app/README.md`, and `eval/README.md`.

---

## Architecture at a glance

```
edgar_corpus/*.txt
   │  indexing/  (Phase 1 — one-time, paid)
   ▼
 parse → segment → chunk → contextualize → embed → store
 clean   Item      512-tok  Gemini Flash-   Voyage   SQLite (truth)
 +XBRL   sections  tables   Lite blurb      1024-d   + Qdrant (dense+BM25)

question
   │  app/backend/  (Phase 2 — per request)
   ▼
 metadata pre-filter → hybrid search → RRF → Voyage rerank → ±neighbor expand
   → assemble cited context → prompt template →  LLM → streamed, cited answer
   │
   ▼  app/frontend/  (Next.js static export, served by FastAPI at /)
 chat UI with inline citation chips + source popovers + /eval dashboard
```

Two vendors, cleanly split: **OpenRouter = all generation**, **Voyage = all
retrieval**. Canonical store is SQLite; the vector index is Qdrant (Docker).

---

## Prerequisites

- **Python ≥ 3.12** with [`uv`](https://docs.astral.sh/uv/)
- **Docker** (for Qdrant)
- **Node.js ≥ 18** + npm (only to rebuild the frontend)
- API keys: **`OPENROUTER_API_KEY`** (generation) and **`VOYAGE_API_KEY`** (retrieval)

Hardware note: this was built on a CPU-only box (no GPU, 7.5 GB RAM). Embedding and
reranking are hosted APIs; only BM25 + the vector index run locally.

---

## Setup

```bash
# 1. Install Python deps
uv sync

# 2. Configure secrets — copy the template and fill in your keys
cp .env.template .env
$EDITOR .env            # set OPENROUTER_API_KEY and VOYAGE_API_KEY

# 3. Start Qdrant (vector DB) on localhost:6333
docker compose up -d
```

`.env` is auto-loaded by both the CLI and the FastAPI app (python-dotenv), so you
don't need to `source` it. `config.yaml` (repo root) is the **single source of
truth** for every chunking / model / embedding / retrieval / answer-LLM knob.

---

## 1. Run indexing and load the vector DB

Indexing is a one-time pipeline (`indexing/`) that turns the raw filings into the
hybrid search index. **Validate cheap on a sample, check the cost, then commit.**

```bash
# Free stages — parse → segment → chunk → SQLite (NO API cost)
python -m indexing.cli ingest --limit 3          # sample first
python -m indexing.cli inspect -f AAPL_10K_2024Q3
python -m indexing.cli ingest                    # full corpus (~2 min, 246 filings)
python -m indexing.cli stats                     # counts + cost estimate BEFORE spending

# Paid stages — gate on a 3-filing sample first
python -m indexing.cli contextualize --limit 3   # Gemini blurbs via OpenRouter
python -m indexing.cli index --limit 3           # Voyage embed + Qdrant upsert

# Full index, end to end (run `stats` first to see the bill)
python -m indexing.cli run --recreate            # ingest → contextualize → index
```

- **Every stage is idempotent & resumable.** Documents key on `filing_id`, chunks
  on `chunk_id`; the context cache keys on the prompt hash and the vector cache on
  the embedded-input hash — so re-runs and config sweeps only pay for genuinely new
  work.
- **Measured full-corpus cost:** ≈ **$3.8 contextualize + $1.1 embed** → 37,594
  chunks loaded into Qdrant (dense 1024-d + sparse BM25).
- **Gotchas:** Voyage needs a payment method to lift the 3 RPM free-tier throttle;
  `docker-compose.yml` sets `nofile: 65536` to avoid Qdrant "Too many open files".
  See `indexing/README.md` for the full operator guide.

Verify the load: `python -m indexing.cli stats` and the Qdrant dashboard at
<http://localhost:6333/dashboard>.

---

## 2. Run the backend and frontend

The frontend is a **Next.js static export served by the same FastAPI process** —
one server, one port. The built UI ships in `app/frontend/out`; you only need Node
if you change the frontend.

```bash
# Backend (serves API + the prebuilt static frontend at /)
docker compose up -d                       # Qdrant must be running
uvicorn app.backend.server:app             # from the repo root
# dev: uvicorn app.backend.server:app --reload --port 8000
```

Then open <http://localhost:8000/> for the chat UI, or
<http://localhost:8000/eval> for the eval-monitoring dashboard.

**Rebuild the frontend** only if you change it (the repo already ships a build):

```bash
cd app/frontend
npm install
npm run build          # → app/frontend/out  (output: 'export')
# restart uvicorn to serve the new build
```

API quick check:

```bash
curl localhost:8000/api/health
curl -N -X POST localhost:8000/api/ask -H 'Content-Type: application/json' \
  -d '{"question":"What were Apple net sales in fiscal 2024?"}'   # SSE stream
```

`/api/ask` streams SSE (`conversation → meta(citations) → token* → done`). Pass a
`conversation_id` to continue a thread; conversations persist in
`pipeline_data/chat.sqlite`. See `app/README.md` for the full API.

---

## 3. Prompts — where they live and how they're versioned

The two prompts that shape production behaviour — the **answer** prompt (the single
user-facing LLM call) and the **contextualizer** prompt (section-scoped blurbs at
index time) — are tracked in a small **prompt registry** at
[`prompts/`](prompts/), one versioned file per prompt (`prompts/<name>/vN.txt`):

- The file on disk **is** what runs — code loads it via `prompts.load(...)`, so there
  is no inline copy to drift. The live answer prompt is pinned in
  [`prompts/__init__.py`](prompts/__init__.py) (`CURRENT`); the contextualizer's live
  version is selected in `config.yaml` (`contextualization.prompt_version`).
- [`prompts/CHANGELOG.md`](prompts/CHANGELOG.md) is the human-readable version log
  (what changed, why, and each version's content hash). For the answer prompt that hash
  equals the `prompt_hash` on the eval leaderboard, so a past run resolves back to its
  exact prompt.

> **The answer prompt the single LLM call uses is
> [`prompts/answer/v1.txt`](prompts/answer/v1.txt)**, loaded and assembled by
> [`app/backend/prompt.py`](app/backend/prompt.py).

Eval-only prompts (LLM-judge, question/gold-answer generators) are test scaffolding,
not part of the served system, so they stay inline in `eval/` and are **not** versioned
in the registry. See [`prompts/README.md`](prompts/README.md) for the full rationale.


## Code structure

```
config.yaml              SINGLE SOURCE OF TRUTH for every knob (chunking hashed → collection name)
docker-compose.yml       Qdrant (nofile: 65536 required)
.env / .env.template     secrets (OPENROUTER_API_KEY, VOYAGE_API_KEY) — gitignored

prompts/                 Prompt registry — versioned answer + contextualizer prompts
  answer/vN.txt          the answer LLM prompt (loaded by app/backend/prompt.py)
  contextualizer/vN.txt  the contextualizer prompt (selected via config.yaml)
  CHANGELOG.md           version log: what changed, why, content hash per version

edgar_corpus/            246 provided filings + manifest.json (read-only data)

indexing/                Phase 1 — ingest + build the index
  config.py              pydantic v2 typed config + load_config() (reads root config.yaml)
  parse.py               header → FilingMeta; strip iXBRL junk; normalize text
  segment.py             SEC Item sections (primary) + best-effort page tags
  chunk.py               512-tok windows within sections; tables intact; packing
  contextualize.py       section-scoped blurbs (Gemini Flash-Lite), prompt-hash cached
  embed.py               Voyage dense vectors, input-hash cached
  store/sqlite_store.py  canonical store + context/vector caches
  store/qdrant_store.py  hybrid collection (dense + BM25 sparse), idempotent upsert
  pipeline.py / cli.py   orchestration (resumable) + Typer CLI entrypoint
  schema.sql             SQLite DDL

app/                     Phase 2 — backend + frontend
  backend/rag.py         Retriever: pre-filter → hybrid → RRF → rerank → expand → cite
  backend/llm.py         AnswerLLM — Sonnet 4.6 via OpenRouter (stream + complete)
  backend/prompt.py      ★ loads + assembles THE ANSWER PROMPT (prompts/answer/) ★
  backend/chat.py        ChatService: question → RAG → prompt → one LLM call
  backend/server.py      FastAPI: /api/ask (SSE), /api/conversations, /api/health, /api/eval/*
  db/conversations.py    conversation/message store (separate chat.sqlite)
  frontend/              Next.js static export (built → out/, served by FastAPI at /)

eval/                    Phase 3 — eval harness
  gen_questions.py       synthetic gold question set
  retrieval_eval.py      recall@10 / nDCG@10 / MRR → results/leaderboard.csv
  answer_eval.py         app-level LLM-as-judge on answers + citations → results/answer_leaderboard.csv

pipeline_data/           gitignored: edgar.sqlite, chat.sqlite, qdrant/, logs/
```

**Two-tier storage:** SQLite is the source of truth and survives index rebuilds;
Qdrant is only the search index. Content-hash caches decouple expensive
parse/contextualize/embed from cheap index rebuilds. The Qdrant collection name
carries the chunking-config hash (`edgar_filings__<hash>`) so swept configs coexist.

---

## Evaluation (optional)

```bash
python -m eval.gen_questions                  # synthetic gold set (Sonnet 4.6)
python -m eval.retrieval_eval --run-id baseline   # recall@10 / nDCG@10 / MRR
python -m eval.answer_eval --run-id baseline      # LLM-judge on answers + citations
```

Results land in `eval/results/*.csv` and render at <http://localhost:8000/eval>.
Add `--mock` for a no-network plumbing test, `--limit N` for a cheap smoke run. See
`eval/README.md` for the full harness.
