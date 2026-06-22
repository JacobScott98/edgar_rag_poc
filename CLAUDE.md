# CLAUDE.md — EDGAR RAG project

Guidance for Claude Code working in this repo. Read `design.md` (the brief) and
`final_design.md` (the authoritative architecture) for full detail.

## What this is
A RAG system over the SEC EDGAR 10-K / 10-Q corpus in `edgar_corpus/`. It is the
submission for an **Eliza (consulting firm) interview, AI FDE role**. The end goal
is a chat app that answers questions about the filings with citations.

**Hard constraints (from the brief):**
- **Exactly one LLM call per user question.** RAG is **automatic, not agentic** —
  no query rewriting, no tool-use loops. (Query embedding + a deterministic
  metadata pre-filter are *not* LLM calls and are allowed.)
- Frontend is a **Next.js static export served by the FastAPI backend** (one process).
- Build a **RAG eval harness** (recall@10, nDCG@10, MRR) on a synthetic gold set,
  plus an **app-level eval** (LLM-as-judge on final answers + citations).

## Tech stack (decided — no AWS)
Two vendors, cleanly split: **OpenRouter = all generation, Voyage = all retrieval.**
- **Contextualizer:** Gemini 2.5 Flash-Lite via OpenRouter (`google/gemini-2.5-flash-lite`).
- **Answer LLM (future):** Claude Sonnet 4.6 via OpenRouter (Opus 4.8 swappable).
- **Embeddings:** Voyage `voyage-3-large`, **dim 1024** (eval alt: `voyage-finance-2`).
- **Reranker (future):** Voyage `rerank-2.5`.
- **Canonical store + caches:** SQLite (`pipeline_data/edgar.sqlite`).
- **Vector store:** Qdrant (Docker), hybrid **dense + sparse(BM25)**.
- **App (future):** FastAPI + Next.js static export.

**Secrets:** root `.env` with `OPENROUTER_API_KEY`, `VOYAGE_API_KEY` (auto-loaded by
`indexing/cli.py` via python-dotenv). YAML stores only the env-var *names*.

**Hardware:** dev box is an i5-1235U, **no GPU, 7.5 GB RAM**. Hence hosted embedding/
rerank APIs; only BM25 + the vector index run locally.

## Corpus facts (measured)
- 246 `.txt` files: **89× 10-K, 157× 10-Q**, 54 tickers, ~82 MB, **~21.5M tokens**.
- Each file: clean `Field: value` header → a line of exactly 60 `=` → an **iXBRL
  taxonomy junk block** → body. Body quirks: **no reliable paragraph newlines**
  (headings glue to prose), inline **page-break footers**, **SEC Item headers**,
  **pipe-delimited tables**. All handled in `indexing/parse.py` + `segment.py`.

## Repo layout
```
edgar_corpus/            # 246 provided filings + manifest.json (read-only data)
design.md                # original brief
final_design.md          # authoritative architecture (9 sections)
docker-compose.yml       # Qdrant (nofile:65536 — required, see Gotchas)
pyproject.toml           # uv-managed
.env                     # secrets (gitignored)
config.yaml              # SINGLE SOURCE OF TRUTH for every knob (repo root)
indexing/                # phase 1: ingest + index (single top-level folder)
  config.py              # pydantic v2 typed config + load_config() (reads root config.yaml)
  models.py              # FilingMeta, Segment, ItemMark, PageMark, Chunk
  tokenizer.py           # tiktoken cl100k_base (chunk-size proxy)
  parse.py               # header parse + iXBRL strip + whitespace normalize
  segment.py             # Item sections (primary) + best-effort pages
  chunk.py               # token-window chunks, tables intact, packing
  contextualize.py       # OpenRouter blurbs, prompt-hash cache, single async loop
  embed.py               # Voyage dense, input-hash vector cache, batched
  store/sqlite_store.py  # canonical store + context/vector caches
  store/qdrant_store.py  # hybrid collection, payload indexes, batched upsert
  pipeline.py            # orchestration (resumable)
  cli.py                 # Typer CLI (entrypoint)
  schema.sql             # SQLite DDL
  README.md              # operator guide
app/                     # phase 2: backend (RAG + generation + chat API)
  backend/rag.py         # Retriever: metadata filter→hybrid→RRF→rerank→expand→cite
  backend/llm.py         # OpenRouter answer LLM (Sonnet 4.6), stream + complete
  backend/prompt.py      # grounded system prompt + message builder
  backend/chat.py        # ChatService: question→RAG→prompt→one LLM call (reusable)
  backend/server.py      # FastAPI: /api/ask (SSE), /api/conversations, /api/health
  db/conversations.py    # conversations + messages store (separate chat.sqlite)
  db/schema.sql          # chat DDL
pipeline_data/           # gitignored: edgar.sqlite, chat.sqlite, qdrant/, logs/
```

## Config is the source of truth
`config.yaml` (repo root; `config.py` resolves it via `DEFAULT_CONFIG_PATH`, so the
CLI and the FastAPI app share one source of truth regardless of CWD) controls
**all** chunking / model / embedding / storage / retrieval / answer-LLM params. The **chunking block
is hashed** (`ChunkingCfg.config_hash()`); the Qdrant collection name carries that
hash (`edgar_filings__<hash>`, currently **`edgar_filings__aba012ed`**) so swept
configs coexist. Change a knob → re-run; caches make it cheap.

## Pipeline & commands
```bash
uv sync                              # deps
docker compose up -d                 # Qdrant on :6333
set -a; source .env; set +a          # (cli.py also autoloads .env)

python -m indexing.cli ingest        # parse→segment→chunk→SQLite   (NO API cost)
python -m indexing.cli stats         # counts, cache hit rates, cost estimate
python -m indexing.cli inspect -f AAPL_10K_2024Q3
python -m indexing.cli contextualize # Gemini blurbs (OpenRouter $) — gated --limit N first
python -m indexing.cli index         # Voyage embed + Qdrant upsert (Voyage $); --recreate to rebuild
python -m indexing.cli run           # all stages end to end
```
`--limit N` / `--glob 'AAPL_*'` restrict to a sample for cheap validation.
Stages are **idempotent & resumable**: documents key on `filing_id`, chunks on
`chunk_id`; the **context cache keys on the prompt hash**, the **vector cache on the
embedded-input hash** — so re-runs and config sweeps only pay for genuinely new work.

## SQLite schema (`schema.sql`)
- `documents` (filing_id PK, FilingMeta, content_sha, cleaned_body)
- `chunks` (chunk_id PK, section, page, char offsets, chunk_text, context_blurb,
  is_table, token_count, prev/next_chunk_id, content_hash, chunk_config)
- `context_cache` (key, scope, model → blurb) — key = sha256(prompt)
- `chunk_vectors` (key, model, dim → float32 blob) — key = sha256(blurb+chunk)

## Qdrant schema
One collection per chunk-config. Named vectors `dense`(1024, Cosine) + `sparse`
(BM25, IDF modifier, computed client-side via fastembed). Payload = full FilingMeta +
section/page/offsets/is_table/prev-next/**chunk_text+context_blurb** (so reranked
top-K is one round trip). Payload indexes: ticker, form_type, quarter,
report_period, filing_date. Point id = `uuid5(chunk_id)` (idempotent).

## Key design decisions (and why)
- **Structure-aware, not semantic chunking** — 512 tok / 15% overlap **within Item
  sections**; **tables kept intact** (oversized tables become their own chunk);
  small adjacent units **packed** to ~512. Run-together text makes embedding-based
  splitting unreliable. → 37,594 chunks (median 512 tok).
- **Section detection is the load-bearing job**, the label is a byproduct. Four
  issuer header styles handled (glued-period, piped, em-dash, tight-dash) + a
  canonical-item-order filter that drops TOC rows / prose references and handles
  10-Q's two-part restart. 243/246 filings resolve sections; **boundaries are
  correct with full contiguous coverage** (no content lost).
- **Pages are best-effort** — only ~32/246 filings use a parseable `Form 10-K | N`
  footer; the rest store `page=NULL`. Chunking never depends on pages.
- **Contextual chunking is SECTION-scoped** (Anthropic-style but cost-optimized):
  the prompt carries filing meta + section label + the chunk, NOT the ~70K-token
  body. Blurb is prepended to the chunk **for dense embedding only** (BM25 indexes
  raw text). Cache keys on the **prompt** so companies' reused boilerplate gets
  **period-correct** blurbs (2023 vs 2024) — critical for cross-period retrieval.
- **Two-tier storage** — SQLite is the source of truth and survives index rebuilds;
  Qdrant is only the search index. Content-hash caches decouple expensive
  parse/contextualize/embed from cheap index rebuilds.

## Operational gotchas (learned the hard way)
- **Voyage needs a payment method.** Free tier is **3 RPM / 10K TPM** → ~37h for the
  full embed. With billing, standard limits = minutes; the 200M free tokens still
  cover our ~22.5M, so actual cost ≈ $0.
- **Qdrant file descriptors.** Bulk indexing exhausts the Docker default (~1024) →
  `Too many open files` hang. `docker-compose.yml` sets **`nofile: 65536`** (required).
- **Upserts are batched** (128 points, 120s client timeout) so big filings (JPM =
  664 chunks) never send one oversized request.
- Measured full-index cost: **≈ $3.8 contextualize + $1.1 embed**.

## Current state
**Phase 1 (ingest + index) COMPLETE.** Full corpus indexed: 37,594 chunks
contextualized, embedded (Voyage 1024-dim), loaded into Qdrant (**37,594 points,
green**, dense+sparse).

**Phase 2 (backend) COMPLETE and verified.** `app/`:
- **RAG** (`app/backend/rag.py`): metadata pre-filter (deterministic ticker +
  quarter detection; ticker fan-out = one independent search per detected ticker
  with the top_k budget split evenly, quarters OR'd) → hybrid dense+sparse → RRF
  fusion → Voyage `rerank-2.5` →
  ±1-neighbor expansion (via Qdrant point ids) → citation-tagged context. Wired to
  `config.retrieval`. Sync + reusable (eval can call `Retriever.retrieve()`).
- **Generation** (`llm.py`/`prompt.py`/`chat.py`): one streaming Sonnet 4.6 call via
  OpenRouter, grounded prompt, `ChatService.ask`/`ask_stream`. One LLM call/question.
- **API** (`server.py`): FastAPI `/api/ask` (SSE), `/api/conversations[/{id}]`,
  `/api/health`; conversations persisted in `pipeline_data/chat.sqlite`. Guarded
  static mount serves the Next.js export at `/`. Run: `uvicorn app.backend.server:app`.

**Phase 2 (frontend) COMPLETE and verified.** `app/frontend/` — Next.js static
export (`output: 'export'` → `app/frontend/out`, served by FastAPI at `/`), eliza
design language ported from `frontend/_design`. Streamed Markdown answers (GFM
tables via react-markdown + remark-gfm), **inline numbered citations** ([n] →
clickable chip + source popover with verbatim chunk; a `rehype-cite` plugin maps
the markers), expandable Sources list, and a hamburger sidebar to browse / resume /
start conversations. Build: `cd app/frontend && npm install && npm run build`, then
restart uvicorn. Citation contract: context numbers sources `Source [n] — [TAG]`
(`rag._assemble`), the prompt cites with [n], and the `meta` SSE event carries
`index` + `snippet` per citation (`chat.citations_payload`).

**Phase 3 (eval) COMPLETE.** `eval/`: synthetic gold set + **retrieval** metrics
(recall@10/nDCG@10/MRR → `results/leaderboard.csv`) and an **app-level** LLM-judge on
answers + citation accuracy (→ `results/answer_leaderboard.csv`). Each app-level run
content-addresses its answer prompt to `results/prompts/<hash>.txt` and records the
`prompt_hash` on the leaderboard (reproducibility: the hash resolves a past run back
to its exact prompt). An **Eval Monitoring** page at `/eval` (recharts metrics-over-
time + leaderboard tables + click-a-run config/prompt panel) reads three read-only
backend routes: `/api/eval/leaderboard?kind=`, `/api/eval/runs/{id}/config`,
`/api/eval/prompts/{hash}`. See `eval/README.md`.

## Conventions
- Python ≥3.12, **uv** for deps. Run modules as `python -m indexing.cli ...`.
- Match the existing code's style (typed dataclasses/pydantic, terse comments that
  explain *why*). Validate corpus-affecting changes against the 3 diverse filings:
  `AAPL_10K_2024Q3` (clean), `JPM_10K_2026-02-13` (slash footers, huge), `KO_10Q_2023Q1`
  (bare footers, no pages); plus `AMZN`/`JNJ` for alternate Item-header styles.
- Section labels are intentionally **verbatim** (citation-faithful); don't normalize
  case unless we add section-level filtering.
