# `indexing/` — EDGAR ingest + index pipeline

Phase 1 of the RAG build (see the root `../README.md`). Turns the raw SEC filings in
`../edgar_corpus/` into a hybrid search index:

```
*.txt ─► parse ─► segment ─► chunk ─► contextualize ─► embed ─► store
         clean    Item       512-tok   Flash-Lite       Voyage    SQLite +
         + XBRL   sections    tables    blurb            dense     Qdrant
         strip    + pages     intact    (cached)         (cached)  (dense+BM25)
```

Everything is driven by **`config.yaml`** — the single source of truth for
chunking, model, embedding, storage, and (forward-looking) retrieval parameters.

## Layout
| File | Role |
|---|---|
| `config.yaml` / `config.py` | the knobs + typed loader (pydantic v2) |
| `parse.py` | header → `FilingMeta`; strip iXBRL junk; normalize text |
| `segment.py` | SEC Item sections (primary) + best-effort page tags |
| `chunk.py` | token-window chunks within sections; tables kept intact; packing |
| `contextualize.py` | section-scoped blurbs (OpenRouter), `content_hash`-cached |
| `embed.py` | Voyage dense vectors, `content_hash`-cached |
| `store/sqlite_store.py` | canonical store + contextualization/embedding caches |
| `store/qdrant_store.py` | hybrid collection (named dense + BM25 sparse), idempotent upsert |
| `pipeline.py` / `cli.py` | orchestration + operator CLI |
| `schema.sql` | SQLite DDL |

## Setup
```bash
uv sync                      # install deps
docker compose up -d         # start Qdrant (localhost:6333)
cp indexing/.env.example indexing/.env && $EDITOR indexing/.env   # add API keys
set -a; source indexing/.env; set +a
```

## Run (validate cheap, then commit)
```bash
# free stages — no API cost
python -m indexing.cli ingest --limit 3        # parse→chunk→SQLite on a sample
python -m indexing.cli inspect -f AAPL_10K_2024Q3
python -m indexing.cli ingest                  # full corpus (~2 min, 246 filings)
python -m indexing.cli stats                   # counts + cost estimate BEFORE spending

# paid stages — gated on a 3-filing sample first
python -m indexing.cli contextualize --limit 3 # OpenRouter (cents); re-run → 100% cache hits
python -m indexing.cli index --limit 3         # Voyage embed + Qdrant upsert

# full index end to end (run `stats` first to see the bill)
python -m indexing.cli run --recreate
```

Every stage is **idempotent and resumable**: documents key on `filing_id`
(re-parse only on source change), chunks key on `chunk_id`, and the
contextualization/embedding caches key on `content_hash` — so a chunk-config
sweep or a crash mid-run only pays for genuinely new work.

## Cost (measured, full corpus)
37,594 chunks / 17.3M chunk tokens → **≈ $3.8 contextualize + $1.1 embed**. A
re-index after a config tweak is far cheaper thanks to the content-hash caches.

## Operational notes (learned running the full corpus)
- **Voyage needs a payment method.** Without one the key is throttled to
  **3 RPM / 10K TPM**, which makes the ~22.5M-token embed take ~37h. Adding a
  payment method unlocks standard limits (full embed in minutes); the 200M free
  tokens still apply, so the actual charge is ≈ $0.
- **Qdrant file-descriptor limit.** Bulk indexing opens many RocksDB files; the
  Docker default (~1024) causes `Too many open files` hangs. `docker-compose.yml`
  sets `nofile: 65536` — required for a clean full load.
- Upserts are batched (128 points) with a 120s client timeout so large filings
  (e.g. JPM, 664 chunks) never send one oversized request.

## Known best-effort limits
- **Pages**: only ~32/246 filings use a parseable `Form 10-K | N` footer; the
  rest store `page=NULL`. Section structure is the reliable unit; page-level
  retrieval is opportunistic.
- **Sections**: 243/246 filings resolve Item sections (4 issuer header styles
  handled). 3 (CMCSA/MCD/MS one filing each) fall back to a single unsectioned
  document — content is still fully chunked and indexed.
