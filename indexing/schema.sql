-- Canonical store + caches for the EDGAR indexing pipeline.
-- SQLite is the source of truth; Qdrant holds only the search index. The
-- content_hash columns drive the caches so re-indexing is near-free.

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    filing_id     TEXT PRIMARY KEY,
    ticker        TEXT NOT NULL,
    company       TEXT,
    form_type     TEXT NOT NULL,          -- '10-K' | '10-Q'
    filing_date   TEXT,
    report_period TEXT,
    quarter       TEXT,
    cik           TEXT,
    url           TEXT,
    source_path   TEXT NOT NULL,
    content_sha   TEXT NOT NULL,          -- sha256 of cleaned body; detects source change
    cleaned_body  TEXT NOT NULL,          -- post-XBRL-strip body (re-chunk without re-parse)
    created_at    TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id      TEXT PRIMARY KEY,        -- {filing_id}:{chunk_index}
    filing_id     TEXT NOT NULL REFERENCES documents(filing_id) ON DELETE CASCADE,
    chunk_index   INTEGER NOT NULL,
    section       TEXT,
    page          INTEGER,                 -- best-effort; often NULL
    char_start    INTEGER NOT NULL,
    char_end      INTEGER NOT NULL,
    chunk_text    TEXT NOT NULL,           -- raw (BM25 indexes this verbatim)
    context_blurb TEXT,                    -- filled by the contextualize stage
    is_table      INTEGER NOT NULL DEFAULT 0,
    token_count   INTEGER NOT NULL,
    prev_chunk_id TEXT,
    next_chunk_id TEXT,
    content_hash  TEXT NOT NULL,           -- sha256(chunk_text); cache key + idempotency
    chunk_config  TEXT NOT NULL,           -- hash of the chunking config that produced it
    created_at    TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_chunks_filing ON chunks(filing_id, chunk_index);
CREATE INDEX IF NOT EXISTS idx_chunks_hash   ON chunks(content_hash);
CREATE INDEX IF NOT EXISTS idx_chunks_page   ON chunks(filing_id, page);

-- Contextualization cache: a blurb is keyed on the chunk text + scope + model,
-- so chunk-config sweeps and model swaps invalidate independently and correctly.
CREATE TABLE IF NOT EXISTS context_cache (
    content_hash TEXT NOT NULL,
    scope        TEXT NOT NULL,            -- 'section' | 'document' | 'none'
    model        TEXT NOT NULL,
    blurb        TEXT NOT NULL,
    created_at   TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (content_hash, scope, model)
);

-- Embedding cache: keep vectors so model A/B re-embeds are free.
CREATE TABLE IF NOT EXISTS chunk_vectors (
    content_hash TEXT NOT NULL,
    model        TEXT NOT NULL,
    dim          INTEGER NOT NULL,
    vector       BLOB NOT NULL,            -- float32 little-endian
    created_at   TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (content_hash, model, dim)
);
