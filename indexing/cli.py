"""CLI for the indexing pipeline.

    python -m indexing.cli ingest        # parse->segment->chunk->SQLite  (no API cost)
    python -m indexing.cli contextualize # Gemini Flash-Lite blurbs       (OpenRouter $)
    python -m indexing.cli index         # Voyage embed + Qdrant upsert   (Voyage $)
    python -m indexing.cli run           # all of the above end to end
    python -m indexing.cli inspect --filing AAPL_10K_2024Q3
    python -m indexing.cli stats         # counts, cache hit rates, cost estimate

--limit / --glob restrict to a sample for cheap validation before a full run.
"""

from __future__ import annotations

import os

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from . import cost
from .config import DEFAULT_CONFIG_PATH, AppConfig, load_config
from .pipeline import Pipeline, corpus_files

# Pick up secrets from a .env in the repo root (or any parent of the cwd).
load_dotenv()


def _require_env(cfg: AppConfig, *envs: str) -> None:
    missing = [e for e in envs if not os.environ.get(e)]
    if missing:
        console.print(f"[red]missing required env var(s):[/] {', '.join(missing)}")
        console.print("set them (e.g. in a .env you `source`) before this stage.")
        raise typer.Exit(1)

app = typer.Typer(add_completion=False, help="EDGAR RAG indexing pipeline")
console = Console()

CONFIG = typer.Option(str(DEFAULT_CONFIG_PATH), "--config", "-c", help="Path to config.yaml")
LIMIT = typer.Option(None, "--limit", "-n", help="Only the first N filings")
GLOB = typer.Option(None, "--glob", "-g", help="Filename glob, e.g. 'AAPL_*'")


@app.command()
def ingest(config: str = CONFIG, limit: int = LIMIT, glob: str = GLOB,
           force: bool = typer.Option(False, help="Re-chunk even if unchanged")):
    """Parse, clean, segment and chunk into SQLite. No API cost."""
    cfg = load_config(config)
    pipe = Pipeline(cfg)
    files = corpus_files(cfg, glob, limit)
    rows = pipe.ingest(files, force=force)
    done = sum(1 for r in rows if not r["skipped"])
    skipped = sum(1 for r in rows if r["skipped"])
    total = sum(r["chunks"] for r in rows)
    console.print(f"[green]ingested[/] {done} filings ({skipped} unchanged/skipped), "
                  f"{total} chunks → {cfg.storage.sqlite.path}")


@app.command()
def contextualize(config: str = CONFIG, limit: int = LIMIT, glob: str = GLOB):
    """Generate section-scoped context blurbs (OpenRouter)."""
    cfg = load_config(config)
    _require_env(cfg, cfg.models.contextualizer.api_key_env)
    pipe = Pipeline(cfg)
    fids = [r["filing_id"] for r in pipe.ingest(corpus_files(cfg, glob, limit))]
    res = pipe.contextualize(fids)
    console.print(f"[green]contextualized[/] {res['total']} chunks "
                  f"({res['cache_hits']} cache hits, {res['api_calls']} API calls)")


@app.command()
def index(config: str = CONFIG, limit: int = LIMIT, glob: str = GLOB,
          recreate: bool = typer.Option(False, help="Wipe + rebuild the collection")):
    """Embed (Voyage) and upsert into Qdrant (dense + BM25 sparse)."""
    cfg = load_config(config)
    _require_env(cfg, cfg.models.embedding.api_key_env)
    pipe = Pipeline(cfg)
    fids = [r["filing_id"] for r in pipe.ingest(corpus_files(cfg, glob, limit))]
    res = pipe.index(fids, recreate=recreate)
    console.print(f"[green]indexed[/] {res['upserted']} points "
                  f"(embedded {res['embedded']}, {res['cache_hits']} vector-cache hits) "
                  f"→ {cfg.qdrant_collection}")


@app.command()
def run(config: str = CONFIG, limit: int = LIMIT, glob: str = GLOB,
        recreate: bool = typer.Option(False, help="Wipe + rebuild the collection"),
        force: bool = typer.Option(False, help="Re-chunk even if unchanged")):
    """End-to-end: ingest → contextualize → embed → Qdrant."""
    cfg = load_config(config)
    _require_env(cfg, cfg.models.contextualizer.api_key_env, cfg.models.embedding.api_key_env)
    files = corpus_files(cfg, glob, limit)
    console.print(f"running full pipeline on {len(files)} filings…")
    res = Pipeline(cfg).run(files, recreate=recreate, force=force)
    console.print(res)


@app.command()
def inspect(filing: str = typer.Option(..., "--filing", "-f", help="filing_id or prefix"),
            config: str = CONFIG, chunks: int = typer.Option(6, help="sample chunks to show")):
    """Show parse/segment/chunk results for one filing."""
    cfg = load_config(config)
    pipe = Pipeline(cfg)
    fids = [f for f in pipe.store.all_filing_ids() if f.startswith(filing)]
    if not fids:
        # not yet ingested → ingest just this one on the fly
        matches = corpus_files(cfg, f"{filing}*", None)
        if not matches:
            console.print(f"[red]no filing matching[/] {filing}")
            raise typer.Exit(1)
        pipe.ingest_file(matches[0], force=True)
        fids = [f for f in pipe.store.all_filing_ids() if f.startswith(filing)]
    fid = fids[0]
    meta = pipe.store.get_meta(fid)
    cs = pipe.store.chunks_for_filing(fid)
    console.print(f"[bold]{fid}[/]  {meta.company} · {meta.form_type} · "
                  f"period {meta.report_period} · quarter {meta.quarter}")
    secs = sorted({c.section for c in cs if c.section})
    console.print(f"chunks: {len(cs)} | sections: {len(secs)} | "
                  f"tables: {sum(c.is_table for c in cs)} | "
                  f"pages: {'yes' if any(c.page for c in cs) else 'none'}")
    for s in secs:
        console.print(f"  · {s}", style="dim")
    t = Table("idx", "tok", "tbl", "page", "section", "text")
    for c in cs[:chunks]:
        t.add_row(str(c.chunk_index), str(c.token_count), "T" if c.is_table else "",
                  str(c.page or "-"), (c.section or "-")[:28],
                  c.chunk_text[:60].replace("\n", " "))
    console.print(t)


@app.command()
def stats(config: str = CONFIG):
    """Counts, cache hit rates, and a rough contextualization/embed cost estimate."""
    cfg = load_config(config)
    pipe = Pipeline(cfg)
    c = pipe.store.counts()
    est = cost.estimate(pipe.store)
    t = Table("metric", "value")
    for k, v in c.items():
        t.add_row(k, str(v))
    t.add_row("chunk tokens", f"{est['chunk_tokens']/1e6:.1f}M")
    need_ctx = c["chunks"] - c["chunks_with_blurb"]
    need_vec = c["chunks"] - c["vector_cache"]
    t.add_row("chunks needing contextualization", str(max(0, need_ctx)))
    t.add_row("chunks needing embedding", str(max(0, need_vec)))
    t.add_row("est. contextualize cost (full)", f"${est['ctx_cost']:.2f}")
    t.add_row("est. embed cost (full)", f"${est['embed_cost']:.2f}")
    console.print(t)
    qd = cfg.qdrant_collection
    console.print(f"qdrant collection: [cyan]{qd}[/]  (start: docker compose up -d)")


if __name__ == "__main__":
    app()
