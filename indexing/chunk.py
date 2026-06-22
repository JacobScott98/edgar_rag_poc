"""Stage 3 — token-based chunking within sections, keeping tables intact.

Within each section we alternate between prose regions (token-windowed with
overlap) and pipe-table blocks (emitted whole so a table is never cut mid-row).
Chunks carry the structural metadata (section, best-effort page, char offsets,
prev/next links, content_hash) that downstream stages and context expansion rely
on.
"""

from __future__ import annotations

from .config import ChunkingCfg
from .models import Chunk, FilingMeta, PageMark, Segment
from .segment import page_for_offset
from .tokenizer import Tokenizer

# (char_start, char_end, is_table) regions relative to a segment's text.
_Region = tuple[int, int, bool]


def _table_regions(text: str, min_rows: int) -> list[_Region]:
    """Partition text into alternating prose / pipe-table regions.

    A table block is a run of >= min_rows consecutive newline-separated lines
    that each contain a '|'. Isolated single pipe-lines (e.g. page footers) stay
    prose, so they never form spurious one-row "tables".
    """
    lines = text.splitlines(keepends=True)
    if not lines:
        return [(0, len(text), False)]

    spans: list[tuple[int, int, bool]] = []
    pos = 0
    for ln in lines:
        spans.append((pos, pos + len(ln), "|" in ln))
        pos += len(ln)

    is_table = [False] * len(spans)
    i = 0
    while i < len(spans):
        if spans[i][2]:
            j = i
            while j < len(spans) and spans[j][2]:
                j += 1
            if j - i >= min_rows:
                for k in range(i, j):
                    is_table[k] = True
            i = j
        else:
            i += 1

    regions: list[_Region] = []
    i = 0
    while i < len(spans):
        t = is_table[i]
        start = spans[i][0]
        j = i
        while j < len(spans) and is_table[j] == t:
            j += 1
        regions.append((start, spans[j - 1][1], t))
        i = j
    return regions


def _merge_tiny_tail(
    spans: list[tuple[int, int]], text: str, tok: Tokenizer, min_tokens: int
) -> list[tuple[int, int]]:
    """Fold a trailing window smaller than min_tokens back into its predecessor."""
    if len(spans) <= 1:
        return spans
    last = spans[-1]
    if tok.count(text[last[0] : last[1]]) < min_tokens:
        prev = spans[-2]
        return spans[:-2] + [(prev[0], last[1])]
    return spans


def _split_segment(
    seg: Segment, cfg: ChunkingCfg, tok: Tokenizer
) -> list[tuple[str, int, int, bool]]:
    """Yield (text, abs_start, abs_end, is_table) pieces for one section.

    Prose is token-windowed (with overlap); table blocks are emitted whole. Small
    *adjacent, non-overlapping* units are then packed together up to chunk_tokens
    so we don't emit a swarm of tiny cover-page / one-row-table fragments.
    """
    # 1) raw units as (rel_start, rel_end, is_table) within seg.text
    raw: list[tuple[int, int, bool]] = []
    for rs, re_, is_tab in _table_regions(seg.text, cfg.tables.min_rows):
        region = seg.text[rs:re_]
        if not region.strip():
            continue
        if is_tab and cfg.tables.keep_intact:
            oversize = tok.count(region) > cfg.chunk_tokens
            if not oversize or cfg.tables.oversize_policy == "own_chunk":
                raw.append((rs, re_, True))
                continue
            # hard_split policy on an oversized table: window it like prose.
            for a, b in tok.split_spans(region, cfg.chunk_tokens, cfg.overlap_tokens):
                raw.append((rs + a, rs + b, True))
            continue
        spans = tok.split_spans(region, cfg.chunk_tokens, cfg.overlap_tokens)
        spans = _merge_tiny_tail(spans, region, tok, cfg.min_chunk_tokens)
        for a, b in spans:
            if seg.text[rs + a : rs + b].strip():
                raw.append((rs + a, rs + b, False))

    # 2) greedily pack small adjacent units (no overlap, both within budget)
    packed: list[tuple[int, int, bool, int]] = []  # (start, end, is_table, tokens)
    for s, e, is_tab in raw:
        tc = tok.count(seg.text[s:e])
        if packed:
            ps, pe, pt, ptc = packed[-1]
            contiguous = pe == s
            both_fit = ptc <= cfg.chunk_tokens and tc <= cfg.chunk_tokens
            if contiguous and both_fit and ptc + tc <= cfg.chunk_tokens:
                packed[-1] = (ps, e, pt and is_tab, ptc + tc)
                continue
        packed.append((s, e, is_tab, tc))

    base = seg.char_start
    return [(seg.text[s:e], base + s, base + e, t) for s, e, t, _ in packed]


def chunk_segments(
    meta: FilingMeta,
    segments: list[Segment],
    page_marks: list[PageMark],
    cfg: ChunkingCfg,
    tok: Tokenizer,
) -> list[Chunk]:
    cfg_hash = cfg.config_hash()
    chunks: list[Chunk] = []
    idx = 0
    for seg in segments:
        for text, start, end, is_table in _split_segment(seg, cfg, tok):
            page = page_for_offset(start, page_marks) if page_marks else seg.page_start
            chunks.append(
                Chunk(
                    filing_id=meta.filing_id,
                    chunk_index=idx,
                    chunk_text=text,
                    char_start=start,
                    char_end=end,
                    token_count=tok.count(text),
                    section=seg.section,
                    page=page,
                    is_table=is_table,
                    chunk_config=cfg_hash,
                )
            )
            idx += 1

    for i, c in enumerate(chunks):
        c.prev_chunk_id = chunks[i - 1].chunk_id if i > 0 else None
        c.next_chunk_id = chunks[i + 1].chunk_id if i < len(chunks) - 1 else None
    return chunks
