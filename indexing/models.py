"""In-memory dataclasses passed between pipeline stages."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


@dataclass(slots=True)
class FilingMeta:
    """Parsed header metadata for one filing."""

    filing_id: str          # filename stem, e.g. AAPL_10K_2024Q3_2024-11-01
    ticker: str
    company: str | None
    form_type: str          # normalized: '10-K' | '10-Q'
    filing_date: str | None
    report_period: str | None
    quarter: str | None     # reconciled header/filename; may be None
    cik: str | None
    url: str | None
    source_path: str


@dataclass(slots=True)
class ParsedFiling:
    meta: FilingMeta
    body: str               # cleaned body (XBRL stripped, whitespace normalized)

    @property
    def content_sha(self) -> str:
        return hashlib.sha256(self.body.encode()).hexdigest()


@dataclass(slots=True)
class ItemMark:
    """A detected SEC Item header within the body."""

    offset: int             # char offset of the match start in the body
    item_no: str            # e.g. '1', '1A', '7A'
    title: str
    is_toc: bool = False    # table-of-contents row, not a real section start


@dataclass(slots=True)
class PageMark:
    """A detected inline page footer."""

    offset: int
    page: int


@dataclass(slots=True)
class Segment:
    """A section unit of the body, optionally page-tagged."""

    text: str
    char_start: int
    char_end: int
    section: str | None     # e.g. 'Item 1A — Risk Factors'
    page_start: int | None  # best-effort; often None


@dataclass(slots=True)
class Chunk:
    filing_id: str
    chunk_index: int
    chunk_text: str
    char_start: int
    char_end: int
    token_count: int
    section: str | None
    page: int | None
    is_table: bool
    chunk_config: str
    context_blurb: str | None = None
    prev_chunk_id: str | None = None
    next_chunk_id: str | None = None
    _content_hash: str | None = field(default=None, repr=False)

    @property
    def chunk_id(self) -> str:
        return f"{self.filing_id}:{self.chunk_index}"

    @property
    def content_hash(self) -> str:
        if self._content_hash is None:
            self._content_hash = hashlib.sha256(self.chunk_text.encode()).hexdigest()
        return self._content_hash
