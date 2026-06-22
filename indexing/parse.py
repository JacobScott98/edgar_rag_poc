"""Stage 1 — parse a raw filing into typed metadata + a cleaned body.

Handles three corpus realities (see final_design.md §1):
  1. A clean `Field: value` header terminated by a line of 60 '=' chars.
  2. An iXBRL taxonomy junk block at the top of the body that must be stripped.
  3. The header's Quarter field is unreliable (a 10-K may be tagged a quarter,
     some omit it) — we reconcile against the filename, which also encodes it.
"""

from __future__ import annotations

from pathlib import Path

import regex as re

from .models import FilingMeta, ParsedFiling

# Separator is exactly 60 '=' on its own line in every file.
_SEPARATOR = re.compile(r"^={60}\s*$", re.M)

# Header lines look like `Field Name: value`.
_HEADER_LINE = re.compile(r"^([A-Za-z /]+):\s*(.*)$")

# Filename: {TICKER}_{10K|10Q}_{YYYYQn}?_{YYYY-MM-DD}_full.txt  (Qn optional)
_FILENAME = re.compile(
    r"^(?P<ticker>[A-Z.\-]+)_(?P<form>10[KQ])"
    r"(?:_(?P<quarter>\d{4}Q\d))?"
    r"_(?P<date>\d{4}-\d{2}-\d{2})_full$"
)

# iXBRL junk tokens that dominate the block right after the separator. We strip
# everything before the first strong prose anchor, then scrub inline survivors.
_XBRL_TOKEN = re.compile(
    r"(https?://[^\s]*fasb\.org[^\s]*"
    r"|https?://xbrl\.[^\s]*"
    r"|\b(?:xbrli|us-gaap|dei|iso4217|country|srt|utr)[:\-][^\s]*"
    r"|\b[a-z]{2,6}:[A-Z][A-Za-z]+Member\b)"
)

# First real structural anchor in a 10-K/10-Q body. Every filing opens with a
# cover page containing the SEC commission line (or, failing that, "FORM 10-K")
# *before* any narrative, so the first occurrence reliably marks where the iXBRL
# junk block ends. "UNITED STATES" is often glued to "SECURITIES" (no space), so
# we allow zero-width between them and keep it when present.
_PROSE_ANCHOR = re.compile(
    r"((?:UNITED\s+STATES\s*)?SECURITIES\s+AND\s+EXCHANGE\s+COMMISSION"
    r"|\bFORM\s+10-[KQ]\b)",
    re.I,
)

# Junk blocks can be very large (JPM's is ~223 KB); scan this far in for the
# anchor before giving up.
_ANCHOR_SCAN_LIMIT = 400_000


def _normalize_form(raw: str | None, fname_form: str | None) -> str:
    """`10-K (Annual Report)` / `10K` → `10-K`."""
    src = (raw or "") + " " + (fname_form or "")
    if re.search(r"10[\-\s]?K", src, re.I):
        return "10-K"
    if re.search(r"10[\-\s]?Q", src, re.I):
        return "10-Q"
    return (raw or "unknown").strip()


def _parse_header(header: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in header.splitlines():
        m = _HEADER_LINE.match(line.strip())
        if m:
            fields[m.group(1).strip().lower()] = m.group(2).strip()
    return fields


def _strip_xbrl(body: str) -> str:
    """Drop the leading taxonomy block, then scrub any inline survivors."""
    anchor = _PROSE_ANCHOR.search(body[:_ANCHOR_SCAN_LIMIT])
    if anchor:
        body = body[anchor.start():]
    # Belt-and-suspenders: taxonomy tokens also appear glued mid-body.
    body = _XBRL_TOKEN.sub(" ", body)
    return body


def _clean_whitespace(body: str) -> str:
    body = body.replace("\r\n", "\n").replace("\r", "\n")
    body = body.replace("\xa0", " ").replace("​", "")  # nbsp, zero-width
    body = re.sub(r"[ \t]+", " ", body)           # collapse runs of spaces/tabs
    body = re.sub(r"\n{3,}", "\n\n", body)         # cap blank-line runs
    return body.strip()


def parse_file(path: str | Path) -> ParsedFiling:
    path = Path(path)
    filing_id = path.stem  # strips only the final .txt -> ..._full
    if filing_id.endswith("_full"):
        filing_id = filing_id  # keep stem as-is for stable ids
    text = path.read_text(encoding="utf-8", errors="replace")

    m = _SEPARATOR.search(text)
    if m:
        header_raw, body_raw = text[: m.start()], text[m.end():]
    else:
        # Defensive: no separator → treat first 15 lines as header.
        lines = text.splitlines()
        header_raw = "\n".join(lines[:15])
        body_raw = "\n".join(lines[15:])

    fields = _parse_header(header_raw)
    fn = _FILENAME.match(path.stem)
    fn_ticker = fn.group("ticker") if fn else None
    fn_form = fn.group("form") if fn else None
    fn_quarter = fn.group("quarter") if fn else None
    fn_date = fn.group("date") if fn else None

    meta = FilingMeta(
        filing_id=path.stem,
        ticker=fields.get("ticker") or fn_ticker or "UNKNOWN",
        company=fields.get("company"),
        form_type=_normalize_form(fields.get("filing type"), fn_form),
        filing_date=fields.get("filing date") or fn_date,
        report_period=fields.get("report period"),
        # Prefer the filename quarter (matches the filing cadence); fall back to
        # the header value which is sometimes mis-tagged on 10-Ks.
        quarter=fn_quarter or fields.get("quarter") or None,
        cik=fields.get("cik"),
        url=fields.get("url"),
        source_path=str(path),
    )

    body = _clean_whitespace(_strip_xbrl(body_raw))
    return ParsedFiling(meta=meta, body=body)
