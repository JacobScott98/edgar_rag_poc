"""Stage 2 — segment a cleaned body into section units, with best-effort pages.

Sections (SEC Item headers) are the load-bearing structural unit and drive both
chunk boundaries and the contextualization scope. Pages are best-effort: footer
formats are heterogeneous across issuers and many filings yield no reliable
sequence, so page is allowed to be None and chunking never depends on it.
"""

from __future__ import annotations

import regex as re

from .config import ChunkingCfg
from .models import FilingMeta, ItemMark, PageMark, Segment

# --- Item headers ----------------------------------------------------------
# Inline section start: `Item 7A. Management's Discussion ...`. Requiring the
# trailing period AND a capital-letter title excludes:
#   - pipe TOC rows  (`Item 1. | Business | 1` -> '|' fails the title group)
#   - prose references (`...in Part II, Item 7 of this Form` -> no period)
# Real-section styles seen across the corpus:
#   - glued period: `Item 1. BusinessCompany Background...`     (AAPL, JPM, KO)
#   - piped period: `Item 1. | Business\nThis Annual Report...` (AMZN)
#   - em-dash:      `Item 1 — FINANCIAL STATEMENTS`             (JNJ)
#   - tight dash:   `Item 1—BusinessCostco Wholesale...`        (COST)
# So the number/title separator is a period or a dash, and a `|` may follow. We
# deliberately do NOT anchor on \b before "Item" (footers/part headers glue onto
# it: `...Form 10-K | 20Item 7`, `PART IItem 1`). The separator requirement
# excludes prose references (`Item 1A of Part I` has neither). The quote
# lookbehind drops quoted references (`section titled "Item 1A-Risk Factors"`).
_ITEM_INLINE = re.compile(
    r"(?<![“”\"'])(?i:item)\s+(\d{1,2}[A-Z]?)\s*[.—–-]\s*"
    r"\|?[ \t]*([A-Z][^\n|]{0,90})"
)

# A TOC row is `Item 1. | Business | 5` — i.e. the line ends in `| <page>`.
_TOC_LINE = re.compile(r"\|\s*\d{1,3}\s*$")

# Canonical labels for the common 10-K / 10-Q items (best-effort prettifying).
_CANON = {
    "1": "Business",
    "1A": "Risk Factors",
    "2": "Properties",
    "3": "Legal Proceedings",
    "7": "MD&A",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements",
}


def _clean_title(raw: str) -> str:
    """Trim a captured heading that runs into the following (glued) prose.

    Section titles glue straight onto body text (`Risk FactorsThe Company...`),
    so cut at the first camelCase boundary (lower→upper) and at sentence marks.
    """
    t = raw.strip()
    # Glue boundaries where a header runs into body text:
    #   camelCase:    `FactorsThe`            -> `Factors`
    #   ALLCAPS->Mixed: `PROCEDURESDisclosure` -> `PROCEDURES`
    m = re.search(r"[a-z][A-Z]|[A-Z]{2}\K[A-Z][a-z]", t)
    if m and m.start() >= 3:
        cut = m.start() + 1 if re.match(r"[a-z][A-Z]", t[m.start():]) else m.start()
        t = t[:cut]
    t = re.split(r"[.;]", t)[0]
    return t[:70].strip().rstrip(" .")


def _item_key(item_no: str) -> tuple[int, str]:
    m = re.match(r"(\d+)([A-Z]?)", item_no)
    return (int(m.group(1)), m.group(2) or "")


def detect_item_marks(body: str) -> list[ItemMark]:
    """All inline Item matches, in document order. TOC rows (line ends in a page
    number) are flagged here; references/duplicates are dropped later by
    `_section_boundaries`."""
    raw: list[ItemMark] = []
    for m in _ITEM_INLINE.finditer(body):
        nl = body.find("\n", m.start())
        line = body[m.start() : nl if nl != -1 else m.start() + 150]
        raw.append(
            ItemMark(
                offset=m.start(),
                item_no=m.group(1),
                title=_clean_title(m.group(2)),
                is_toc=bool(_TOC_LINE.search(line)),
            )
        )
    raw.sort(key=lambda x: x.offset)
    return raw


def _section_boundaries(marks: list[ItemMark]) -> list[ItemMark]:
    """Keep marks that form the canonical SEC item progression.

    Real sections appear once, in increasing item order. A drop back to a low
    item number is a new Part (10-Qs have Part I items 1-4 then Part II items
    1, 1A, ...). Anything else (prose references, stray duplicates) breaks the
    progression and is dropped.
    """
    kept: list[ItemMark] = []
    last: tuple[int, str] | None = None
    for mk in marks:
        if mk.is_toc:
            continue
        k = _item_key(mk.item_no)
        is_part_restart = last is not None and k[0] <= 2 and last[0] >= 5
        if last is None or k > last or is_part_restart:
            kept.append(mk)
            last = k
        else:
            mk.is_toc = True
    return kept


def _label(mk: ItemMark, form_type: str) -> str:
    # Prefer the filing's own heading (accurate for both 10-K and 10-Q, whose
    # item numbers mean different things); fall back to a canonical label only
    # when the captured title is empty/too short.
    part = "Item " + mk.item_no
    name = mk.title if len(mk.title) >= 3 else _CANON.get(mk.item_no, "")
    return f"{part} — {name}".rstrip(" —")


# --- Pages -----------------------------------------------------------------
# High-confidence footer: anything ending `Form 10-K | 23` or `Form 10-K |  | 43`
# (style A pipe + style B slash/empty-cell). Requiring "Form 10-[KQ]" keeps this
# from matching TOC rows or arbitrary `| number` tables.
# No trailing \b: page numbers glue onto following prose (`Form 10-K | 1Services`),
# which a word boundary would reject (same gotcha as the Item headers).
_PAGE_HI = re.compile(r"Form\s+10-[KQ]\s*\|(?:\s*\|)?\s*(\d{1,3})")


def detect_pages(body: str) -> list[PageMark]:
    marks = [PageMark(offset=m.start(), page=int(m.group(1))) for m in _PAGE_HI.finditer(body)]
    marks.sort(key=lambda x: x.offset)
    # Trust only a roughly-monotonic sequence; otherwise discard (page=None).
    monotonic = [m for i, m in enumerate(marks) if i == 0 or m.page >= marks[i - 1].page]
    if len(monotonic) < 3:
        return []
    return monotonic


def page_for_offset(offset: int, marks: list[PageMark]) -> int | None:
    """The page a char offset sits on = the page of the first footer after it."""
    if not marks:
        return None
    for m in marks:
        if m.offset >= offset:
            return m.page
    return marks[-1].page + 1  # past the last footer


def segment(body: str, meta: FilingMeta, cfg: ChunkingCfg) -> tuple[list[Segment], list[PageMark]]:
    """Return (section segments, page marks). Page marks are passed to chunking
    so each chunk gets a best-effort page tag."""
    page_marks = detect_pages(body) if cfg.segmentation.by_page else []

    if not cfg.segmentation.by_section:
        seg = Segment(text=body, char_start=0, char_end=len(body), section=None,
                      page_start=page_for_offset(0, page_marks))
        return [seg], page_marks

    marks = detect_item_marks(body)
    boundaries = _section_boundaries(marks)

    segments: list[Segment] = []
    # Front matter (cover + TOC) before the first real section.
    first = boundaries[0].offset if boundaries else len(body)
    if first > 0:
        segments.append(
            Segment(text=body[:first], char_start=0, char_end=first, section=None,
                    page_start=page_for_offset(0, page_marks))
        )
    for i, mk in enumerate(boundaries):
        start = mk.offset
        end = boundaries[i + 1].offset if i + 1 < len(boundaries) else len(body)
        segments.append(
            Segment(text=body[start:end], char_start=start, char_end=end,
                    section=_label(mk, meta.form_type),
                    page_start=page_for_offset(start, page_marks))
        )
    return segments, page_marks
