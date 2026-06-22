"""Offset-overlap relevance — makes the retrieval eval robust to re-chunking.

The gold set is snapshotted as character spans per question (eval/gold_spans.json,
written by eval.snapshot_gold_spans). A retrieved chunk is "relevant" iff its
[char_start, char_end] in the CURRENT chunking overlaps a gold span of the SAME
filing by at least `min_overlap_frac` of the shorter interval.

The trick: we translate the offset world back into the chunk_id-set world the
existing metrics (eval/metrics.py) already score. Each gold span gets a synthetic
id ("s0", "s1", ...); we rewrite the retriever's ranked chunk_id list into a ranked
list of span-ids (deduped — a gold span is credited at the rank it FIRST appears,
later chunks hitting it become non-gold filler so they don't earn nDCG gain twice).
The gold set is the set of all span-ids. metrics.recall_at_k/ndcg_at_k/mrr then run
unchanged, and recall's denominator is naturally |distinct gold spans|.
"""

from __future__ import annotations

# offsets: chunk_id -> (filing_id, char_start, char_end)
Offsets = dict[str, tuple[str, int, int]]
# a gold span: (filing_id, start, end)
Span = tuple[str, int, int]


def overlap_frac(a0: int, a1: int, b0: int, b1: int) -> float:
    """Intersection length as a fraction of the shorter interval (0..1)."""
    inter = max(0, min(a1, b1) - max(a0, b0))
    shorter = min(a1 - a0, b1 - b0)
    return inter / shorter if shorter > 0 else 0.0


def spans_overlap(a0: int, a1: int, b0: int, b1: int, min_frac: float = 0.5) -> bool:
    return overlap_frac(a0, a1, b0, b1) >= min_frac


def _span_ids(spans: list) -> list[str]:
    return [f"s{i}" for i in range(len(spans))]


def map_ranked_to_spans(
    ranked_ids: list[str],
    q_spans: list,
    offsets: Offsets,
    min_frac: float = 0.5,
) -> tuple[list[str], set[str]]:
    """Rewrite ranked chunk_ids -> ranked span-id tokens, and return the gold set.

    Returns (ranked_tokens, gold) where gold = {all span ids}. A chunk that covers
    a not-yet-seen gold span emits that span's id at its rank; a chunk that hits
    nothing new emits a unique non-gold filler token (preserving rank position so
    nDCG/MRR discounting stays correct).
    """
    gold = set(_span_ids(q_spans))
    ranked: list[str] = []
    seen: set[str] = set()
    filler = 0
    for cid in ranked_ids:
        off = offsets.get(cid)
        new_hits: list[str] = []
        if off is not None:
            fid, cs, ce = off
            for i, sp in enumerate(q_spans):
                sid = f"s{i}"
                if sid in seen:
                    continue
                gfid, gs, ge = sp
                if fid == gfid and spans_overlap(cs, ce, gs, ge, min_frac):
                    new_hits.append(sid)
        if new_hits:
            for sid in new_hits:
                seen.add(sid)
                ranked.append(sid)
        else:
            ranked.append(f"_f{filler}")
            filler += 1
    return ranked, gold


def expanded_span_hits(
    expanded_ids, q_spans: list, offsets: Offsets, min_frac: float = 0.5
) -> set[str]:
    """Which gold span-ids are covered anywhere in the (unordered) expanded set."""
    hit: set[str] = set()
    for cid in expanded_ids:
        off = offsets.get(cid)
        if off is None:
            continue
        fid, cs, ce = off
        for i, sp in enumerate(q_spans):
            gfid, gs, ge = sp
            if fid == gfid and spans_overlap(cs, ce, gs, ge, min_frac):
                hit.add(f"s{i}")
    return hit


def _selftest() -> None:
    # gold span: filing A chars [100,200]; filing B chars [500,600]
    spans = [["A", 100, 200], ["B", 500, 600]]
    offsets = {
        "c1": ("A", 90, 210),    # covers span A fully -> overlap 1.0
        "c2": ("A", 100, 200),   # exact span A
        "c3": ("A", 195, 260),   # clips A by 5/65 -> < 0.5, not relevant
        "c4": ("B", 500, 600),   # exact span B
        "c5": ("C", 0, 100),     # wrong filing
    }
    # rank: [c1 (A), c3 (miss), c4 (B)] -> ranked tokens [s0, _f0, s1]
    ranked, gold = map_ranked_to_spans(["c1", "c3", "c4"], spans, offsets)
    assert gold == {"s0", "s1"}, gold
    assert ranked == ["s0", "_f0", "s1"], ranked

    # duplicate hit on same span -> second is filler (no double gain)
    ranked, _ = map_ranked_to_spans(["c1", "c2", "c4"], spans, offsets)
    assert ranked == ["s0", "_f0", "s1"], ranked

    # wrong filing never counts
    ranked, _ = map_ranked_to_spans(["c5", "c4"], spans, offsets)
    assert ranked == ["_f0", "s1"], ranked

    # partial below threshold -> filler
    ranked, _ = map_ranked_to_spans(["c3"], spans, offsets)
    assert ranked == ["_f0"], ranked

    # expanded hits are unordered set
    assert expanded_span_hits(["c4", "c1"], spans, offsets) == {"s0", "s1"}
    assert expanded_span_hits(["c3"], spans, offsets) == set()

    assert overlap_frac(0, 100, 50, 150) == 0.5
    assert spans_overlap(0, 100, 50, 150, 0.5)
    assert not spans_overlap(0, 100, 90, 150, 0.5)
    print("relevance self-test passed")


if __name__ == "__main__":
    _selftest()
