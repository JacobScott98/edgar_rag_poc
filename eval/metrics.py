"""Ranking metrics for retrieval eval: recall@k, nDCG@k, MRR.

Binary relevance — a retrieved chunk is relevant iff its chunk_id is in the
question's gold set. Definitions match final_design.md §5.1:

  recall@k = |retrieved[:k] ∩ gold| / |gold|
  nDCG@k   = DCG@k / IDCG@k, gain=1 for a gold hit, discount 1/log2(rank+1)
  MRR      = 1 / rank of the first gold hit (0 if none retrieved)

A single-gold question (single-fact / table-lookup) reduces recall@k to a hit
test and nDCG@k to a rank-discount of that one hit; multi-gold questions
(cross-period / cross-company) are where graded recall and nDCG ordering bite.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def recall_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    found = sum(1 for c in ranked[:k] if c in gold)
    return found / len(gold)


def ndcg_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    dcg = 0.0
    for i, c in enumerate(ranked[:k]):
        if c in gold:
            dcg += 1.0 / math.log2(i + 2)  # i is 0-based -> rank i+1 -> log2(rank+1)
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def mrr(ranked: Sequence[str], gold: set[str]) -> float:
    for i, c in enumerate(ranked):
        if c in gold:
            return 1.0 / (i + 1)
    return 0.0


def score_one(ranked: Sequence[str], gold: set[str], k: int) -> dict[str, float]:
    """All three metrics for a single question's ranked chunk_id list."""
    return {
        f"recall@{k}": recall_at_k(ranked, gold, k),
        f"ndcg@{k}": ndcg_at_k(ranked, gold, k),
        "mrr": mrr(ranked, gold),
    }


# ---------------------------------------------------------------------------
# Set-based citation metrics (app-level eval)
#
# The answer cites a SET of chunks (via inline [n] markers mapped back to the
# retrieved sources); order doesn't matter. Precision rewards citing the right
# chunks, recall rewards citing all the gold chunks, F1 is their harmonic mean.
# An empty cited set scores 0 across the board (an answer with no citations
# supports nothing); an empty gold set is treated as undefined -> 0.
# ---------------------------------------------------------------------------


def citation_scores(cited: set[str], gold: set[str]) -> dict[str, float]:
    if not cited or not gold:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    tp = len(cited & gold)
    precision = tp / len(cited)
    recall = tp / len(gold)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _selftest() -> None:
    """Hand-checked cases — run with `python -m eval.metrics`."""
    k = 10
    # single gold at rank 1 -> all perfect
    r = score_one(["a", "b", "c"], {"a"}, k)
    assert r["recall@10"] == 1.0, r
    assert r["mrr"] == 1.0, r
    assert abs(r["ndcg@10"] - 1.0) < 1e-9, r

    # single gold at rank 3 -> recall hit, mrr=1/3, ndcg=1/log2(4)
    r = score_one(["x", "y", "a"], {"a"}, k)
    assert r["recall@10"] == 1.0, r
    assert abs(r["mrr"] - 1 / 3) < 1e-9, r
    assert abs(r["ndcg@10"] - (1 / math.log2(4))) < 1e-9, r

    # gold not retrieved -> all zero
    r = score_one(["x", "y", "z"], {"a"}, k)
    assert r == {"recall@10": 0.0, "ndcg@10": 0.0, "mrr": 0.0}, r

    # two gold, both retrieved at ranks 1 and 2 -> recall 1.0, ndcg 1.0
    r = score_one(["a", "b", "c"], {"a", "b"}, k)
    assert r["recall@10"] == 1.0, r
    assert abs(r["ndcg@10"] - 1.0) < 1e-9, r
    assert r["mrr"] == 1.0, r

    # two gold, only one retrieved (rank 2) -> recall 0.5, mrr 1/2,
    # ndcg = (1/log2(3)) / (1/log2(2) + 1/log2(3))
    r = score_one(["x", "a", "y"], {"a", "b"}, k)
    assert abs(r["recall@10"] - 0.5) < 1e-9, r
    assert abs(r["mrr"] - 0.5) < 1e-9, r
    exp = (1 / math.log2(3)) / (1 / math.log2(2) + 1 / math.log2(3))
    assert abs(r["ndcg@10"] - exp) < 1e-9, r

    # k truncation: gold beyond k -> miss
    r = score_one(["x"] * 10 + ["a"], {"a"}, k)
    assert r["recall@10"] == 0.0, r
    assert abs(r["mrr"] - 1 / 11) < 1e-9, r  # mrr is not truncated to k

    # citation scores: 2 cited, 1 correct -> precision 1/2, recall 1/1, f1 2/3
    c = citation_scores({"a", "x"}, {"a"})
    assert abs(c["precision"] - 0.5) < 1e-9, c
    assert c["recall"] == 1.0, c
    assert abs(c["f1"] - 2 / 3) < 1e-9, c
    # perfect citation
    c = citation_scores({"a", "b"}, {"a", "b"})
    assert c == {"precision": 1.0, "recall": 1.0, "f1": 1.0}, c
    # empty cited or empty gold -> all zero
    assert citation_scores(set(), {"a"}) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert citation_scores({"a"}, set()) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    print("metrics self-test passed")


if __name__ == "__main__":
    _selftest()
