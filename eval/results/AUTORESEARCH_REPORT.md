# EDGAR RAG — Autoresearch Iteration Report

A Karpathy-style iteration loop over the retrieval stack, run on a representative
**36-filing subset (71 retrieval questions)** scored with an **offset-overlap**
relevance metric (robust to re-chunking). Win rule: **recall@10 primary, ndcg@10
tiebreak**. All runs are rows in `eval/results/leaderboard.csv` (with a `notes`
column); per-run cost estimates in `eval/experiments/cost_log.csv`.

> **Scope caveat (by design):** sweeps were subset-only with **no full-corpus
> confirmation** (cost decision). Headline numbers below are subset numbers and
> rank variants reliably, but absolute recall is inflated vs the full 246-filing
> corpus (fewer distractors). A full-corpus confirm is a user-triggered follow-up
> (see *Promotion* below).

## Full-corpus confirmation (ran after promotion)

The winner was rebuilt on all 246 filings and scored on all 194 questions vs the
recorded full baseline — the subset rankings **held**, but magnitude was overstated:

| config (FULL corpus, 194 q) | recall@10 | ndcg@10 | mrr |
|---|---:|---:|---:|
| baseline 512 / voyage-3-large | 0.6856 | 0.5675 | 0.6405 |
| **winner 768 / voyage-finance-2** | **0.7165** | **0.5995** | **0.6808** |
| **Δ** | **+3.1pp** | +3.2pp | +4.0pp |

**Lesson:** subset eval correctly picked the winning *direction* but inflated both the
*magnitude* (subset said +5.9pp; full says +3.1pp) and the *absolute* scores (0.845
subset vs 0.717 full — fewer distractors on 36 filings). Trust subset for ranking,
not for headline numbers. (baseline_full had ~4 Voyage rate-limit zeros, so its true
score is a hair higher / the real delta marginally smaller — still clearly positive.)

## Headline result (subset — used for ranking during the sweep)

| stage | config | recall@10 | ndcg@10 | mrr |
|---|---|---:|---:|---:|
| subset baseline | 512 tok, voyage-3-large, rerank-2.5 | 0.7864 | 0.6447 | 0.7006 |
| + chunk size | **768 tok** | 0.8310 | 0.7071 | 0.7733 |
| + embedding | **voyage-finance-2** (WINNER) | **0.8451** | 0.7140 | 0.7776 |

**Net: recall@10 +5.9pp (+7.5% rel), ndcg@10 +6.9pp, mrr +7.7pp.** Both wins came
from two knobs; the contextualizer model, the contextualization prompt, the
reranker model, and every RRF/retrieval parameter were **noise or already optimal**.

## Phase 1 — Chunking (the decisive phase)

Chunk-size sweep (default Gemini ctx + prompt), subset:

| chunk_tokens | recall@10 | ndcg@10 | mrr |
|---:|---:|---:|---:|
| 256 | 0.7488 | 0.6269 | 0.6968 |
| 384 | 0.7535 | 0.6088 | 0.6721 |
| 512 | 0.7864 | 0.6447 | 0.7006 |
| **768** | 0.8310 | **0.7071** | **0.7733** |
| 1024 | 0.8404 | 0.6882 | 0.7238 |

**768 wins.** Recall climbs monotonically, but at 1024 **ndcg@10 and mrr both drop**
— larger chunks mechanically contain the gold span (overlap-recall inflates) while
ranking quality degrades (precision dilution). 768 has the best ranking metrics with
recall essentially tied to 1024 (+0.9pp ≈ <1 question), and is better for the answer
LLM's context budget.

**Contextualizer model** (768, prompt A): gemini-2.5-flash-lite 0.831 / gpt-4.1-nano
0.838 / llama-3.3-70b 0.838 — spread of 0.007 (≈½ question) = **noise**. Kept the
default Gemini (cheapest, best ndcg/mrr).

**Contextualization prompt** (768, Gemini): A=0.831, B (entity-dense)=0.831,
C (question-oriented)=0.831 — identical recall; **no lever**. Kept default prompt A.

## Phase 2 — Embedding + reranker

| embedding | reranker | recall@10 | ndcg@10 | mrr |
|---|---|---:|---:|---:|
| voyage-3-large | rerank-2.5 | 0.8310 | 0.7071 | 0.7733 |
| voyage-3-large | rerank-2.5-lite | 0.8216 | 0.7108 | 0.7983 |
| **voyage-finance-2** | **rerank-2.5** | **0.8451** | 0.7140 | 0.7776 |
| voyage-finance-2 | rerank-2.5-lite | 0.8357 | 0.7182 | 0.8018 |

**voyage-finance-2 beats voyage-3-large by a consistent +1.4pp recall@10** at both
rerankers — a genuine domain-tuning win on SEC text. Reranker: rerank-2.5 edges
rerank-2.5-lite on recall@10 (primary); lite gives better mrr. Kept **rerank-2.5**.

## Phase 3 — RRF / retrieval params (eval-only)

OFAT sweep off the Phase-2 winner; **nothing beat the defaults** (recall@10 0.8451):
fusion rrf=dbsf (tie), prefetch 50/100/200 (tie), expansion.neighbors 0/1 (tie, 2
worse). Two informative negatives:
- **`rerank.top_n_in`**: 50 optimal; 80→0.831, **100→0.782** — over-feeding the
  reranker injects noise.
- **`metadata_prefilter=false`**: recall −2.4pp but ndcg +2.6pp / mrr +5.8pp — the
  ticker-fanout prefilter raises recall at a small ranking cost. Kept on (recall is
  primary).

The retrieval pipeline was already well-tuned; defaults retained.

## Winning configuration (promoted to `config.yaml`)

Changed vs the original baseline (backup: `config.pre_autoresearch.yaml`):
- `chunking.chunk_tokens`: 512 → **768**
- `models.embedding.model`: voyage-3-large → **voyage-finance-2** (dim 1024)

Everything else unchanged (Gemini Flash-Lite contextualizer, default prompt,
rerank-2.5, rrf/prefetch=100/top_n_in=50/neighbors=1/metadata_prefilter=true).

## Promotion — required follow-up (NOT run; subset-only by decision)

`config.yaml` now resolves to collection
`edgar_filings__6fb1ed05__voyage-finance-2-1024`, which **does not exist yet** (only
the subset winner is built). Before the app serves the new config, build the full
index (one command, ~$5 — full re-chunk to 768 + Gemini re-contextualize + finance-2
re-embed; ~minutes with Voyage billing):

```bash
uv run python -m indexing.cli run --recreate
```

Optionally then re-run the full-corpus eval for a true headline number:

```bash
uv run python -m eval.retrieval_eval --run-id winner_full --relevance overlap \
  --notes "full-corpus confirm: 768 + voyage-finance-2"
```

(If reverting, restore `config.pre_autoresearch.yaml`. The original full baseline
collection `edgar_filings__aba012ed__voyage-3-large-1024` is still intact.)

## Harness added this session
- `eval/snapshot_gold_spans.py` + `eval/relevance.py` — offset-overlap relevance
  (re-chunking-robust); `eval/data/gold_spans.json`.
- `eval/experiments/{pick_subset,_make_variant,run_variant}.py` — subset picker,
  variant config deriver, single-variant orchestrator (cost-guarded, resumable).
- `indexing/cost.py` — shared cost estimate. `indexing/config.py` — collection name
  now encodes embedding model+dim (fixes a silent-collision footgun).
- `indexing/embed.py` — batch token budget now counts the actual dense input
  (blurb+text); fixes a >120k/request overflow at large chunk sizes.
- `notes` column on both leaderboards (+ `eval/migrate_leaderboards.py`).

Cumulative sweep cost: ~$9.6 worst-case estimate (actual lower via caches), 20 runs.
