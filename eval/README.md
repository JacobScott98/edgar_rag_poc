# Eval harness — retrieval + app-level

Two evals over one synthetic gold set generated *backwards* from indexed chunks:
- **Retrieval** (`final_design.md` §5.1) — scores the retriever with **recall@k /
  nDCG@k / MRR** (k=5,10), one CSV iteration per config so retrieval knobs sweep.
- **App-level** — drives the full question→answer pipeline and grades the answer +
  citations with an LLM-as-judge (see "App-level eval" below). Each question carries
  a grounded **golden answer** as the judge's reference.

```
eval/
  sectors.py          ticker -> sector map (source of truth; no sector data in the corpus)
  gen_questions.py    step 1 — generate the gold set (LLM, OpenRouter)
  gen_golden_answers.py step 1b — add a grounded golden_answer to every row
  retrieval_eval.py   step 2 — score a retriever config -> CSV iteration
  retriever.py        the plug: resolves which retriever to score
  answer_eval.py      app-level eval — answer quality + citation accuracy (LLM judge)
  answerer.py         the plug: resolves which answer backend to score
  metrics.py          recall@k / nDCG@k / MRR + citation precision/recall/F1 (self-test)
  data/gold_set.jsonl generated gold set (~250 questions)
  results/<run-id>/   per-iteration artifacts
  results/prompts/<hash>.txt       content-addressed answer-prompt snapshots (app-level)
  results/leaderboard.csv          retrieval runs
  results/answer_leaderboard.csv   app-level runs
```

The app-level leaderboard carries a **`prompt_hash`** column (sha256[:8] of the
grounded answer prompt — `app/backend/prompt.py`). On each run the exact prompt text
is written once to `results/prompts/<hash>.txt` (content-addressed, so identical
prompts dedupe and history is kept). The hash resolves a past run's prompt back to
its text — read the file, or `GET /api/eval/prompts/<hash>`. Rows written before this
column existed have a blank `prompt_hash`.

The two leaderboards + per-run config + stored prompts are also served read-only by
the backend (`/api/eval/leaderboard?kind=retrieval|answer`,
`/api/eval/runs/<run_id>/config`, `/api/eval/prompts/<hash>`) and surfaced on the
frontend **Eval Monitoring** page at `/eval` (metrics-over-time chart + leaderboard
tables + click-a-run config/prompt panel).

## 1. Generate the gold set

```bash
set -a; source .env; set +a          # OPENROUTER_API_KEY
python -m eval.gen_questions --limit 6        # cheap smoke test (few per type)
python -m eval.gen_questions                  # full set (~$1-2, ~few min, Sonnet 4.6)
```

Works backwards from SQLite chunks. Four **narrow retrieval probes** (a
precise-recall floor) plus three **broad, problem-statement-style** types that
mirror what the app must really answer (N-company comparison, multi-year trend,
thematic/sector synthesis) — all still grounded in sampled gold chunks:

| type | source | gold | default |
|---|---|---|---|
| `single-fact`     | one prose chunk                          | 1 chunk | 21 (retained) |
| `table-lookup`    | one table chunk (`is_table=1`)           | 1 chunk | 21 (retained) |
| `cross-period`    | same ticker+form+item, 2 periods         | 2 chunks | 21 (retained) |
| `cross-company`   | 2 tickers, same form+item                | 2 chunks | 21 (retained) |
| `multi-company`   | 3 tickers, same form+item                | 3 chunks | 55 |
| `multi-year-trend`| same ticker+form+item, 2–3 periods       | 2–3 chunks | 55 |
| `thematic-sector` | N companies in one sector, same Item     | 3–4 chunks | 56 |

By default the generator **preserves the surviving slice of the existing narrow
types verbatim** (`--keep-each 21`) and regenerates only the broad types, so a
rerun refreshes the broad questions without disturbing the floor.
`--no-preserve-existing` regenerates everything. `thematic-sector` resolves a
sector to its companies via `eval/sectors.py` (the only sector source — the
corpus/DB has none; energy has just 2 names so it never reaches the minimum).

The sampled `chunk_id`(s) are the gold labels (deterministic, `--seed`); the LLM
only writes a self-contained question + short reference answer, or declines
(`usable=false`). Each line links the question to its gold chunks/filings/sections:

```json
{"id":"multi-company-0090","question_type":"multi-company","question":"...",
 "reference_answer":"...","gold_chunk_ids":["AAPL_..._full:52","TSLA_..._full:31","JPM_..._full:40"],
 "gold":[{"chunk_id":"...","ticker":"AAPL","form_type":"10-K","section":"Item 1A — ...","page":null}, ...],
 "golden_answer":"... grounded answer with inline [n] citations ...",
 "gen_model":"anthropic/claude-sonnet-4.6","golden_model":"...","created_at":"..."}
```

## 1b. Golden answers (agent-layer eval)

```bash
python -m eval.gen_golden_answers --limit 6   # cheap smoke test
python -m eval.gen_golden_answers             # fill every missing row (~$2-4)
```

Adds `golden_answer` to each row: the ideal answer a perfect RAG system should
produce, written **only** from that question's gold chunks, with inline `[n]`
citations to the numbered `Source [n] — TAG` blocks (mirroring `rag._assemble`
and the app prompt). Idempotent — rows that already have a non-empty
`golden_answer` are skipped, so it can be re-run to fill only new rows (or after
regenerating the broad questions); `--force` regenerates all. The retrieval
harness ignores this field.

> The `golden_answer` is the reference material for the **app-level eval**
> (`eval/answer_eval.py`) — see "App-level eval" below.

## 2. Score a config (one iteration)

```bash
python -m eval.retrieval_eval --run-id baseline                 # real backend retriever
python -m eval.retrieval_eval --run-id smoke --mock             # plumbing/math only, no network
```

Scores every cutoff in `--k` (default `10`) — reporting recall@k / nDCG@k per
cutoff overall and per question type, plus the k-independent MRR and
`recall_expanded` (gold ∩ the ±N-neighbour set). We score at **k=10** only: the
answer LLM is fed the full `top_k` (=10) context, so recall@10 is the cutoff that
matches what the app sees, and recall@5 would unfairly penalise the multi-company
fanout (which splits the `top_k` budget per ticker, pushing each company's chunks
past rank 5). **`thematic-sector` questions are excluded** from retrieval scoring
(their gold is a small sample of the many chunks that legitimately answer a
sector question — they're judged by the app-level eval instead). Each run writes:

- `results/<run-id>/config.yaml` — verbatim snapshot of the config scored
- `results/<run-id>/metrics.csv` — per-group metrics
- `results/<run-id>/per_question.csv` — per-question diagnostics (first gold rank, errors)
- appends one row to `results/leaderboard.csv` — **serialized retrieval config +
  headline metrics**, so iterations compare apples-to-apples.

> Voyage `rerank-2.5` has a 2M tokens/min limit; each query reranks 50 chunks.
> `--concurrency 2` (default 3) keeps a 250-question run under the ceiling. The
> harness also backs off and retries transient rate-limit errors.

## 3. Sweep

Edit a knob in `config.yaml` (`retrieval.*`, `models.embedding.model`, …) and
re-run with a new `--run-id`; rows accumulate in `leaderboard.csv`:

```bash
# e.g. rerank off
python -m eval.retrieval_eval --run-id no_rerank
# e.g. wider expansion / dbsf fusion / voyage-finance-2 — one edit + one run each
```

## Retriever plug (hand-off seam)

`retrieval_eval.py` depends only on `eval.retriever.Retriever` — a Protocol
returning `RetrievalOutput(ranked_chunk_ids, expanded_chunk_ids)`. `load_retriever`
resolves, in order:

1. `--mock` → `MockRetriever` (in-process, gold-aware; for the metric self-test).
2. `EVAL_RETRIEVER="package.module:factory"` env override → `factory(cfg)`.
3. default → `BackendRetriever`, wrapping `app.backend.rag.Retriever`.

So a different retrieval backend drops in with no harness change — set
`EVAL_RETRIEVER` or edit `load_retriever`.

# App-level eval — answers + citations

`eval/answer_eval.py` scores the **whole app**, not just retrieval. For each gold
question it drives `app.backend.chat.ChatService.ask(question)` once (one Sonnet
generation call — the project's "one LLM call per question" rule) and grades the
answer + citations it produces. An **LLM-as-judge** (`deepseek/deepseek-v4-pro` via
OpenRouter, `models.judge` in `config.yaml`) rates the answer; citation accuracy is
scored both deterministically and by the judge.

```bash
set -a; source .env; set +a          # OPENROUTER_API_KEY
python -m eval.answer_eval --run-id smoke --mock --limit 5   # plumbing/math, no network
python -m eval.answer_eval --run-id dev --limit 5            # real gen + judge (~$0.30)
python -m eval.answer_eval --run-id baseline                 # full 250-q run (~$11-13)
```

**Metrics** (overall + per question type):

| metric | source | meaning |
|---|---|---|
| `correctness` / `groundedness` / `completeness` | judge, 1-5 | answer vs the row's `golden_answer` + cited sources |
| `pass_rate` | derived | fraction with `correctness ≥ 4` |
| `cite_precision` / `cite_recall` / `cite_f1` | deterministic | the answer's cited `chunk_id`s (its `[n]` markers mapped back to the retrieved sources) vs `gold_chunk_ids`, via `eval/metrics.py` |
| `cite_support_rate` | judge | fraction of `[n]` markers whose source actually supports the claim |
| `dangling` | deterministic | mean count of `[n]` markers with no matching source |

`metrics.csv` also reports `n_judged` — answer-quality means are taken only over
rows that were actually judged (so a missing reference or a judge error doesn't drag
the score to zero); citation metrics cover every answered row.

Each run writes `results/<run-id>/{config.yaml, metrics.csv, per_question.csv}`,
content-addresses the answer prompt to `results/prompts/<prompt_hash>.txt`, and
appends one row (answer/judge config + headline metrics + `prompt_hash`) to
`results/answer_leaderboard.csv` (separate from retrieval's `leaderboard.csv`).
`per_question.csv` includes the judge's one-line `rationale` and `reference_used`
(`golden` | `reference` | `none`).

**Reference:** the judge grades against each row's `golden_answer`. Until those are
generated (`python -m eval.gen_golden_answers`), pass `--reference-fallback` to grade
against the short `reference_answer` instead, so the harness runs without blocking.

**Judge model:** `--judge-model` overrides `config.yaml`. DeepSeek is a different
family from the Sonnet answer model, so the grader has no self-preference bias; swap
to a stronger model (e.g. `anthropic/claude-opus-4.8`) for a high-stakes confirmation
run.

## Answerer plug (hand-off seam)

Like the retriever seam, `answer_eval.py` depends only on `eval.answerer.Answerer`
(`async answer(question) -> AnswerOut`). `load_answerer` resolves: `--mock` →
`MockAnswerer` (gold-aware, no network) → `EVAL_ANSWERER="pkg.mod:factory"` →
default `BackendAnswerer` wrapping `ChatService`.
