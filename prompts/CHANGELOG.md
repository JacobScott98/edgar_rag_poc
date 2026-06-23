# Prompt changelog

The version log for the prompt registry. Newest first. Each entry: what changed, why,
and the prompt's content hash (`sha256(prompts/<name>/<version>.txt)[:8]`). For the
answer prompt this hash equals the `prompt_hash` recorded on the eval leaderboard
(`app/backend/prompt.py:answer_prompt_hash`), so a leaderboard row resolves back to the
exact prompt that produced it.

Only the two production prompts are tracked here (see `README.md` for why).

| prompt | live version | selected in |
|---|---|---|
| answer | v2 | `prompts.CURRENT` |
| contextualizer | v1 | `config.yaml` → `contextualization.prompt_version` |

---

## 2026-06-23

### `answer` v2 — `7dd8e8e6` (live)
Tighten answer length. Replaced the single "be concise and precise" line with an
explicit brevity rule (lead with the answer, no preamble/restating/summary, fewest
sentences, cut hedging) and nudged tables to be "compact"; added a brevity reminder to
the user template. Same grounding/citation/refusal contract as v1 — output is shorter,
behaviour is otherwise unchanged.

### `answer` v1 — `29d2445d`
Baseline. Grounded financial-analyst system prompt: answer only from retrieved
excerpts, inline `[n]` citations, exact-figure discipline, fixed refusal string,
Markdown/tables for cross-company comparisons. Initial version, extracted verbatim
from the inline constants in `app/backend/prompt.py` (behavior unchanged).

### `contextualizer` v1 — `65433d06`
Baseline. Section-scoped contextual-chunking prompt: situate a chunk within its filing
and section in 1–2 sentences for standalone retrieval, no chunk repetition, no preamble.
Extracted verbatim from the inline `contextualization.prompt` block in `config.yaml`
(prompt-hash unchanged → context cache stays valid).
