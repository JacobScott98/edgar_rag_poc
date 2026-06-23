# Prompt registry

The canonical, human-readable home for the system's **production prompts** — the two
prompts that shape what the deployed RAG system does. One prompt per subdirectory, one
file per version (`vN.txt`). The file on disk is *exactly* what runs — code loads it via
`prompts.load(...)`, so there is no inline copy to drift out of sync.

```
prompts/
  __init__.py            # loader: load(name, version) + CURRENT version map
  CHANGELOG.md           # the version log: what changed, why, and the prompt_hash
  answer/v1.txt          # app answer LLM        (app/backend/prompt.py)
  contextualizer/v1.txt  # indexing contextualizer (config.yaml → indexing/contextualize.py)
```

## Scope: only these two prompts

We version **only** the answer and contextualizer prompts here, because those are the
two that determine production behaviour (what the user sees, and how the corpus is
indexed). The eval-only prompts — the LLM-judge, the synthetic-question generator, and
the gold-answer generator — stay inline in `eval/`. They are test scaffolding, not part
of the served system, so they don't need a tracked version history.

## How a version goes live

`prompts.CURRENT` (in `__init__.py`) pins the live version of each tracked prompt. To
roll a prompt: add `prompts/<name>/v2.txt`, point at it, and record the change in
`CHANGELOG.md`.

- **`contextualizer`** flows through `config.yaml`, so its live version is selected
  there: `contextualization.prompt_version: v1`. `config.py` resolves the text from this
  registry (`ContextCfg.prompt`). `config.yaml` is where you pick the version; the
  registry is where the text + history live.
- **`answer`** is module-level (no config plumbing), so its live version is pinned
  directly in `CURRENT`. `app/backend/prompt.py` loads `answer/<CURRENT>.txt` and splits
  it on the `=== SYSTEM === / === USER TEMPLATE ===` markers; that combined form is also
  the content-addressed text the eval hashes (below).

## Why a registry instead of just git or a `deprecated/` folder

- **git** records the full history but isn't *observable* — a reviewer has to run
  `git log -p` to see how a prompt evolved or why. The registry + `CHANGELOG.md` make the
  lineage and rationale visible at a glance, and git still versions the files.
- A **`deprecated/` copy folder** is visible but silently drifts from what the code
  actually runs. Here the live file *is* the code path, so it cannot drift.

## Reproducibility link (eval)

The app-level eval content-addresses the resolved answer prompt to
`eval/results/prompts/<prompt_hash>.txt` and records `prompt_hash` on the leaderboard, so
any past run resolves back to its exact prompt. `prompt_hash = sha256(answer/vN.txt)[:8]`
(see `app/backend/prompt.py:answer_prompt_hash`). The `CHANGELOG.md` lists each answer
version's hash, tying the registry, the config, and the leaderboard together.

## Not to be confused with `eval/experiments/answer_prompts/`

That package is a **separate, throwaway** registry of A/B answer-prompt variants
(`v1_baseline`, `v2_xml`, …) that the autoresearch loop monkeypatches in to compare
candidates. It is *not* the canonical log. When an experimental variant wins, promote it
here as the next `answer/vN.txt`.
