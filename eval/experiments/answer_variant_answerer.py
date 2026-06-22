"""EVAL_ANSWERER factory that swaps in an answer-prompt variant.

Wiring: set in the variant subprocess's environment

    EVAL_ANSWERER="eval.experiments.answer_variant_answerer:factory"
    ANSWER_PROMPT_VARIANT="v3"

`eval.answerer.load_answerer` then calls `factory(cfg)`. We monkeypatch the prompt
into `app.backend.prompt` BEFORE constructing `BackendAnswerer` (which builds
`ChatService` -> reads the prompt globals at call time), so generation uses the variant.

The non-obvious part — keeping the leaderboard honest. `answer_eval` records the
prompt via two paths that must agree:
  * `answer_prompt_hash()` is a live function reading `prompt.ANSWER_PROMPT_TEXT`
    -> used for the leaderboard `prompt_hash` and the snapshot *filename*.
  * `ANSWER_PROMPT_TEXT` was imported into the `eval.answer_eval` namespace at import
    time -> used for the snapshot *contents*.
Patching only `prompt.ANSWER_PROMPT_TEXT` would give a file whose name (new hash)
disagrees with its body (old text). So we rebind BOTH names.

If no variant is named, this is a no-op passthrough (live baseline prompt).
"""

from __future__ import annotations

import os

from app.backend import prompt as P
from eval.answerer import BackendAnswerer


def _canonical(system: str, user: str) -> str:
    # must match app.backend.prompt.ANSWER_PROMPT_TEXT's construction exactly
    return "=== SYSTEM ===\n" + system + "\n=== USER TEMPLATE ===\n" + user


def factory(cfg):
    name = os.environ.get("ANSWER_PROMPT_VARIANT", "").strip()
    if name:
        from eval.experiments.answer_prompts import get

        system, user = get(name)
        # (a) generation: build_messages reads these module globals at call time
        P.SYSTEM_PROMPT = system
        P._USER_TEMPLATE = user
        # (b) leaderboard + snapshot: rebind the canonical text in BOTH namespaces
        P.ANSWER_PROMPT_TEXT = _canonical(system, user)
        import eval.answer_eval as AE  # noqa: PLC0415 — late import to rebind its copy

        AE.ANSWER_PROMPT_TEXT = P.ANSWER_PROMPT_TEXT

    # constructed AFTER the patch so ChatService picks up the variant prompt
    return BackendAnswerer(cfg)
