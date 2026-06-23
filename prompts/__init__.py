"""Canonical prompt registry — one versioned file per prompt, plus a changelog.

This package is the single source of truth for the two **production** prompts the
system sends to an LLM: the app `answer` prompt and the indexing `contextualizer`
prompt. Each lives in its own subdirectory as `vN.txt`; `CURRENT` names the version
that is live. Code never inlines these prompts — it calls `load(name)`, so the file
on disk is exactly what runs (no copy drift). `CHANGELOG.md` records why each version
exists; `README.md` explains the layout.

Scope is deliberate: only the answer and contextualizer prompts are versioned here,
because those are the two prompts that shape production behaviour. Eval-only prompts
(judge / question / gold-answer generators) stay inline in `eval/` — they are
scaffolding, not part of the served system.

The contextualizer's live version is selected in `config.yaml`
(`contextualization.prompt_version`), which it already flows through; the answer
prompt's live version is pinned in `CURRENT` below (its module is config-free).
"""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).parent

# Live version per tracked prompt. The contextualizer is normally selected via
# config.yaml (which passes the version into load()); this is its fallback. The
# answer prompt is pinned here directly.
CURRENT: dict[str, str] = {
    "answer": "v3",
    "contextualizer": "v1",
}

_SYSTEM_MARK = "=== SYSTEM ===\n"
_USER_MARK = "\n=== USER TEMPLATE ===\n"


def load(name: str, version: str | None = None) -> str:
    """Return the raw text of prompt `name` at `version` (default: CURRENT[name])."""
    if name not in CURRENT:
        raise KeyError(f"unknown prompt {name!r}; have {sorted(CURRENT)}")
    v = version or CURRENT[name]
    path = _ROOT / name / f"{v}.txt"
    if not path.exists():
        raise FileNotFoundError(f"prompt {name!r} has no version {v!r} ({path})")
    return path.read_text()


def split_system_user(text: str) -> tuple[str, str]:
    """Split a combined `=== SYSTEM ===…=== USER TEMPLATE ===…` prompt file.

    Exact inverse of how `app/backend/prompt.py` joins the two halves, so the
    round-trip is byte-stable and the answer prompt_hash is preserved.
    """
    if not text.startswith(_SYSTEM_MARK) or _USER_MARK not in text:
        raise ValueError("prompt file is not in '=== SYSTEM === / === USER TEMPLATE ===' form")
    body = text[len(_SYSTEM_MARK):]
    system, user = body.split(_USER_MARK, 1)
    return system, user
