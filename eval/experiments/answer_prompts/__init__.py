"""Registry of answer-prompt variants for the autoresearch loop.

Each variant is a module in this package exposing two module-level strings:
  SYSTEM         -- the grounded system prompt
  USER_TEMPLATE  -- the user message template ({question}, {context} placeholders)

`REGISTRY` maps a short name (the module's `NAME`, defaulting to the filename) to
`(SYSTEM, USER_TEMPLATE)`. The eval factory (`answer_variant_answerer.py`) looks a
variant up by the `ANSWER_PROMPT_VARIANT` env var and monkeypatches it into the live
answer path. `v1_baseline` is a byte-copy of `app/backend/prompt.py`'s constants and
doubles as the control + a sanity check (its prompt_hash must equal an un-patched run).
"""

from __future__ import annotations

import importlib
import pkgutil

REGISTRY: dict[str, tuple[str, str]] = {}

for _info in pkgutil.iter_modules(__path__):
    if _info.name.startswith("_"):
        continue
    _mod = importlib.import_module(f"{__name__}.{_info.name}")
    if hasattr(_mod, "SYSTEM") and hasattr(_mod, "USER_TEMPLATE"):
        _name = getattr(_mod, "NAME", _info.name)
        REGISTRY[_name] = (_mod.SYSTEM, _mod.USER_TEMPLATE)


def get(name: str) -> tuple[str, str]:
    if name not in REGISTRY:
        raise KeyError(f"unknown answer-prompt variant {name!r}; have {sorted(REGISTRY)}")
    return REGISTRY[name]
