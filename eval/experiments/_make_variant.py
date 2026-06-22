"""Derive a variant config.yaml from the base + dotted overrides.

A variant is a full, self-contained config snapshot — the eval reads it live and
derives the Qdrant collection from it, so the config IS the experiment spec. We
edit a plain dict (not the pydantic model) to preserve unrelated knobs verbatim,
then validate by loading the result through load_config().

Programmatic:
    derive("config.yaml", {"chunking.chunk_tokens": 384,
                           "models.embedding.model": "voyage-finance-2"},
           prompt_file="eval/experiments/prompts/B.txt",
           out_path="eval/experiments/configs/p1/chunk384_promptB.yaml")

CLI:
    python -m eval.experiments._make_variant --out PATH \
        --set chunking.chunk_tokens=384 --set retrieval.fusion=dbsf \
        --prompt eval/experiments/prompts/B.txt
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

from indexing.config import DEFAULT_CONFIG_PATH, load_config


def _coerce(v: str):
    """Best-effort scalar typing for CLI '--set key=value' strings."""
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "none"):
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def _deep_set(d: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def derive(base_path, overrides: dict, out_path, prompt_file=None) -> Path:
    raw = yaml.safe_load(Path(base_path).read_text())
    raw = copy.deepcopy(raw)
    for dotted, value in overrides.items():
        _deep_set(raw, dotted, value)
    if prompt_file:
        raw.setdefault("contextualization", {})["prompt"] = Path(prompt_file).read_text()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(raw, sort_keys=False, width=100))
    load_config(out_path)  # validate (raises on bad enum / dim / missing field)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Derive a variant config from base + overrides.")
    ap.add_argument("--base", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="key=value",
                    help="dotted override, e.g. chunking.chunk_tokens=384 (repeatable)")
    ap.add_argument("--prompt", default=None, help="file whose text replaces contextualization.prompt")
    args = ap.parse_args()

    overrides = {}
    for pair in args.set:
        k, _, v = pair.partition("=")
        overrides[k.strip()] = _coerce(v.strip())
    out = derive(args.base, overrides, args.out, prompt_file=args.prompt)
    cfg = load_config(out)
    print(f"wrote {out}\n  collection -> {cfg.qdrant_collection}")


if __name__ == "__main__":
    main()
