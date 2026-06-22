"""Shared tokenizer — fast offline token counting and char-span splitting.

We use tiktoken (cl100k_base by default) as a *proxy* for chunk-size control.
Voyage's real tokenization differs slightly; that only matters for billing and
per-request token budgeting, handled separately in embed.py.
"""

from __future__ import annotations

from functools import lru_cache

import tiktoken

from .config import TokenizerCfg


@lru_cache(maxsize=4)
def _encoding(name: str):
    return tiktoken.get_encoding(name)


class Tokenizer:
    def __init__(self, cfg: TokenizerCfg):
        self.cfg = cfg
        self._enc = _encoding(cfg.encoding)

    def count(self, text: str) -> int:
        return len(self._enc.encode(text))

    def split_spans(
        self, text: str, max_tokens: int, overlap_tokens: int
    ) -> list[tuple[int, int]]:
        """Sliding token window → list of (char_start, char_end) spans.

        Returns char offsets (not token offsets) so callers can map back into
        the original body. Overlap is applied as a backward step on the token
        stream.
        """
        if not text.strip():
            return []
        toks = self._enc.encode(text)
        if len(toks) <= max_tokens:
            return [(0, len(text))]

        step = max(1, max_tokens - overlap_tokens)
        spans: list[tuple[int, int]] = []
        start_tok = 0
        n = len(toks)
        while start_tok < n:
            end_tok = min(start_tok + max_tokens, n)
            # Map token window back to char offsets by decoding the prefix.
            char_start = len(self._enc.decode(toks[:start_tok]))
            char_end = len(self._enc.decode(toks[:end_tok]))
            spans.append((char_start, char_end))
            if end_tok >= n:
                break
            start_tok += step
        return spans
