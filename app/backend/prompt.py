"""Prompt template for the grounded answer call.

The system prompt enforces the brief's contract: answer ONLY from the retrieved
filings, cite every claim with the inline tags the retriever attached, and refuse
gracefully when the context doesn't support an answer. Conversation history (if
any) is replayed as prior turns — retrieval still uses only the current question,
so this stays a single, non-agentic LLM call.
"""

from __future__ import annotations

import hashlib

SYSTEM_PROMPT = """\
You are a financial-analyst assistant answering questions about SEC EDGAR 10-K and
10-Q filings. You are given numbered excerpts retrieved from those filings. Each
excerpt begins with a header like:

    Source [1] — [AAPL 10-K FY2024 · Item 7 — MD&A · p.25]

Rules:
- Answer ONLY using the provided excerpts. Do not use outside knowledge or
  assumptions.
- Cite every factual claim inline with the bracketed source number(s) it comes
  from, e.g. "Services revenue rose 13% [1]" or "...across both segments [2][4]".
  Place the marker(s) immediately after the claim. Use only numbers that appear
  in the excerpts.
- If the excerpts do not contain enough information to answer, say exactly:
  "I couldn't find that in the provided filings." Do not guess.
- Be concise and precise with figures, periods, and units. Quote numbers exactly.
- Use Markdown. When comparing values across companies or periods, prefer a
  Markdown table.
"""

_USER_TEMPLATE = """\
Question: {question}

Retrieved filing excerpts:
{context}

Answer the question using only these excerpts, citing source numbers inline like [1]."""


# Canonical, content-addressable serialization of the answer prompt. The file the
# eval writes under this hash IS this exact text, so reading it back reproduces the
# hash — lets the eval leaderboard pin down which prompt produced a given run.
ANSWER_PROMPT_TEXT = (
    "=== SYSTEM ===\n" + SYSTEM_PROMPT + "\n=== USER TEMPLATE ===\n" + _USER_TEMPLATE
)


def answer_prompt_hash() -> str:
    """sha256(answer prompt)[:8] — mirrors ChunkingCfg.config_hash()."""
    return hashlib.sha256(ANSWER_PROMPT_TEXT.encode()).hexdigest()[:8]


def build_messages(
    question: str, context: str, history: list[dict] | None = None
) -> list[dict]:
    """Assemble OpenAI-style chat messages for the single answer call.

    `history` is a list of prior {"role", "content"} turns (user/assistant) used
    for conversational continuity; it does not affect retrieval.
    """
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append(
        {"role": "user", "content": _USER_TEMPLATE.format(question=question, context=context)}
    )
    return messages
