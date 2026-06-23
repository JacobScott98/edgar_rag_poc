"""Prompt template for the grounded answer call.

The system prompt enforces the brief's contract: answer ONLY from the retrieved
filings, cite every claim with the inline tags the retriever attached, and refuse
gracefully when the context doesn't support an answer. Conversation history (if
any) is replayed as prior turns — retrieval still uses only the current question,
so this stays a single, non-agentic LLM call.
"""

from __future__ import annotations

import hashlib

import prompts

# Single source of truth: the live answer prompt is a versioned file in the prompt
# registry, pinned by `prompts.CURRENT["answer"]`. The file on disk IS what we send
# (no inline copy to drift). Version history + rationale: prompts/CHANGELOG.md. The
# file is stored in the canonical `=== SYSTEM === / === USER TEMPLATE ===` form, so
# `ANSWER_PROMPT_TEXT` (and thus answer_prompt_hash) is byte-stable across the move.
ANSWER_PROMPT_TEXT = prompts.load("answer")
SYSTEM_PROMPT, _USER_TEMPLATE = prompts.split_system_user(ANSWER_PROMPT_TEXT)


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
