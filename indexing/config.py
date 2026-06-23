"""Typed configuration — the single source of truth, loaded from config.yaml.

Secrets are never stored in YAML; the config holds only the *name* of the env
var, resolved lazily via `.api_key` so stages that need no key (parse/chunk)
never trip on a missing secret.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from functools import cached_property
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

import prompts


def _slug(s: str) -> str:
    """Lowercase, collapse any non-alphanumeric run to a single '-' (Qdrant-safe)."""
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")

# ---------------------------------------------------------------------------
# corpus
# ---------------------------------------------------------------------------


class CorpusCfg(BaseModel):
    dir: Path
    manifest: Path
    glob: str = "*.txt"


# ---------------------------------------------------------------------------
# chunking
# ---------------------------------------------------------------------------


class SegmentationCfg(BaseModel):
    by_section: bool = True
    by_page: bool = True


class TablesCfg(BaseModel):
    keep_intact: bool = True
    oversize_policy: Literal["own_chunk", "hard_split"] = "own_chunk"
    min_rows: int = 2


class TokenizerCfg(BaseModel):
    provider: Literal["tiktoken", "voyage"] = "tiktoken"
    encoding: str = "cl100k_base"


class ChunkingCfg(BaseModel):
    chunk_tokens: int = Field(512, gt=0)
    overlap: float = Field(0.15, ge=0.0, lt=0.5)
    min_chunk_tokens: int = Field(64, ge=0)
    segmentation: SegmentationCfg = SegmentationCfg()
    tables: TablesCfg = TablesCfg()
    tokenizer: TokenizerCfg = TokenizerCfg()

    @property
    def overlap_tokens(self) -> int:
        return round(self.chunk_tokens * self.overlap)

    def config_hash(self) -> str:
        """Stable hash of the knobs that affect chunk *boundaries*.

        Used to namespace the Qdrant collection and to tag rows so swept
        configs do not silently collide.
        """
        payload = self.model_dump(mode="json")
        blob = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:8]


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


class _ApiModel(BaseModel):
    api_key_env: str

    @cached_property
    def api_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(
                f"Environment variable {self.api_key_env} is not set; "
                "required for this stage."
            )
        return key


class ContextualizerCfg(_ApiModel):
    provider: Literal["openrouter"] = "openrouter"
    model: str
    base_url: str = "https://openrouter.ai/api/v1"
    max_concurrency: int = 8
    max_tokens: int = 160
    temperature: float = 0.0


class EmbeddingCfg(_ApiModel):
    provider: Literal["voyage"] = "voyage"
    model: str
    dim: int
    input_type: Literal["document", "query"] = "document"
    batch_size: int = 128
    max_batch_tokens: int = 120_000


class AnswerCfg(_ApiModel):
    """The single user-facing generation call (app layer), via OpenRouter."""

    provider: Literal["openrouter"] = "openrouter"
    model: str
    base_url: str = "https://openrouter.ai/api/v1"
    max_tokens: int = 1500
    temperature: float = 0.1


class JudgeCfg(_ApiModel):
    """The app-level eval LLM-as-judge (eval layer), via OpenRouter.

    A different model family from `answer` so the grader has no self-preference
    bias. Not a user-facing call — only `eval/answer_eval.py` uses it.
    """

    provider: Literal["openrouter"] = "openrouter"
    model: str
    base_url: str = "https://openrouter.ai/api/v1"
    max_tokens: int = 1200
    temperature: float = 0.0


class ModelsCfg(BaseModel):
    contextualizer: ContextualizerCfg
    embedding: EmbeddingCfg
    answer: AnswerCfg | None = None  # optional: only the app layer needs it
    judge: JudgeCfg | None = None  # optional: only the app-level eval needs it


# ---------------------------------------------------------------------------
# contextualization
# ---------------------------------------------------------------------------


class ContextCfg(BaseModel):
    enabled: bool = True
    scope: Literal["section", "document", "none"] = "section"
    cache: bool = True
    # The prompt text lives in the registry (prompts/contextualizer/<version>.txt),
    # not inline here. `prompt_version` selects which version is live; None falls
    # back to prompts.CURRENT["contextualizer"]. History/rationale: prompts/CHANGELOG.md.
    prompt_version: str | None = None
    prepend_template: str = "{blurb}\n\n{chunk_text}"

    @property
    def prompt(self) -> str:
        """Resolved prompt text for the selected version (call sites use this)."""
        return prompts.load("contextualizer", self.prompt_version)


# ---------------------------------------------------------------------------
# storage
# ---------------------------------------------------------------------------


class SqliteCfg(BaseModel):
    path: Path


class QdrantCfg(BaseModel):
    url: str
    collection_base: str
    distance: Literal["Cosine", "Dot", "Euclid"] = "Cosine"
    sparse_bm25: bool = True
    payload_indexes: list[str] = []


class StorageCfg(BaseModel):
    sqlite: SqliteCfg
    qdrant: QdrantCfg
    chat_db: Path = Path("./pipeline_data/chat.sqlite")  # app conversations store


# ---------------------------------------------------------------------------
# retrieval (forward-looking; parsed but unused this phase)
# ---------------------------------------------------------------------------


class RerankCfg(BaseModel):
    enabled: bool = True
    provider: str = "voyage"
    model: str = "voyage-rerank-2.5"
    top_n_in: int = 50


class ExpansionCfg(BaseModel):
    mode: Literal["none", "neighbors", "page", "document"] = "neighbors"
    neighbors: int = 1


class RetrievalCfg(BaseModel):
    enabled: bool = False
    prefetch: int = 100
    fusion: Literal["rrf", "dbsf"] = "rrf"
    top_k: int = 10
    rerank: RerankCfg = RerankCfg()
    expansion: ExpansionCfg = ExpansionCfg()
    metadata_prefilter: bool = True


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


class RunCfg(BaseModel):
    limit: int | None = None
    log_dir: Path


# ---------------------------------------------------------------------------
# root
# ---------------------------------------------------------------------------


class AppConfig(BaseModel):
    version: int
    corpus: CorpusCfg
    chunking: ChunkingCfg
    models: ModelsCfg
    contextualization: ContextCfg
    storage: StorageCfg
    retrieval: RetrievalCfg = RetrievalCfg()
    run: RunCfg

    @model_validator(mode="after")
    def _check_dim(self) -> AppConfig:
        # Guardrail: embedding.dim is locked into the Qdrant collection; a
        # mismatch later means a silent rebuild. Keep it explicit and sane.
        if self.models.embedding.dim <= 0:
            raise ValueError("models.embedding.dim must be positive")
        return self

    @property
    def qdrant_collection(self) -> str:
        # The chunking hash alone is NOT enough: two embedding models (or dims) at
        # the same chunk config would otherwise collide on one collection and mix
        # incompatible vectors. Tag the embedding model+dim so variants coexist.
        emb = self.models.embedding
        emb_tag = _slug(f"{emb.model}-{emb.dim}")
        return f"{self.storage.qdrant.collection_base}__{self.chunking.config_hash()}__{emb_tag}"


# config.yaml lives at the repo root; anchor to __file__ so it resolves regardless
# of the caller's CWD (the indexing CLI and the FastAPI app run from different ones).
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    raw = yaml.safe_load(Path(path).read_text())
    return AppConfig.model_validate(raw)
