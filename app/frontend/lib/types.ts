// Shapes mirrored from the FastAPI backend (app/backend).

// One retrieved source. Fields mirror `rag.Citation` plus the `index`/`snippet`
// added by `chat.citations_payload` (the [n] the answer cites + the chunk text).
export interface CitationMeta {
  index: number;
  tag: string;
  filing_id: string;
  ticker: string;
  company: string | null;
  form_type: string;
  period: string | null;
  section: string | null;
  page: number | null;
  chunk_id: string;
  snippet: string;
}

export interface ChatMessage {
  id?: string;
  role: "user" | "assistant";
  content: string;
  citations: CitationMeta[];
  // true while the assistant answer is still streaming
  streaming?: boolean;
}

export interface Conversation {
  id: string;
  title: string | null;
  created_at: string;
}

// --- Eval monitoring (app/backend/server.py /api/eval/*) ---

// One leaderboard CSV row. All values arrive as strings (csv.DictReader); metric
// columns are coerced to numbers at plot time.
export type LeaderboardRow = Record<string, string>;

export type EvalKind = "retrieval" | "answer";

// Plottable metric columns per leaderboard, in chart legend order.
export const RETRIEVAL_METRICS = [
  "recall@10",
  "ndcg@10",
  "mrr",
  "recall_expanded",
] as const;

export const ANSWER_METRICS = [
  "correctness",
  "groundedness",
  "completeness",
  "pass_rate",
  "cite_f1",
  "cite_support_rate",
] as const;

// Config columns to surface in the per-run panel, per leaderboard. The rest of the
// row (run_id/created_at/metrics) is shown separately.
export const RETRIEVAL_CONFIG_KEYS = [
  "ret_enabled", "prefetch", "fusion", "top_k", "rerank_enabled", "rerank_model",
  "rerank_top_n_in", "expansion_mode", "expansion_neighbors", "metadata_prefilter",
  "embedding_model", "embedding_dim", "chunk_config", "collection",
] as const;

export const ANSWER_CONFIG_KEYS = [
  "answer_model", "answer_temp", "answer_max_tokens", "judge_model", "judge_temp",
  "top_k", "fusion", "rerank_model", "expansion_mode", "expansion_neighbors",
  "metadata_prefilter", "embedding_model", "chunk_config", "collection", "prompt_hash",
] as const;

// SSE event union emitted by POST /api/ask (see chat.ask_stream + server.py).
export type AskEvent =
  | { type: "conversation"; conversation_id: string }
  | { type: "meta"; citations: CitationMeta[]; filter: Record<string, unknown> | null }
  | { type: "token"; text: string }
  | { type: "done"; answer: string };
