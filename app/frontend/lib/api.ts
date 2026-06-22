import type {
  AskEvent,
  Conversation,
  ChatMessage,
  EvalKind,
  LeaderboardRow,
} from "./types";

// Same origin when served by FastAPI (app/frontend/out mounted at /). Override
// with NEXT_PUBLIC_API_BASE for the `next dev` loop (e.g. http://localhost:8000).
const BASE = process.env.NEXT_PUBLIC_API_BASE ?? "";

export async function listConversations(): Promise<Conversation[]> {
  const r = await fetch(`${BASE}/api/conversations`);
  if (!r.ok) throw new Error(`list conversations: ${r.status}`);
  return r.json();
}

export async function getConversation(
  id: string,
): Promise<{ conversation: Conversation; messages: ChatMessage[] }> {
  const r = await fetch(`${BASE}/api/conversations/${id}`);
  if (!r.ok) throw new Error(`get conversation: ${r.status}`);
  return r.json();
}

export async function getLeaderboard(kind: EvalKind): Promise<LeaderboardRow[]> {
  const r = await fetch(`${BASE}/api/eval/leaderboard?kind=${kind}`);
  if (!r.ok) throw new Error(`leaderboard ${kind}: ${r.status}`);
  return r.json();
}

export async function getRunConfig(runId: string): Promise<{ run_id: string; config: string }> {
  const r = await fetch(`${BASE}/api/eval/runs/${encodeURIComponent(runId)}/config`);
  if (!r.ok) throw new Error(`run config ${runId}: ${r.status}`);
  return r.json();
}

export async function getPrompt(hash: string): Promise<{ hash: string; text: string }> {
  const r = await fetch(`${BASE}/api/eval/prompts/${encodeURIComponent(hash)}`);
  if (!r.ok) throw new Error(`prompt ${hash}: ${r.status}`);
  return r.json();
}

/**
 * POST /api/ask and yield each parsed SSE event as it streams in.
 * EventSource only does GET, so we read the ReadableStream by hand and split on
 * the SSE record separator ("\n\n").
 */
export async function* askStream(
  question: string,
  conversationId: string | null,
  signal?: AbortSignal,
): AsyncGenerator<AskEvent> {
  const r = await fetch(`${BASE}/api/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, conversation_id: conversationId }),
    signal,
  });
  if (!r.ok || !r.body) throw new Error(`ask: ${r.status}`);

  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let sep: number;
    while ((sep = buf.indexOf("\n\n")) !== -1) {
      const record = buf.slice(0, sep);
      buf = buf.slice(sep + 2);
      const line = record.split("\n").find((l) => l.startsWith("data:"));
      if (!line) continue;
      yield JSON.parse(line.slice(5).trim()) as AskEvent;
    }
  }
}
