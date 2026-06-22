# app — backend (RAG + generation + chat API) + frontend

Phase 2. Turns an indexed question into a grounded, cited answer in **exactly one
LLM call**, and serves a chat UI. Everything under `app/backend` is importable on
its own (the eval pipeline can reuse `Retriever` / `ChatService` without the server).

## Layout
```
backend/rag.py     Retriever — the single automatic retrieval path
backend/llm.py     AnswerLLM — Sonnet 4.6 via OpenRouter (stream + complete)
backend/prompt.py  grounded system prompt + message builder
backend/chat.py    ChatService — question → RAG → prompt → one LLM call
backend/server.py  FastAPI app (SSE /api/ask, conversations, health)
db/conversations.py  conversation/message store (separate chat.sqlite)
db/schema.sql        chat DDL
frontend/          Next.js static-export chat UI (built → frontend/out, served at /)
```

## Citations contract
The assembled context numbers each source (`Source [1] — [TAG]`, see
`rag._assemble`) and the system prompt tells the answer LLM to cite claims with
those bracketed numbers (`[1]`, `[1][3]`). The `meta` SSE event's citation dicts
carry `index` (the cited number) + `snippet` (the chunk text), so the frontend
resolves each `[n]` to its source for the inline chip / popover.

## Retrieval path (`config.retrieval`)
```
question
  → metadata pre-filter   deterministic ticker / quarter / form detection (no LLM)
  → hybrid search         dense (Voyage, input_type=query) + sparse (BM25)
  → fusion                RRF (Qdrant native; `fusion: rrf|dbsf`)
  → rerank                Voyage rerank-2.5, top_n_in → top_k
  → context expansion     ±neighbors via Qdrant point ids
  → assemble + cite       one block per chunk, tagged [TICKER FORM FYxxxx · section · p.N]
```
A confident pre-filter that returns zero candidates falls back to an unfiltered
search, so a bad guess never yields an empty answer.

## Run
```bash
docker compose up -d                     # Qdrant on :6333
uvicorn app.backend.server:app           # from the repo root
# or:  uvicorn app.backend.server:app --reload --port 8000
```
Secrets (`OPENROUTER_API_KEY`, `VOYAGE_API_KEY`) load from the repo-root `.env`.

## API
```bash
# Streamed answer (SSE: conversation → meta(citations) → token* → done)
curl -N -X POST localhost:8000/api/ask -H 'Content-Type: application/json' \
  -d '{"question":"What were Apple net sales in fiscal 2024?"}'

curl localhost:8000/api/health
curl localhost:8000/api/conversations
curl localhost:8000/api/conversations/<id>      # full history
# Continue a thread: pass "conversation_id" in the /api/ask body.
```

## Reuse outside the server (e.g. eval)
```python
from indexing.config import load_config
from app.backend.chat import ChatService

chat = ChatService(load_config())
res = await chat.ask("What were Apple net sales in fiscal 2024?")
res.answer, res.citations, res.retrieval.hits   # hits expose raw payload + score
```

## Frontend (`frontend/`)
Next.js static export (raspberry/serif design from `frontend/_design`). Build it,
then the backend mount at `/` picks it up automatically.
```bash
cd app/frontend
npm install
npm run build                 # → app/frontend/out  (served by FastAPI at /)
# restart uvicorn (no --reload) so the static mount is registered, then open http://localhost:8000

# dev loop (hot reload against a running backend):
NEXT_PUBLIC_API_BASE=http://localhost:8000 npm run dev   # http://localhost:3000
```
Features: streamed Markdown answers (GFM tables), inline numbered citations →
clickable chip with a source popover (metadata + verbatim chunk), expandable
Sources list, and a hamburger sidebar to browse / resume / start conversations.
