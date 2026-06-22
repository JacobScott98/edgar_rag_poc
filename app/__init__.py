"""EDGAR RAG application layer: retrieval + generation + chat API.

Reusable building blocks (rag, llm, prompt, chat) sit under `app.backend`; the
FastAPI server is `app.backend.server`. Everything is importable outside the ASGI
process (e.g. an eval pipeline) — the server is just one consumer.
"""
