"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Sidebar from "../components/Sidebar";
import Thread from "../components/Thread";
import Composer from "../components/Composer";
import { askStream, getConversation, listConversations } from "../lib/api";
import type { ChatMessage, Conversation } from "../lib/types";

export default function Page() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [busy, setBusy] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);

  const refreshConversations = useCallback(() => {
    listConversations().then(setConversations).catch(() => {});
  }, []);

  useEffect(() => { refreshConversations(); }, [refreshConversations]);

  // Keep the view pinned to the latest content while streaming.
  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages]);

  function startNew() {
    setConversationId(null);
    setMessages([]);
  }

  async function selectConversation(id: string) {
    if (busy) return;
    try {
      const { conversation, messages } = await getConversation(id);
      setConversationId(conversation.id);
      setMessages(messages.map((m) => ({ ...m, citations: m.citations ?? [] })));
    } catch { /* ignore */ }
  }

  // Mutate the trailing (assistant) message in place.
  function patchLast(patch: Partial<ChatMessage> | ((m: ChatMessage) => ChatMessage)) {
    setMessages((prev) => {
      const next = prev.slice();
      const last = next[next.length - 1];
      next[next.length - 1] = typeof patch === "function" ? patch(last) : { ...last, ...patch };
      return next;
    });
  }

  async function send(question: string) {
    if (busy) return;
    setBusy(true);
    setMessages((prev) => [
      ...prev,
      { role: "user", content: question, citations: [] },
      { role: "assistant", content: "", citations: [], streaming: true },
    ]);

    let newConversation = false;
    try {
      for await (const ev of askStream(question, conversationId)) {
        if (ev.type === "conversation") {
          if (ev.conversation_id !== conversationId) {
            newConversation = conversationId === null;
            setConversationId(ev.conversation_id);
          }
        } else if (ev.type === "meta") {
          patchLast({ citations: ev.citations });
        } else if (ev.type === "token") {
          patchLast((m) => ({ ...m, content: m.content + ev.text }));
        } else if (ev.type === "done") {
          patchLast((m) => ({ ...m, content: ev.answer, streaming: false }));
        }
      }
    } catch {
      patchLast((m) => ({
        ...m,
        content: m.content || "Something went wrong reaching the server.",
        streaming: false,
      }));
    } finally {
      setBusy(false);
      // Refresh the sidebar so a freshly-created thread (titled from the question) appears.
      if (newConversation) refreshConversations();
    }
  }

  return (
    <div className="app">
      <div className="topbar">
        <button className="hamburger" aria-label="Toggle conversations" onClick={() => setSidebarOpen((o) => !o)}>
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
            <path d="M4 6h16M4 12h16M4 18h16" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
          </svg>
        </button>
        <div className="brand">
          <span className="logo">eliza</span>
          <span className="div">/</span>
          <span className="sub">EDGAR Research Assistant</span>
        </div>
        <nav className="topnav">
          <a href="/" className="active">Chat</a>
          <a href="/eval/">Eval</a>
        </nav>
        <div className="meta"><b>246</b> filings · <b>54</b> companies · 10-K &amp; 10-Q</div>
      </div>

      <div className="body-row">
        <Sidebar
          open={sidebarOpen}
          conversations={conversations}
          activeId={conversationId}
          onNew={startNew}
          onSelect={selectConversation}
        />
        <div className="main">
          <div className="scroll" ref={scrollRef}>
            <Thread messages={messages} onSuggest={send} />
          </div>
          <Composer onSend={send} busy={busy} />
        </div>
      </div>
    </div>
  );
}
