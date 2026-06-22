"use client";

import type { Conversation } from "../lib/types";

export default function Sidebar({
  open,
  conversations,
  activeId,
  onNew,
  onSelect,
}: {
  open: boolean;
  conversations: Conversation[];
  activeId: string | null;
  onNew: () => void;
  onSelect: (id: string) => void;
}) {
  return (
    <aside className={`sidebar${open ? " open" : ""}`}>
      <div className="inner">
        <button className="new-chat" onClick={onNew}>
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none">
            <path d="M12 5v14M5 12h14" stroke="white" strokeWidth="2" strokeLinecap="round" />
          </svg>
          New chat
        </button>
        <div className="conv-head">
          <span className="ez-label">Conversations</span>
        </div>
        <div className="conv-list">
          {conversations.length === 0 && <div className="empty">No conversations yet.</div>}
          {conversations.map((c) => (
            <button
              key={c.id}
              className={`conv-item${c.id === activeId ? " active" : ""}`}
              onClick={() => onSelect(c.id)}
              title={c.title ?? "Untitled"}
            >
              {c.title ?? "Untitled"}
            </button>
          ))}
        </div>
      </div>
    </aside>
  );
}
