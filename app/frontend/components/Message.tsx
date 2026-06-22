"use client";

import { useState } from "react";
import Answer from "./Answer";
import { metaLine } from "./Citation";
import type { ChatMessage, CitationMeta } from "../lib/types";

function referencedIndices(content: string): number[] {
  const seen = new Set<number>();
  for (const m of content.matchAll(/\[(\d+)\]/g)) seen.add(Number(m[1]));
  return [...seen].sort((a, b) => a - b);
}

function SourceCard({ citation }: { citation: CitationMeta }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="cite-card">
      <div className="top" onClick={() => setOpen((o) => !o)}>
        <div className="l">
          <span className="idx">{citation.index}</span>
          <div>
            <div className="nm">{(citation.company ?? citation.ticker)} · {citation.form_type}</div>
            <div className="mt">{metaLine(citation) || "—"}</div>
          </div>
        </div>
        <span className="toggle">{open ? "−" : "+"}</span>
      </div>
      {open && (
        <div className="body">
          <span className="quote">{citation.snippet}</span>
        </div>
      )}
    </div>
  );
}

function Sources({ content, citations }: { content: string; citations: CitationMeta[] }) {
  const byIndex = new Map(citations.map((c) => [c.index, c]));
  const cited = referencedIndices(content)
    .map((i) => byIndex.get(i))
    .filter((c): c is CitationMeta => Boolean(c));
  if (cited.length === 0) return null;
  return (
    <div className="sources">
      <div className="hd">
        <span className="ez-label">Sources</span>
        <span className="count">{cited.length} cited</span>
      </div>
      <div className="cards">
        {cited.map((c) => (
          <SourceCard key={c.index} citation={c} />
        ))}
      </div>
    </div>
  );
}

export default function Message({ message }: { message: ChatMessage }) {
  if (message.role === "user") {
    return (
      <div className="turn">
        <div className="q">
          <div className="ava">You</div>
          <div className="text">{message.content}</div>
        </div>
      </div>
    );
  }
  return (
    <div className="turn">
      <div className="a">
        <div className="row-label">
          <span className="dot" />
          <span className="ez-label" style={{ color: "var(--accent)" }}>Grounded answer</span>
        </div>
        {message.content === "" && message.streaming ? (
          <div className="thinking"><span /><span /><span /></div>
        ) : (
          <Answer
            content={message.content}
            citations={message.citations}
            streaming={message.streaming}
          />
        )}
        {!message.streaming && (
          <Sources content={message.content} citations={message.citations} />
        )}
      </div>
    </div>
  );
}
