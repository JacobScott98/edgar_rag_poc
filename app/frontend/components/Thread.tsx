"use client";

import Message from "./Message";
import type { ChatMessage } from "../lib/types";

const SUGGESTIONS = [
  "How did Apple's services revenue trend in fiscal 2024 versus 2023?",
  "Compare JPMorgan and Bank of America net interest income for 2024.",
  "What were Coca-Cola's net operating revenues in Q1 2023?",
];

export default function Thread({
  messages,
  onSuggest,
}: {
  messages: ChatMessage[];
  onSuggest: (q: string) => void;
}) {
  if (messages.length === 0) {
    return (
      <div className="col">
        <div className="hero">
          <div className="ez-display">
            Ask the filings<span className="ez-dot">.</span>
          </div>
          <p>
            Grounded answers over 246 SEC 10-K &amp; 10-Q filings from 54 companies —
            every claim cites the source filing.
          </p>
          <div className="chips">
            {SUGGESTIONS.map((s) => (
              <button key={s} className="suggest" onClick={() => onSuggest(s)}>
                {s}
              </button>
            ))}
          </div>
        </div>
      </div>
    );
  }
  return (
    <div className="col">
      <div className="turns">
        {messages.map((m, i) => (
          <Message key={m.id ?? i} message={m} />
        ))}
      </div>
    </div>
  );
}
