"use client";

import { useRef, useState } from "react";

export default function Composer({
  onSend,
  busy,
}: {
  onSend: (q: string) => void;
  busy: boolean;
}) {
  const [value, setValue] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);

  function grow() {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 160) + "px";
  }

  function submit() {
    const q = value.trim();
    if (!q || busy) return;
    onSend(q);
    setValue("");
    if (ref.current) ref.current.style.height = "auto";
  }

  return (
    <div className="composer-wrap">
      <div className="composer">
        <div className="input">
          <textarea
            ref={ref}
            rows={1}
            placeholder="Ask about any 10-K or 10-Q filing…"
            value={value}
            onChange={(e) => { setValue(e.target.value); grow(); }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); }
            }}
          />
          <button className="send" aria-label="Send" disabled={busy || !value.trim()} onClick={submit}>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
              <path d="M5 12h14M13 6l6 6-6 6" stroke="white" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
        </div>
        <div className="foot-note">
          One grounded answer per question · every claim cites a source filing · no answer beyond the corpus
        </div>
      </div>
    </div>
  );
}
