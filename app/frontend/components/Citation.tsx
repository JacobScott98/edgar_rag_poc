"use client";

import { useEffect, useRef, useState } from "react";
import type { CitationMeta } from "../lib/types";

// Compact metadata line for a source, skipping missing parts (e.g. page=NULL).
export function metaLine(c: CitationMeta): string {
  return [c.period, c.section, c.page != null ? `p.${c.page}` : null]
    .filter(Boolean)
    .join(" · ");
}

function chipLabel(c: CitationMeta): string {
  const base = `${c.ticker} ${c.form_type}`;
  return c.page != null ? `${base} · p.${c.page}` : base;
}

/** Inline numbered citation: a raspberry chip that opens a source popover. */
export default function Citation({ citation }: { citation?: CitationMeta }) {
  const [open, setOpen] = useState(false);
  const wrap = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => {
      if (wrap.current && !wrap.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", onDoc);
    return () => document.removeEventListener("mousedown", onDoc);
  }, [open]);

  // Citation referenced by the model but not in the returned set — show inertly.
  if (!citation) {
    return <span className="cite unknown" title="source unavailable">[?]</span>;
  }

  return (
    <span className="cite-pop-wrap" ref={wrap}>
      <span
        className={`cite${open ? " active" : ""}`}
        onClick={() => setOpen((o) => !o)}
        title={chipLabel(citation)}
      >
        {chipLabel(citation)}
      </span>
      {open && (
        <span className="cite-pop" role="dialog">
          <span className="nm">{(citation.company ?? citation.ticker)} · {citation.form_type}</span>
          <span className="mt">{metaLine(citation) || "—"}</span>
          <span className="quote">{citation.snippet}</span>
        </span>
      )}
    </span>
  );
}
