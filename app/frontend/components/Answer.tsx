"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeCite from "../lib/rehype-cite";
import Citation from "./Citation";
import type { CitationMeta } from "../lib/types";

/** Renders the assistant answer: GFM markdown with inline [n] citations turned
 *  into interactive chips (via the rehype-cite plugin → <cite> → <Citation>). */
export default function Answer({
  content,
  citations,
  streaming,
}: {
  content: string;
  citations: CitationMeta[];
  streaming?: boolean;
}) {
  const byIndex = new Map(citations.map((c) => [c.index, c]));

  return (
    <div className="md">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeCite]}
        components={{
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          cite: ({ node }: any) => {
            const idx = Number(node?.properties?.dataIndex);
            return <Citation citation={byIndex.get(idx)} />;
          },
        }}
      >
        {content}
      </ReactMarkdown>
      {streaming && <span className="caret" />}
    </div>
  );
}
