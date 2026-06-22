// Tiny rehype plugin: turn inline citation markers like [1] or [1][3] in the
// rendered answer into <cite data-index="n"> elements, which Answer.tsx maps to
// the interactive <Citation> chip. Runs on the hast tree (post-markdown), so it
// never touches the Markdown source or fenced code.

type HastNode = {
  type: string;
  tagName?: string;
  value?: string;
  properties?: Record<string, unknown>;
  children?: HastNode[];
};

const CITE_RE = /\[(\d+)\]/g;
const HAS_CITE = /\[\d+\]/; // non-global membership test (no lastIndex state)
const SKIP = new Set(["code", "pre"]);

function splitText(value: string): HastNode[] {
  const out: HastNode[] = [];
  let last = 0;
  for (const m of value.matchAll(CITE_RE)) {
    const start = m.index!;
    if (start > last) out.push({ type: "text", value: value.slice(last, start) });
    out.push({
      type: "element",
      tagName: "cite",
      properties: { dataIndex: m[1] },
      children: [{ type: "text", value: m[0] }],
    });
    last = start + m[0].length;
  }
  if (last === 0) return [{ type: "text", value }]; // no match → unchanged
  if (last < value.length) out.push({ type: "text", value: value.slice(last) });
  return out;
}

function walk(node: HastNode): void {
  if (!node.children) return;
  if (node.tagName && SKIP.has(node.tagName)) return;
  const next: HastNode[] = [];
  for (const child of node.children) {
    if (child.type === "text" && child.value && HAS_CITE.test(child.value)) {
      next.push(...splitText(child.value));
    } else {
      walk(child);
      next.push(child);
    }
  }
  node.children = next;
}

export default function rehypeCite() {
  return (tree: HastNode) => walk(tree);
}
