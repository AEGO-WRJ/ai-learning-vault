import { Link } from "react-router-dom";
import type { Root, PhrasingContent, Parent } from "mdast";
import { visit } from "unist-util-visit";
import MermaidFigure from "./MermaidFigure";
import { MonographDiagram } from "./MonographDiagrams";
function wikiLinks() {
  return (tree: Root) => {
    visit(tree, (node, index, parent) => {
      if (node.type === "link" || node.type === "linkReference") return "skip";
      if (node.type !== "text" || !parent || index === undefined) return;
      const chunks: PhrasingContent[] = [];
      let start = 0;
      for (const match of node.value.matchAll(
        /\[\[([\w.-]+)(?:\|([^\]\n]+))?\]\]/g,
      )) {
        chunks.push(
          { type: "text", value: node.value.slice(start, match.index) },
          {
            type: "link",
            url: "/entries/" + encodeURIComponent(match[1]),
            children: [{ type: "text", value: match[2] || match[1] }],
          },
        );
        start = match.index! + match[0].length;
      }
      if (!chunks.length) return;
      chunks.push({ type: "text", value: node.value.slice(start) });
      (parent as Parent).children.splice(index, 1, ...chunks);
      return index + chunks.length;
    });
  };
}
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";
export default function RenderedMarkdown({ text }: { text: string }) {
  return (
    <Markdown
      remarkPlugins={[remarkGfm, remarkMath, wikiLinks]}
      rehypePlugins={[rehypeKatex]}
      components={{
        a: ({ href, children }) =>
          href?.startsWith("/entries/") ? (
            <Link className="wiki-link" to={href}>
              {children}
            </Link>
          ) : (
            <a href={href}>{children}</a>
          ),
        pre: ({ node, children }) => {
          const el = node?.children[0];
          if (el?.type === "element" && el.tagName === "code") {
            const cls = el.properties.className;
            const text = el.children
              .map((c) => (c.type === "text" ? c.value : ""))
              .join("")
              .trim();
            if (Array.isArray(cls) && cls.includes("language-mermaid"))
              return <MermaidFigure code={text} />;
            if (Array.isArray(cls) && cls.includes("language-diagram"))
              return <MonographDiagram id={text} />;
          }
          return <pre>{children}</pre>;
        },
        table: ({ children }) => (
          <div
            className="table-scroll"
            role="region"
            aria-label="正文表格"
            tabIndex={0}
          >
            <table>{children}</table>
          </div>
        ),
      }}
    >
      {text}
    </Markdown>
  );
}
