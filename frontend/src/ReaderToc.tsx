import { useEffect, useState, type RefObject } from "react";
export function ReaderToc({ root }: { root: RefObject<HTMLDivElement> }) {
  const [headings, set] = useState<
      { id: string; title: string; sub: boolean }[]
    >([]),
    [active, highlight] = useState("");
  useEffect(() => {
    const el = root.current;
    if (!el) return;
    let nodes: HTMLElement[] = [];
    let targets: string[] = [];
    const spy = () => {
      let id = targets[0] || "";
      for (const [index, n] of nodes.entries()) {
        if (n.getBoundingClientRect().top > 110) break;
        id = targets[index];
      }
      highlight(id);
    };
    const scan = () => {
      nodes = Array.from(
        el.querySelectorAll<HTMLElement>("h2,h3,details > summary"),
      ).filter((n) => n.getClientRects().length > 0);
      const seen = new Map<string, number>();
      const items = nodes.map((n, i) => {
        const section = n.closest("section[id]");
        const top = n.tagName === "H2" && n.parentElement === section;
        const base = section?.id || "reader";
        const index = (seen.get(base) || 0) + 1;
        seen.set(base, index);
        const id = top && section ? section.id : base + "-heading-" + (section ? index : i);
        if (!top) n.id = id;
        return {
          id,
          title: n.textContent || "",
          sub: n.tagName === "H3",
        };
      });
      targets = items.map((item) => item.id);
      set(items);
      spy();
    };
    scan();
    const observer = new MutationObserver(scan);
    observer.observe(el, {
      subtree: true,
      childList: true,
      characterData: true,
      attributes: true,
      attributeFilter: ["open"],
    });
    window.addEventListener("scroll", spy, true);
    return () => {
      observer.disconnect();
      window.removeEventListener("scroll", spy, true);
    };
  }, [root]);
  return (
    <nav className="reader-toc" aria-label="页内目录">
      <strong>本页目录</strong>
      {headings.map((h) => (
        <a
          key={h.id}
          className={h.sub ? "toc-sub" : ""}
          aria-current={active === h.id ? "location" : undefined}
          href={"#" + h.id}
          onClick={(e) => {
            e.preventDefault();
            document
              .getElementById(h.id)
              ?.scrollIntoView({ behavior: "smooth", block: "start" });
          }}
        >
          {h.title}
        </a>
      ))}
    </nav>
  );
}
