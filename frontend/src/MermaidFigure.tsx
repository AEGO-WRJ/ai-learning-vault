import { useEffect, useState } from "react";
let sequence = 0;
let queue = Promise.resolve();
export default function MermaidFigure({ code }: { code: string }) {
  const [svg, setSvg] = useState("");
  const [error, setError] = useState(false);
  useEffect(() => {
    let version = 0;
    function draw() {
      const current = ++version;
      setError(false);
      queue = queue
        .then(async () => {
          if (current !== version) return;
          const { default: mermaid } = await import("mermaid");
          const style = getComputedStyle(document.documentElement);
          const color = (key: string) =>
            style.getPropertyValue("--" + key).trim();
          mermaid.initialize({
            startOnLoad: false,
            securityLevel: "strict",
            theme: "base",
            suppressErrorRendering: true,
            secure: [
              "securityLevel",
              "theme",
              "themeVariables",
              "themeCSS",
              "flowchart",
              "maxTextSize",
              "startOnLoad",
              "secure",
            ],
            flowchart: { htmlLabels: false },
            themeVariables: {
              darkMode: document.documentElement.dataset.theme === "dark",
              primaryColor: color("bg-subtle"),
              secondaryColor: color("accent-cobalt-soft"),
              tertiaryColor: color("bg-surface"),
              primaryTextColor: color("ink-primary"),
              primaryBorderColor: color("ink-muted"),
              lineColor: color("accent-cobalt"),
              background: color("bg-surface"),
            },
          });
          const rendered = await mermaid.render(
            "monofigure" + ++sequence,
            code,
          );
          if (current === version) setSvg(rendered.svg);
        })
        .catch(() => {
          if (current === version) {
            setSvg("");
            setError(true);
          }
        });
    }
    draw();
    const observer = new MutationObserver(draw);
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme"],
    });
    return () => {
      ++version;
      observer.disconnect();
    };
  }, [code]);
  if (error)
    return (
      <figure>
        <figcaption>图解语法未能解析</figcaption>
        <pre>
          <code>{code}</code>
        </pre>
      </figure>
    );
  return svg ? (
    <img
      className="mermaid-figure"
      alt="Mermaid 工程图解"
      src={"data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg)}
    />
  ) : (
    <p>正在绘制图解…</p>
  );
}
