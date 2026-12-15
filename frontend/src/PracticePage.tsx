import { UsageChip, AiThinking } from "./UsageUi";
import { useLayoutEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  Play,
  Code2,
  Braces,
  RotateCcw,
  FlaskConical,
  MessagesSquare,
  Terminal,
} from "lucide-react";
import type { Problem, Result, Submission } from "./types";
import { useLoad, write } from "./api";
import { Action, Heading, Loading, MD, Notice, useFlows } from "./ui";
export function PracticePage() {
  const [params, set] = useSearchParams(),
    list = useLoad<Problem[]>("/practice/problems"),
    key = params.get("p") || list?.value?.[0]?.id || "",
    problem = useLoad<Problem>(key ? "/practice/problems/" + key : null),
    history = useLoad<Submission[]>(
      key ? "/practice/problems/" + key + "/submissions" : null,
    );
  return (
    <>
      <Heading title="算法与算子练习" />
      <div className="practicegrid">
        <aside className="practiceaside">
          {[
            ["algorithm", "LeetCode 常见题型"],
            ["operator", "推理算子"],
          ].map(([k, label]) => (
            <section key={k}>
              <h3>
                {k === "algorithm" ? <Braces size={16} /> : <Code2 size={16} />}{" "}
                {label}
              </h3>
              {list?.value
                ?.filter((p) => p.category === k)
                .map((p) => (
                  <button
                    className={key === p.id ? "active" : ""}
                    key={p.id}
                    onClick={() => set({ p: p.id })}
                  >
                    {p.title}
                  </button>
                ))}
            </section>
          ))}
          {problem?.value && <Statement p={problem.value} />}
        </aside>
        {problem?.value && history?.value ? (
          <Editor key={key} p={problem.value} history={history.value} />
        ) : (
          <Loading error={problem?.error || history?.error || list?.error} />
        )}
      </div>
    </>
  );
}
function Statement({ p }: { p: Problem }) {
  return (
    <section className="statement">
      <h3>题目说明</h3>
      <MD>{p.prompt_md}</MD>
      <h4>输入与输出</h4>
      <code>{p.io_spec}</code>
      <h4>示例</h4>
      {p.examples.map((e, i) => (
        <pre key={i}>
          输入 {JSON.stringify(e.input)}
          {"\n"}输出 {JSON.stringify(e.expected)}
        </pre>
      ))}
      {p.hints.map((t, i) => (
        <details className="fold" key={i}>
          <summary>提示 {i + 1}</summary>
          <MD>{t}</MD>
        </details>
      ))}
      <details className="fold">
        <summary>查看参考实现</summary>
        <pre>{p.reference_code}</pre>
      </details>
    </section>
  );
}
function Editor({ p, history }: { p: Problem; history: Submission[] }) {
  const latest = history[0],
    [code, setCode] = useState(latest?.code ?? p.starter_code),
    [run, setRun] = useState<Submission | undefined>(
      history.find((s) => s.code === latest?.code && s.execution_result),
    ),
    [review, setReview] = useState<Submission | undefined>(
      history.find((s) => s.code === latest?.code && s.ai_review),
    ),
    [busy, wait] = useState(""),
    [error, fail] = useState(""),
    area = useRef<HTMLTextAreaElement>(null),
    gutter = useRef<HTMLDivElement>(null),
    flows = useFlows(),
    sel = useRef<[number, number] | null>(null);
  useLayoutEffect(() => {
    if (sel.current) {
      area.current?.setSelectionRange(...sel.current);
      sel.current = null;
    }
  }, [code]);
  async function submit(operation: "run" | "review") {
    if (busy || !code.trim()) return;
    wait(operation);
    fail("");
    try {
      const result = await write<Submission>(
        "/practice/problems/" + p.id + "/" + operation,
        "POST",
        {
          code,
          ...(operation === "review" && run?.code === code
            ? { submission_id: run.id }
            : {}),
        },
      );
      if (operation === "run") setRun(result);
      else setReview(result);
    } catch (e) {
      fail((e as Error).message);
    } finally {
      wait("");
    }
  }
  const execution = run?.code === code ? run.execution_result : null,
    notes = review?.code === code ? review.ai_review : null;
  return (
    <div className="practicework">
      {busy === "review" && (
        <AiThinking label="Codex 正在审阅代码并生成追问…" />
      )}
      <div className="sectionline">
        <h2>{p.title}</h2>
        <span className="badge">Python 3.12</span>
      </div>
      <div className="codepanel">
        <div className="codetitle">
          <span>
            <Terminal size={15} /> solution.py
          </span>
          <button onClick={() => setCode(p.starter_code)}>
            <RotateCcw size={12} />
            恢复初始代码
          </button>
        </div>
        <div className="editorarea">
          <div ref={gutter} className="gutter" aria-hidden="true">
            {code.split("\n").map((_, i) => (
              <div key={i}>{i + 1}</div>
            ))}
          </div>
          <textarea
            ref={area}
            aria-label="Python 代码编辑器"
            wrap="off"
            spellCheck={false}
            value={code}
            onScroll={(e) => {
              if (gutter.current)
                gutter.current.scrollTop = e.currentTarget.scrollTop;
            }}
            onChange={(e) => setCode(e.target.value)}
            onKeyDown={(e) => {
              if (e.ctrlKey && e.key === "Enter") {
                e.preventDefault();
                void submit("run");
              }
              if (e.key === "Tab") {
                e.preventDefault();
                const el = e.currentTarget,
                  a = el.selectionStart,
                  b = el.selectionEnd;
                if (!e.shiftKey && a === b) {
                  sel.current = [a + 4, a + 4];
                  setCode(code.slice(0, a) + "    " + code.slice(b));
                  return;
                }
                const start = code.lastIndexOf("\n", a - 1) + 1,
                  segment = code.slice(start, b);
                const updated = segment
                  .split("\n")
                  .map((line) =>
                    e.shiftKey
                      ? line.replace(/^( {1,4}|\t)/, "")
                      : "    " + line,
                  )
                  .join("\n");
                sel.current = [start, start + updated.length];
                setCode(code.slice(0, start) + updated + code.slice(b));
              }
            }}
          />
        </div>
      </div>
      <div className="actions">
        <button
          className="primary"
          disabled={!!busy || !code.trim()}
          onClick={() => submit("run")}
        >
          <Play size={15} />
          {busy === "run" ? "正在实测…" : "运行实测"} <kbd>Ctrl ↵</kbd>
        </button>
        <button
          disabled={!!busy || !code.trim()}
          onClick={() => submit("review")}
        >
          <MessagesSquare size={15} />
          {busy === "review" ? "正在审阅…" : "请 AI 点评代码"}
        </button>
      </div>
      {error && <Notice error>{error}</Notice>}
      <section className="resultpanel">
        <h2>
          <FlaskConical size={18} />
          实际运行测试结果
        </h2>
        {execution ? (
          <Results result={execution} />
        ) : (
          <p className="muted">运行当前代码后查看逐例结果。</p>
        )}
      </section>
      <section className="resultpanel aireview">
        <h2>
          <MessagesSquare size={18} />
          AI 代码审阅与追问
        </h2>
        <span className="badge">由 Codex 阅读代码生成 · 非实际运行结果</span>
        {notes ? (
          <>
            <UsageChip usage={notes.usage} />
            <MD>{notes.review_md}</MD>
            <blockquote>{notes.followup_question}</blockquote>
            <Action
              run={() =>
                flows.ask(
                  {},
                  p.title + "\n" + notes.followup_question + "\n\n" + code,
                )
              }
            >
              继续追问
            </Action>
          </>
        ) : (
          <p className="muted">点击「请 AI 点评代码」获取审阅。</p>
        )}
      </section>
    </div>
  );
}
function formatError(value: number | null) {
  if (value === null) return "—";
  if (value > 0 && value < 1e-4) return value.toExponential(2);
  return String(Number(value.toPrecision(6)));
}

function Results({ result: r }: { result: Result }) {
  return (
    <>
      <div className="row">
        <span className={"badge " + (r.passed ? "green" : "red")}>
          {r.passed ? "全部通过" : "未通过"}
        </span>
        <span className="mono">{r.elapsed_ms} ms</span>
      </div>
      {r.timed_out && <Notice>运行超过 10 秒，子进程已终止。</Notice>}
      <div className="tablewrap">
        <table>
          <thead>
            <tr>
              {["输入参数", "期望", "实际输出", "max_abs_err", "结果"].map(
                (t) => (
                  <th key={t}>{t}</th>
                ),
              )}
            </tr>
          </thead>
          <tbody>
            {r.cases.map((c, i) => (
              <tr key={i}>
                <td>
                  <code>{JSON.stringify(c.input)}</code>
                </td>
                <td>
                  <code>{JSON.stringify(c.expected)}</code>
                </td>
                <td>
                  <code>{JSON.stringify(c.actual)}</code>
                  {c.error && <div className="red">{c.error}</div>}
                </td>
                <td
                  className="mono whitespace-nowrap"
                  title={c.max_abs_err?.toString()}
                >
                  {formatError(c.max_abs_err)}
                </td>
                <td
                  className={`whitespace-nowrap ${c.passed ? "verified" : "red"}`}
                >
                  {c.passed ? "通过" : "失败"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {[
        ["stdout", r.stdout],
        ["stderr", r.stderr],
      ].map(([k, v]) => (
        <details key={k} open={!!v} className="fold">
          <summary>{k}</summary>
          <pre>{v || "无输出"}</pre>
        </details>
      ))}
    </>
  );
}
