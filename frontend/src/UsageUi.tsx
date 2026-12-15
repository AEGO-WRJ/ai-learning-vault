import { createContext, useContext, useEffect, useState } from "react";
import { Cpu } from "lucide-react";
import { Link } from "react-router-dom";
import type { Usage, UsageSummary, QuotaWindow } from "./types";
import { Modal } from "./ui";

export const UsageContext = createContext<UsageSummary | undefined>(undefined);
export function formatTokens(n: number | null | undefined) {
  if (n == null) return "—";
  return n >= 1e6
    ? +(n / 1e6).toFixed(1) + "M"
    : n >= 1000
      ? +(n / 1000).toFixed(1) + "k"
      : String(n);
}
export function formatWindowLabel(minutes: number | null) {
  return minutes === 10080
    ? "周额度"
    : minutes
      ? Math.round(minutes / 60) + "h 额度"
      : "额度";
}
export function formatResetTime(ts?: number | null) {
  return ts ? new Date(ts * 1000).toLocaleString("zh-CN") + " 重置" : "";
}
export function UsageChip({ usage: u }: { usage?: Usage | null }) {
  if (!u || (!u.total_tokens && !u.model)) return null;
  const tooltip = [
    u.model,
    u.reasoning_effort,
    "输入（含缓存） " + (u.input_tokens ?? "—"),
    "缓存 " + (u.cached_input_tokens ?? "—"),
    "输出（含思考） " + (u.output_tokens ?? "—"),
    "思考 " + (u.reasoning_tokens ?? "—"),
    "总计 " + (u.total_tokens ?? "—"),
    "耗时 " + (u.duration_ms ?? "—") + " ms",
  ]
    .filter(Boolean)
    .join(" · ");
  return (
    <span className="usage-chip" title={tooltip}>
      {u.model || "Codex"} · {formatTokens(u.total_tokens)} tok （入{" "}
      {formatTokens(u.input_tokens)} / 出 {formatTokens(u.output_tokens)}）
      {u.reasoning_tokens ? " 思考 " + formatTokens(u.reasoning_tokens) : ""}
      {u.cached_input_tokens ? " · 含缓存" : ""}
    </span>
  );
}
export function AiThinking({
  label,
  model,
  effort,
}: {
  label: string;
  model?: string;
  effort?: string;
}) {
  const state = useContext(UsageContext),
    [elapsed, tick] = useState(0);
  useEffect(() => {
    const start = performance.now();
    const timer = setInterval(() => tick(performance.now() - start), 250);
    return () => clearInterval(timer);
  }, []);
  return (
    <span className="ai-thinking" role="status">
      <i />
      {label}
      <small>
        {model || state?.active_model || "Codex 默认"}{" "}
        {effort || state?.reasoning_effort} · {(elapsed / 1000).toFixed(1)}s
      </small>
    </span>
  );
}
function Meter({ w, detail }: { w: QuotaWindow; detail?: boolean }) {
  const pct = w.remaining_percent;
  return (
    <div className="quota-window">
      <div>
        {formatWindowLabel(w.window_minutes)} <span>剩余 {pct}%</span>
      </div>
      <progress
        aria-label={formatWindowLabel(w.window_minutes) + "剩余"}
        value={pct}
        max={100}
        style={
          {
            "--meter-color":
              pct < 10
                ? "var(--signal-danger)"
                : pct <= 30
                  ? "var(--signal-caution)"
                  : "var(--accent-cobalt)",
          } as React.CSSProperties
        }
      />
      {detail && <small>{formatResetTime(w.resets_at)}</small>}
    </div>
  );
}
const features: Record<string, string> = {
  qa: "问答",
  synthesize: "整理草稿",
  interview_start: "面试开场",
  interview_hint: "面试提示",
  interview_answer: "面试追问",
  interview_finish: "面试复盘",
  practice_review: "代码评阅",
  paper_discover: "论文精选",
  project_card: "项目卡",
  "skill:concept-monograph": "概念专著",
  "skill:paper-deep-dive": "论文精读",
  "skill:knowledge-expand-update": "词条扩充",
};
export function UsagePanel({ compact = false }: { compact?: boolean }) {
  const s = useContext(UsageContext),
    q = s?.quota;
  return (
    <div className="usage-panel">
      <strong>
        <Cpu size={14} /> {s?.active_model || "Codex 默认"}{" "}
        <small>{s?.reasoning_effort}</small>
      </strong>
      {q?.primary && <Meter w={q.primary} detail={!compact} />}{" "}
      {q?.secondary && <Meter w={q.secondary} detail={!compact} />}
      {!q && <small>额度：待首次调用同步</small>}
      {compact ? (
        <small>今日 {formatTokens(s?.totals.today.total_tokens)} tok</small>
      ) : (
        <>
          {q && (
            <p>
              来自本地 Codex 遥测 · {q.plan_type || "计划未报告"}{" "}
              {q.observed_at && new Date(q.observed_at).toLocaleString("zh-CN")}
              {q.credits &&
                " · 点数 " +
                  (q.credits.unlimited
                    ? "不限"
                    : (q.credits.balance ?? "未报告"))}
            </p>
          )}
          <div className="tablewrap">
            <table>
              <thead>
                <tr>
                  {[
                    "已报告用量",
                    "调用",
                    "输入",
                    "缓存",
                    "输出",
                    "思考",
                    "总计",
                  ].map((x) => (
                    <th key={x}>{x}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {(["today", "all_time"] as const).map((k) => (
                  <tr key={k}>
                    <th>{k === "today" ? "今日" : "累计"}</th>
                    {(
                      [
                        "calls",
                        "input_tokens",
                        "cached_input_tokens",
                        "output_tokens",
                        "reasoning_tokens",
                        "total_tokens",
                      ] as const
                    ).map((f) => (
                      <td key={f}>
                        {s?.totals[k][f]?.toLocaleString() ?? "—"}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <h3>最近调用</h3>
          {s?.recent.length ? (
            <div className="tablewrap">
              <table>
                <thead>
                  <tr>
                    {["功能", "模型", "Token", "耗时", "时间"].map((x) => (
                      <th key={x}>{x}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {s.recent.map((e) => (
                    <tr key={e.id}>
                      <td>{features[e.feature] || e.feature}</td>
                      <td>{e.model || "—"}</td>
                      <td>{e.total_tokens?.toLocaleString() ?? "—"}</td>
                      <td>{e.duration_ms ?? "—"} ms</td>
                      <td>
                        {new Date(
                          e.created_at.replace(" ", "T") + "Z",
                        ).toLocaleString("zh-CN")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p>暂无调用记录</p>
          )}
        </>
      )}
    </div>
  );
}
export function GlobalQuotaCard() {
  const [open, show] = useState(false);
  return (
    <section className="global-quota">
      <UsagePanel compact />
      <button onClick={() => show(true)}>明细</button>
      {open && (
        <Modal title="模型用量与额度" close={() => show(false)}>
          <UsagePanel />
          <Link to="/settings" onClick={() => show(false)}>
            切换模型与设置
          </Link>
        </Modal>
      )}
    </section>
  );
}
