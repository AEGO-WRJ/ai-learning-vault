import { useState } from "react";
import { Link } from "react-router-dom";
import { Action, Heading, Loading } from "./ui";
import { write, enc } from "./api";
import { ProgressBar, useGrowth } from "./GrowthUi";
import type { XpEvent } from "./types";

const attributes = {
  theory: "理论洞察",
  engineering: "工程实现",
  interview: "面试实战",
};
const stats = {
  mastered_entries: "已点亮词条",
  passed_problems: "跑通练习",
  mock_interviews: "模拟面试",
  real_interviews: "真实面试",
  reviewed_questions: "复盘真题",
};
function destination(event: XpEvent) {
  const base: Record<string, string> = {
    entry: "/entries/",
    practice: "/practice?p=",
    mock: "/interview?s=",
    real_interview: "/real-interviews?s=",
  };
  return base[event.ref_type] + enc(event.ref_id);
}
export function GrowthPage() {
  const data = useGrowth(),
    [selected, select] = useState("architecture"),
    [rules, showRules] = useState(false);
  const growth = data?.value;
  if (!growth) return <Loading error={data?.error} />;
  const branch =
    growth.skill_tree.find((b) => b.id === selected) || growth.skill_tree[0];
  return (
    <div className="growth-page">
      <Heading title="成长与技能树" />
      <section className="growth-hero">
        <div className="row">
          <span className="lv-pill">Lv.{growth.level}</span>
          <h2>{growth.title}</h2>
          <strong>{growth.total_xp} XP</strong>
        </div>
        <ProgressBar value={growth.progress_percent} label="总等级进度" />
        <small>
          还差 {growth.next_level_xp - growth.current_level_xp} XP 升至 Lv.
          {growth.level + 1}
        </small>
        <dl>
          {Object.entries(stats).map(([k, v]) => (
            <div key={k}>
              <dt>{v}</dt>
              <dd>{growth.stats[k]}</dd>
            </div>
          ))}
        </dl>
      </section>
      <div className="attr-grid">
        {growth.attributes.map((a) => (
          <section key={a.id}>
            <h3>
              {a.name} <small>Lv.{a.level}</small>
            </h3>
            <ProgressBar value={a.progress_percent} label={a.name} />
            <small>
              {a.current_level_xp} / {a.next_level_xp} XP · 累计 {a.total_xp}
            </small>
          </section>
        ))}
      </div>
      <section className="skill-tree">
        <h2>技术技能树</h2>
        <div className="branch-switch">
          {growth.skill_tree.map((b) => (
            <button
              key={b.id}
              aria-pressed={b.id === selected}
              onClick={() => select(b.id)}
            >
              {b.title.split("、").slice(1).join("、")}{" "}
              <small>
                {b.mastered_count}/{b.total_count}
              </small>
              <ProgressBar
                value={(100 * b.mastered_count) / (b.total_count || 1)}
                label={b.title}
              />
            </button>
          ))}
        </div>
        {branch.sections.map((s) => (
          <section
            key={s.id}
            className={
              "tree-tier " +
              (s.nodes.some((n) => n.status === "mastered") ? "lit" : "")
            }
          >
            <h3>{s.title}</h3>
            <div>
              {s.nodes.map((n) => (
                <article key={n.id} className={"tree-node " + n.status}>
                  <small>
                    <i />
                    {
                      {
                        mastered: "已点亮",
                        in_progress: "探索中",
                        unstarted: "未开始",
                      }[n.status]
                    }
                  </small>
                  <Link to={n.route}>{n.title}</Link>
                  <p>{n.summary}</p>
                  {n.kind === "concept" ? (
                    <Action
                      disabled={n.status === "mastered"}
                      run={() =>
                        write("/entries/" + enc(n.id) + "/mastery", "POST", {
                          mastered: true,
                        })
                      }
                    >
                      {n.status === "mastered" ? "已掌握" : "点亮 (+25 XP)"}
                    </Action>
                  ) : (
                    <Link className="practice-link" to={n.route}>
                      {n.status === "mastered"
                        ? "已实测通过"
                        : "实测通过自动点亮"}
                    </Link>
                  )}
                </article>
              ))}
            </div>
          </section>
        ))}
      </section>
      <div className="tabs">
        {["经验流水", "经验规则"].map((t, i) => (
          <button
            key={t}
            className={rules === Boolean(i) ? "on" : ""}
            onClick={() => showRules(Boolean(i))}
          >
            {t}
          </button>
        ))}
      </div>
      <div className="growth-ledger">
        <table>
          <thead>
            <tr>
              <th>动作</th>
              <th>属性</th>
              <th>经验</th>
              <th>{rules ? "计入条件" : "记录时间"}</th>
            </tr>
          </thead>
          <tbody>
            {rules
              ? growth.rules.map((r) => (
                  <tr key={r.action}>
                    <td>{r.label}</td>
                    <td>{attributes[r.attribute]}</td>
                    <td>{r.amounts}</td>
                    <td>{r.condition}</td>
                  </tr>
                ))
              : growth.recent_events.map((e) => (
                  <tr key={e.id}>
                    <td>
                      {e.ref_exists ? (
                        <Link to={destination(e)}>{e.label}</Link>
                      ) : (
                        e.label
                      )}
                    </td>
                    <td>{attributes[e.attribute]}</td>
                    <td>+{e.amount}</td>
                    <td>
                      {new Date(
                        e.created_at.replace(" ", "T") + "Z",
                      ).toLocaleString()}
                    </td>
                  </tr>
                ))}
            {!rules && !growth.recent_events.length && (
              <tr>
                <td colSpan={4}>
                  尚无经验记录。点亮一个已掌握的词条即可开始。
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
