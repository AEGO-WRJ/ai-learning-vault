import { UsageChip } from "./UsageUi";
import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Plus, Mic, Lightbulb, SkipForward, CheckCheck } from "lucide-react";
import { useLoad, write } from "./api";
import {
  Action,
  Cites,
  Field,
  Heading,
  Honest,
  Loading,
  MD,
  Modal,
  useFlows,
} from "./ui";
import type { Entry, Interview, Mode, Problem, Turn, Citation } from "./types";
const modes: Record<Mode, string> = {
  project: "我的项目",
  paper: "读过的论文",
  topic: "基础专题",
  free: "真题重练",
  practice: "代码题",
};
export function InterviewPage() {
  const [params, set] = useSearchParams(),
    list = useLoad<Interview[]>("/interviews"),
    entries = useLoad<Entry[]>("/entries"),
    problems = useLoad<Problem[]>("/practice/problems"),
    id = params.get("s") || list?.value?.[0]?.id || "",
    [setup, show] = useState(false);
  return (
    <>
      <Heading title="AI 来问">
        {id && !setup && (
          <button className="primary" onClick={() => show(true)}>
            <Plus size={15} />
            开始新面试
          </button>
        )}
      </Heading>
      <div className="workbench interview">
        <aside className="history">
          <h3>面试记录</h3>
          {list?.value?.length === 0 && (
            <p className="history-hint">完成面试后，复盘与原回答会保存在这里</p>
          )}
          {list?.value?.map((s) => (
            <button
              className={s.id === id ? "active" : ""}
              key={s.id}
              onClick={() => set({ s: s.id })}
            >
              <span>
                {s.topic ||
                  entries?.value?.find((e) => e.id === s.entry_id)?.title ||
                  problems?.value?.find((p) => p.id === s.problem_id)?.title ||
                  modes[s.mode]}
              </span>
              <small>
                {s.status === "finished" ? "已复盘" : "进行中"}　{s.created_at}
              </small>
            </button>
          ))}
        </aside>
        {id ? (
          <Session key={id} id={id} />
        ) : !list?.value ? (
          <Loading error={list?.error} />
        ) : (
          <div className="focusbox">
            <h2>选择面试主题</h2>
            <Setup
              entries={entries?.value || []}
              problems={problems?.value || []}
              done={() => show(false)}
            />
          </div>
        )}
      </div>
      {setup && (
        <Modal title="开始新面试" close={() => show(false)}>
          <Setup
            entries={entries?.value || []}
            problems={problems?.value || []}
            done={() => show(false)}
          />
        </Modal>
      )}
    </>
  );
}
function Setup({
  entries,
  problems,
  done,
}: {
  entries: Entry[];
  problems: Problem[];
  done: () => void;
}) {
  const [mode, m] = useState<Mode>("project"),
    [key, set] = useState(""),
    [topic, t] = useState("操作系统"),
    flows = useFlows(),
    items =
      mode === "practice"
        ? problems
        : entries.filter((e) => e.entry_type === mode),
    target = mode === "topic" ? topic : key || items[0]?.id || "";
  return (
    <div className="formstack">
      <Field label="面试模式">
        <select
          value={mode}
          onChange={(e) => {
            m(e.target.value as Mode);
            set("");
          }}
        >
          {Object.entries(modes).filter(([id]) => id !== "free").map(([k, v]) => (
            <option value={k} key={k}>
              {v}
            </option>
          ))}
        </select>
      </Field>
      {mode === "topic" ? (
        <Field label="基础专题">
          <input
            value={topic}
            onChange={(e) => t(e.target.value)}
            placeholder="操作系统、GPU 或模型推理"
          />
        </Field>
      ) : (
        <Field label="面试内容">
          <select value={target} onChange={(e) => set(e.target.value)}>
            {items.map((i) => (
              <option key={i.id} value={i.id}>
                {i.title}
              </option>
            ))}
          </select>
        </Field>
      )}
      <Action
        className="primary"
        thinking="Codex 正在准备开场问题…"
        disabled={!target.trim()}
        run={async () => {
          await flows.interview(mode, target);
          done();
        }}
      >
        <Mic size={15} />
        开始面试
      </Action>
    </div>
  );
}
function Session({ id }: { id: string }) {
  const res = useLoad<Interview>("/interviews/" + id),
    s = res?.value,
    [answer, set] = useState(""),
    [busy, wait] = useState(false);
  if (!s) return <Loading error={res?.error} />;
  if (s.status === "finished") return <Review session={s} />;
  const curr = s.turns[s.turns.length - 1];
  async function respond(action: string) {
    wait(true);
    try {
      await write("/interviews/" + id + "/respond", "POST", {
        action,
        answer: action === "answer" ? answer : "",
      });
      if (action !== "hint") set("");
    } finally {
      wait(false);
    }
  }
  return (
    <section className="focusbox">
      <div className="row">
        <span className="badge">{modes[s.mode]}</span>
        <span className="muted">第 {s.turns.length} 题</span>
      </div>
      {s.turns.length > 1 && (
        <details className="fold">
          <summary>查看此前的 {s.turns.length - 1} 轮</summary>
          {s.turns.slice(0, -1).map((t) => (
            <Past key={t.id} turn={t} />
          ))}
        </details>
      )}
      <div className="questionfocus">
        <span className="badge blue">{curr.followup_branch || "开场问题"}</span>
        <h2>{curr.question}</h2>
        <UsageChip usage={curr.usage} />
        {curr.hint && (
          <blockquote>
            <Lightbulb size={15} />
            <MD>{curr.hint}</MD>
            {curr.usage?.hints?.map((u, i) => (
              <UsageChip key={i} usage={u} />
            ))}
          </blockquote>
        )}
      </div>
      <Field label="我的回答">
        <textarea
          rows={6}
          value={answer}
          onChange={(e) => set(e.target.value)}
          placeholder="用自己的话回答…"
        />
      </Field>
      <div className="actions">
        <Action
          className="primary"
          disabled={busy || !answer.trim()}
          thinking="Codex 正在生成追问…"
          run={() => respond("answer")}
        >
          提交回答
        </Action>
        <Action
          disabled={busy}
          thinking="Codex 正在给出提示…"
          run={() => respond("hint")}
        >
          <Lightbulb size={14} />
          给我一点提示
        </Action>
        <Action
          disabled={busy}
          thinking="Codex 正在出题…"
          run={() => respond("skip")}
        >
          <SkipForward size={14} />
          跳过此题
        </Action>
      </div>
      <hr />
      <Action
        disabled={busy}
        thinking="Codex 正在生成复盘…"
        run={() => respond("finish")}
      >
        <CheckCheck size={15} />
        结束并生成复盘
      </Action>
    </section>
  );
}
function Past({ turn }: { turn: Turn }) {
  return (
    <div className="past">
      <h4>原题</h4>
      <p>{turn.question}</p>
      <UsageChip usage={turn.usage} />
      {turn.hint && (
        <blockquote>
          <MD>{turn.hint}</MD>
          {turn.usage?.hints?.map((u, i) => (
            <UsageChip key={i} usage={u} />
          ))}
        </blockquote>
      )}
      <h4>你的原回答</h4>
      <MD>{turn.user_answer || (turn.skipped ? "已跳过" : "未作答")}</MD>
      {turn.evaluation && (
        <>
          <MD>{turn.evaluation.content_md}</MD>
          <Honest notes={turn.evaluation.missing_evidence_notes} />
          <Cites items={turn.evaluation.citations} />
        </>
      )}
    </div>
  );
}
type PerTurn = {
  turn_id: string;
  strengths: string[];
  gaps: string[];
  retry_question: string;
  citations: Citation[];
  related_practice_ids: string[];
};
function Review({ session: s }: { session: Interview }) {
  const r = s.review as
      | (NonNullable<Interview["review"]> & { per_turn?: PerTurn[] })
      | undefined,
    [pitch, set] = useState(r?.interview_short_pitch || ""),
    [saved, save] = useState(false);
  return (
    <section className="focusbox">
      <h2>面试复盘</h2>
      <UsageChip usage={r?.usage} />
      <MD>{r?.content_md}</MD>
      <Honest notes={r?.missing_evidence_notes} />
      <Cites items={r?.citations} entry={s.entry_id || undefined} />
      {s.turns.map((t, i) => {
        const detail = r?.per_turn?.find((x) => x.turn_id === t.id);
        return (
          <details className="fold" key={t.id} open={i === 0}>
            <summary>
              第 {i + 1} 题　{t.followup_branch}
            </summary>
            <Past turn={t} />
            {detail && (
              <>
                <h4>讲清楚的部分</h4>
                <MD>{detail.strengths.join("\n\n")}</MD>
                <h4>缺漏点</h4>
                <MD>{detail.gaps.join("\n\n")}</MD>
                <Cites items={detail.citations} />
                <h4>下次重答建议</h4>
                <p>{detail.retry_question}</p>
                <PracticeLinks ids={detail.related_practice_ids} />
              </>
            )}
          </details>
        );
      })}
      <h3>整场复盘</h3>
      {[
        ["讲清楚的部分", r?.strengths],
        ["缺漏点", r?.gaps],
        ["下次重答建议", r?.retry_questions],
      ].map(([label, items]) => (
        <div key={String(label)}>
          <h4>{label}</h4>
          <MD>{Array.isArray(items) ? items.join("\n\n") : ""}</MD>
        </div>
      ))}
      {s.entry_id && <Link to={"/entries/" + s.entry_id}>回到关联条目</Link>}
      <PracticeLinks ids={r?.related_practice_ids || []} />
      {s.mode === "project" && (
        <div className="formstack">
          <Field label="修订项目面试短版">
            <textarea
              value={pitch}
              onChange={(e) => {
                set(e.target.value);
                save(false);
              }}
            />
          </Field>
          <Action
            disabled={!pitch.trim()}
            run={async () => {
              await write("/interviews/" + s.id + "/apply-pitch", "POST", {
                interview_short_pitch: pitch,
              });
              save(true);
            }}
          >
            {saved ? "短版已更新" : "更新项目面试短版"}
          </Action>
        </div>
      )}
    </section>
  );
}
function PracticeLinks({ ids }: { ids: string[] }) {
  const list = useLoad<Problem[]>("/practice/problems");
  return ids.length ? (
    <div className="chiplinks">
      {ids.map((k) => (
        <Link key={k} to={"/practice?p=" + k}>
          关联练习 · {list?.value?.find((p) => p.id === k)?.title || k}
        </Link>
      ))}
    </div>
  ) : null;
}
