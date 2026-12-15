import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Plus } from "lucide-react";
import { enc, useLoad, write } from "./api";
import { Action, Field, Heading, Loading, Modal, useFlows } from "./ui";
import { SkillCaptureModal } from "./SkillCaptureModal";
import { useGrowth } from "./GrowthUi";
import type {
  Entry,
  InterviewOutcome,
  RealInterview,
  RealInterviewQuestion,
} from "./types";

const outcomes: Record<InterviewOutcome, string> = {
  in_progress: "进行中",
  passed: "已通过",
  rejected: "未通过",
  withdrawn: "已撤回",
  offer: "Offer",
};
const rounds = ["一面", "二面", "三面", "终面", "HR面", "组会答辩"];
type InterviewFields = Pick<
  RealInterview,
  | "company"
  | "role"
  | "round_name"
  | "interview_date"
  | "status"
  | "focus_branch"
  | "summary_notes"
  | "linked_entry_ids"
>;
type QuestionFields = Omit<RealInterviewQuestion, "id">;
const blankQuestion: QuestionFields = {
  question_text: "",
  my_answer_summary: "",
  stuck_point: "",
  improvement_note: "",
  linked_entry_id: null,
  status: "open",
};
function blankInterview(): InterviewFields {
  const now = new Date();
  return {
    company: "",
    role: "",
    round_name: "一面",
    interview_date: new Date(now.getTime() - now.getTimezoneOffset() * 60000)
      .toISOString()
      .slice(0, 10),
    status: "in_progress",
    focus_branch: "",
    summary_notes: "",
    linked_entry_ids: [],
  };
}
function InterviewForm({
  item,
  entries,
  done,
}: {
  item?: RealInterview;
  entries: Entry[];
  done: (id: string) => void;
}) {
  const [form, set] = useState<InterviewFields>(() =>
    Object.assign(
      blankInterview(),
      item &&
        Object.fromEntries(
          Object.keys(blankInterview()).map((k) => [
            k,
            item[k as keyof InterviewFields],
          ]),
        ),
    ),
  );
  const branches = useGrowth()?.value?.skill_tree || [];
  const field = <K extends keyof InterviewFields>(
    key: K,
    value: InterviewFields[K],
  ) => set((f) => ({ ...f, [key]: value }));
  return (
    <div className="formstack">
      <div className="real-fields">
        {(["company", "role"] as const).map((key, i) => (
          <Field key={key} label={["公司 / 团队", "岗位"][i]}>
            <input
              value={form[key]}
              onChange={(e) => field(key, e.target.value)}
            />
          </Field>
        ))}
        <Field label="面试轮次">
          <select
            value={form.round_name}
            onChange={(e) => field("round_name", e.target.value)}
          >
            {rounds.map((r) => (
              <option key={r}>{r}</option>
            ))}
          </select>
        </Field>
        <Field label="面试日期">
          <input
            type="date"
            value={form.interview_date}
            onChange={(e) => field("interview_date", e.target.value)}
          />
        </Field>
      </div>
      <div className="field">
        <span id="interview-status-label">结果状态</span>
        <div
          role="group"
          aria-labelledby="interview-status-label"
          className="status-switch"
        >
          {Object.entries(outcomes).map(([key, text]) => (
            <button
              key={key}
              aria-pressed={form.status === key}
              onClick={() => field("status", key as InterviewOutcome)}
            >
              {text}
            </button>
          ))}
        </div>
      </div>
      <Field label="主攻技术方向">
        <select
          value={form.focus_branch}
          onChange={(e) => field("focus_branch", e.target.value)}
        >
          <option value="">未指定</option>
          {branches.map((b) => (
            <option key={b.id} value={b.id}>
              {b.title}
            </option>
          ))}
        </select>
      </Field>
      <Field label="关联词条">
        <select
          value=""
          onChange={(e) => {
            if (e.target.value)
              field("linked_entry_ids", [
                ...form.linked_entry_ids,
                e.target.value,
              ]);
          }}
        >
          <option value="">选择要关联的词条</option>
          {entries
            .filter((e) => !form.linked_entry_ids.includes(e.id))
            .map((e) => (
              <option key={e.id} value={e.id}>
                {e.title}
              </option>
            ))}
        </select>
      </Field>
      <div className="actions">
        {form.linked_entry_ids.map((id) => (
          <button
            key={id}
            onClick={() =>
              field(
                "linked_entry_ids",
                form.linked_entry_ids.filter((k) => k !== id),
              )
            }
            title="移除关联"
          >
            {entries.find((e) => e.id === id)?.title || id} ×
          </button>
        ))}
      </div>
      <Field label="整体复盘笔记">
        <textarea
          rows={4}
          value={form.summary_notes}
          onChange={(e) => field("summary_notes", e.target.value)}
        />
      </Field>
      <Action
        className="primary"
        disabled={!form.company.trim() || !form.interview_date}
        run={async () => {
          const result = await write<RealInterview>(
            "/real-interviews" + (item ? "/" + enc(item.id) : ""),
            item ? "PATCH" : "POST",
            form,
          );
          done(result.id);
        }}
      >
        {item ? "保存面试记录" : "记录本场面试"}
      </Action>
    </div>
  );
}
function QuestionForm({
  question,
  path,
  entries,
  done,
}: {
  question?: RealInterviewQuestion;
  path: string;
  entries: Entry[];
  done: () => void;
}) {
  const [form, set] = useState<QuestionFields>(
    () =>
      Object.fromEntries(
        Object.keys(blankQuestion).map((k) => [
          k,
          (question || blankQuestion)[k as keyof QuestionFields],
        ]),
      ) as QuestionFields,
  );
  return (
    <div className="formstack">
      {(
        [
          "question_text",
          "my_answer_summary",
          "stuck_point",
          "improvement_note",
        ] as const
      ).map((k, i) => (
        <Field
          key={k}
          label={
            [
              "被问到的问题",
              "当时怎么答",
              "卡壳或追问倒的点",
              "改进后的回答 / 结论",
            ][i]
          }
        >
          <textarea
            value={form[k]}
            rows={2}
            onChange={(e) => set({ ...form, [k]: e.target.value })}
          />
        </Field>
      ))}
      <Field label="关联词条">
        <select
          value={form.linked_entry_id || ""}
          onChange={(e) =>
            set({ ...form, linked_entry_id: e.target.value || null })
          }
        >
          <option value="">未关联</option>
          {entries.map((e) => (
            <option key={e.id} value={e.id}>
              {e.title}
            </option>
          ))}
        </select>
      </Field>
      <Action
        className="primary"
        disabled={
          !form.question_text.trim() ||
          (form.status === "reviewed" && !form.improvement_note.trim())
        }
        run={async () => {
          await write(path, question ? "PATCH" : "POST", form);
          done();
        }}
      >
        保存真题
      </Action>
    </div>
  );
}
function QuestionCard({
  q,
  interviewId,
  entries,
}: {
  q: RealInterviewQuestion;
  interviewId: string;
  entries: Entry[];
}) {
  const path =
      "/real-interviews/" + enc(interviewId) + "/questions/" + enc(q.id),
    flows = useFlows();
  const [editing, edit] = useState(false),
    [capture, show] = useState(false),
    [note, setNote] = useState(q.improvement_note);
  const text = [
    q.question_text,
    q.my_answer_summary && "当时的回答：" + q.my_answer_summary,
    q.stuck_point && "卡壳点：" + q.stuck_point,
    note && "改进：" + note,
  ]
    .filter(Boolean)
    .join("\n\n");
  return (
    <article className="question-card">
      <h3>{q.question_text}</h3>
      {q.my_answer_summary && <p>当时的回答　{q.my_answer_summary}</p>}
      {q.stuck_point && <blockquote>卡壳点　{q.stuck_point}</blockquote>}
      <Field label="改进后的回答 / 结论">
        <textarea
          rows={3}
          value={note}
          onChange={(e) => setNote(e.target.value)}
        />
      </Field>
      {q.linked_entry_id && (
        <Link to={"/entries/" + enc(q.linked_entry_id)}>
          {entries.find((e) => e.id === q.linked_entry_id)?.title ||
            "打开关联词条"}
        </Link>
      )}
      <div className="actions">
        <Action
          disabled={!note.trim() && q.status !== "reviewed"}
          run={() =>
            write(path, "PATCH", {
              status: q.status === "reviewed" ? "open" : "reviewed",
              improvement_note: note,
            })
          }
        >
          {q.status === "reviewed" ? "已复盘" : "标记已复盘 (+30 XP)"}
        </Action>
        <Action
          disabled={
            note === q.improvement_note ||
            (q.status === "reviewed" && !note.trim())
          }
          run={() => write(path, "PATCH", { improvement_note: note })}
        >
          保存改进
        </Action>
        <button onClick={() => edit(true)}>编辑真题</button>
        <Action
          run={() =>
            window.confirm("删除这道面试真题？") && write(path, "DELETE")
          }
        >
          删除真题
        </Action>
      </div>
      <div className="actions question-bridges">
        <Action
          run={() =>
            flows.ask(
              q.linked_entry_id ? { anchor_entry_id: q.linked_entry_id } : {},
              text,
            )
          }
        >
          去我来问深挖
        </Action>
        <Action
          thinking="Codex 正在准备开场问题…"
          run={() => flows.interview("free", q.question_text)}
        >
          AI 模拟重练
        </Action>
        <button onClick={() => show(true)}>用 Skill 收录</button>
      </div>
      {editing && (
        <Modal title="编辑真题" close={() => edit(false)}>
          <QuestionForm
            path={path}
            entries={entries}
            question={q}
            done={() => edit(false)}
          />
        </Modal>
      )}
      {capture && (
        <SkillCaptureModal
          close={() => show(false)}
          initialTitle={q.question_text}
          initialRaw={text}
          initialTarget={q.linked_entry_id || ""}
        />
      )}
    </article>
  );
}
function Workspace({
  id,
  entries,
  deleted,
}: {
  id: string;
  entries: Entry[];
  deleted: () => void;
}) {
  const path = "/real-interviews/" + enc(id),
    data = useLoad<RealInterview>(path),
    item = data?.value;
  const [editing, edit] = useState(false),
    [adding, add] = useState(false);
  if (!item) return <Loading error={data?.error} />;
  return (
    <section className="real-detail">
      <div className="row">
        <span className="badge">{outcomes[item.status]}</span>
        <small>
          {item.interview_date} · {item.round_name}
        </small>
      </div>
      <h2>
        {item.company}
        {item.role && " · " + item.role}
      </h2>
      {item.focus_branch && <BranchLabel id={item.focus_branch} />}
      {item.summary_notes && (
        <p className="preserve-lines">{item.summary_notes}</p>
      )}
      <div className="actions">
        {item.linked_entry_ids.map((id) => (
          <Link key={id} to={"/entries/" + enc(id)}>
            {entries.find((e) => e.id === id)?.title || "关联词条"}
          </Link>
        ))}
      </div>
      <div className="actions">
        <button onClick={() => edit(true)}>编辑面试记录</button>
        <Action
          run={async () => {
            if (window.confirm("删除本场面试及其真题？")) {
              await write(path, "DELETE");
              deleted();
            }
          }}
        >
          删除记录
        </Action>
      </div>
      {item.status === "rejected" && (
        <p className="rejection-note">
          实战上场 +120 XP
          已保留。未通过不扣经验，把被问倒的真题整理复盘，每题再得 +30 XP。
        </p>
      )}
      <div className="real-section-title">
        <h2>真题与卡壳点清单</h2>
        <button onClick={() => add(true)}>
          <Plus size={15} />
          添加真题
        </button>
      </div>
      {!item.questions.length && (
        <p className="muted">写下被问到的第一道题，保留当时的回答与追问。</p>
      )}
      {item.questions.map((q) => (
        <QuestionCard
          key={q.id + q.improvement_note}
          q={q}
          interviewId={id}
          entries={entries}
        />
      ))}
      {editing && (
        <Modal title="编辑面试记录" close={() => edit(false)}>
          <InterviewForm
            item={item}
            entries={entries}
            done={() => edit(false)}
          />
        </Modal>
      )}
      {adding && (
        <Modal title="添加真题" close={() => add(false)}>
          <QuestionForm
            path={path + "/questions"}
            entries={entries}
            done={() => add(false)}
          />
        </Modal>
      )}
    </section>
  );
}
function BranchLabel({ id }: { id: string }) {
  const data = useGrowth();
  return (
    <p className="muted">
      {data?.value?.skill_tree.find((b) => b.id === id)?.title}
    </p>
  );
}
export function RealInterviewsPage() {
  const [params, setParams] = useSearchParams(),
    [filter, setFilter] = useState(""),
    [adding, add] = useState(false);
  const entries = useLoad<Entry[]>("/entries")?.value || [],
    list = useLoad<RealInterview[]>(
      "/real-interviews" + (filter ? "?status=" + filter : ""),
    );
  const id = params.get("s") || list?.value?.[0]?.id;
  return (
    <>
      <Heading title="真实面试记录簿" />
      <div className="workbench real-interviews">
        <aside className="history">
          <button className="primary" onClick={() => add(true)}>
            <Plus size={15} />
            记录真实面试
          </button>
          <div className="status-switch">
            {Object.entries({ "": "全部", ...outcomes }).map(([k, t]) => (
              <button
                key={k}
                aria-pressed={filter === k}
                onClick={() => {
                  setFilter(k);
                  setParams({});
                }}
              >
                {t}
              </button>
            ))}
          </div>
          {list?.value?.map((i) => (
            <button
              key={i.id}
              className={i.id === id ? "active" : ""}
              onClick={() => setParams({ s: i.id })}
            >
              <span>
                {i.company} · {i.role || i.round_name}
              </span>
              <small>
                {i.round_name} · {i.interview_date} · {outcomes[i.status]}
              </small>
              <small>
                复盘 {i.reviewed_count}/{i.question_count} 题 · +{i.xp_earned}{" "}
                XP
              </small>
            </button>
          ))}
        </aside>
        {id ? (
          <Workspace
            key={id}
            id={id}
            entries={entries}
            deleted={() => setParams({})}
          />
        ) : list?.value ? (
          <section className="focusbox">
            <h2>{filter ? "当前状态还没有记录" : "记录第一场真实面试"}</h2>
            <p>记下问题、卡壳点和改进后的回答，每次上场都计入实战经验。</p>
            <button onClick={() => add(true)}>记录面试</button>
          </section>
        ) : (
          <Loading error={list?.error} />
        )}
      </div>
      {adding && (
        <Modal title="记录真实面试" close={() => add(false)}>
          <InterviewForm
            entries={entries}
            done={(id) => {
              add(false);
              setFilter("");
              setParams({ s: id });
            }}
          />
        </Modal>
      )}
    </>
  );
}
