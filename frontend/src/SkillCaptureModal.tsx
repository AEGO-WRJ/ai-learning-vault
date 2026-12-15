import type { Usage } from "./types";
import { AiThinking, UsageChip } from "./UsageUi";
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, changed, enc, useLoad, write } from "./api";
import type { Branch, Citation, Entry, QA, Source } from "./types";
import { Cites, Field, Honest, Loading, MD, Modal, Notice } from "./ui";
import MermaidFigure from "./MermaidFigure";
import type { Skill, SkillId } from "./SkillLibrary";

type Fields = Record<string, string | string[] | null>;
type Draft = {
  title?: string;
  summary?: string;
  tags?: string[];
  body?: Fields;
  patch?: Fields;
  honesty_notes: string[];
  citations: Citation[];
};
type Props = {
  close: () => void;
  initialSkill?: SkillId;
  initialSource?: string;
  initialCategory?: string;
  initialTarget?: string;
  initialRaw?: string;
  initialTitle?: string;
  sessionId?: string;
  messages?: QA["messages"];
  wholeConversation?: boolean;
  openProject?: () => void;
};
const labels: Record<string, string> = {
  intuition_example: "直觉示例",
  principles_md: "原理",
  formulas_md: "公式与算例",
  recent_models_md: "近期模型",
  implementation_md: "实现",
  misconceptions: "面试误区",
  diagram_mermaid: "数据流图",
  method_md: "方法与实现",
  ablations_md: "实验与消融",
  authors: "作者",
  why_worth_reading: "为什么值得读",
  what_verified: "作者验证了什么",
  where_to_start: "从哪里开始读",
  baseline: "对照基线",
  hardware: "实验硬件",
  metric_scope: "指标范围",
  applicable_conditions: "适用条件",
  open_checks: "待核验与面试追问",
  tags: "新增标签",
  related_entry_ids: "关联词条",
  related_paper_ids: "关联论文",
  related_practice_ids: "关联练习",
};
function fieldName(key: string) {
  return key.replace(/^(append_|add_)/, "");
}

export function SkillCaptureModal({
  close,
  initialSkill = "concept-monograph",
  initialSource = "",
  initialCategory = "auto",
  initialTarget = "",
  initialRaw = "", initialTitle = "",
  sessionId,
  messages = [],
  wholeConversation,
  openProject,
}: Props) {
  const nav = useNavigate();
  const library = useLoad<Skill[]>("/skills"),
    tree = useLoad<Branch[]>("/taxonomy");
  const entries = useLoad<Entry[]>("/entries"),
    sources = useLoad<Source[]>("/sources");
  const practices =
    useLoad<{ id: string; title: string }[]>("/practice/problems");
  const [skill, choose] = useState(initialSkill),
    [category, classify] = useState(initialCategory);
  const [sub, section] = useState(""),
    [hint, setHint] = useState(initialTitle),
    [raw, setRaw] = useState(initialRaw);
  const [ids, select] = useState<string[]>(
    initialSource ? [initialSource] : [],
  );
  const [target, setTarget] = useState(initialTarget),
    [query, search] = useState("");
  const [draft, show] = useState<Draft>(),
    [editing, edit] = useState(false);
  const [usage, setUsage] = useState<Usage>();
  const [busy, wait] = useState(""),
    [error, fail] = useState("");
  const existing = skill === "knowledge-expand-update";
  const targetEntry = entries?.value?.find((e) => e.id === target);
  const fields = draft?.patch || draft?.body || {};
  const bucket = tree?.value?.find((b) => b.id === category);
  const ready = Boolean(
    (messages.length || raw.trim() || ids.length) && (!existing || target),
  );
  function updateField(key: string, value: string | string[]) {
    if (draft)
      show({
        ...draft,
        [existing ? "patch" : "body"]: { ...fields, [key]: value },
      });
  }
  function openEntry(e: Entry) {
    close();
    nav("/entries/" + enc(e.id));
  }
  async function generate(auto: boolean) {
    if (!ready || busy) return;
    wait(auto ? "正在扩展并收录…" : "正在生成预览…");
    fail("");
    try {
      const result = await api<{
        draft: Draft;
        saved_entry: Entry | null;
        usage: Usage;
      }>("/skills/" + skill + "/run", "POST", {
        session_id: sessionId,
        message_ids: wholeConversation ? [] : messages.map((m) => m.id),
        source_ids: ids,
        raw_text: raw,
        title_hint: hint,
        target_entry_id: existing ? target : null,
        category_id: category,
        subtopic_id: sub || null,
        auto_save: auto,
      });
      setUsage(result.usage);
      changed();
      if (result.saved_entry) {
        openEntry(result.saved_entry);
        return;
      }
      show(result.draft);
      classify(
        String(
          result.draft.body?.category_id ||
            targetEntry?.body.category_id ||
            category,
        ),
      );
      section(
        String(
          result.draft.body?.subtopic_id || targetEntry?.body.subtopic_id || "",
        ),
      );
      edit(false);
    } catch (e) {
      fail((e as Error).message);
    } finally {
      wait("");
    }
  }
  async function save() {
    if (!draft || busy) return;
    wait("正在收录…");
    fail("");
    try {
      const e = existing
        ? await write<Entry>(
            "/entries/" + enc(target) + "/merge-expansion",
            "POST",
            {
              ...fields,
              honesty_notes: draft.honesty_notes,
              citations: draft.citations,
            },
          )
        : await write<Entry>("/entries", "POST", {
            skill_id: skill,
            entry_type: skill === "paper-deep-dive" ? "paper" : "concept",
            title: draft.title,
            summary: draft.summary,
            tags: draft.tags,
            citations: draft.citations,
            source_id: draft.citations[0]?.source_id,
            body: {
              ...fields,
              category_id: category,
              subtopic_id: sub || null,
              honesty_notes: draft.honesty_notes,
            },
          });
      openEntry(e);
    } catch (e) {
      fail((e as Error).message);
    } finally {
      wait("");
    }
  }
  function classification() {
    return (
      <div className="capture-classification">
        <Field label="归属专题">
          <select
            value={category}
            onChange={(e) => {
              classify(e.target.value);
              section("");
            }}
          >
            {!draft && <option value="auto">自动识别专题分支</option>}
            {tree?.value?.map((b) => (
              <option value={b.id} key={b.id}>
                {b.title}
              </option>
            ))}
          </select>
        </Field>
        {!!bucket?.sections.length && (
          <Field label="子专题">
            <select value={sub} onChange={(e) => section(e.target.value)}>
              <option value="">{draft ? "未指定" : "自动识别"}</option>
              {bucket.sections.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.title}
                </option>
              ))}
            </select>
          </Field>
        )}
      </div>
    );
  }
  const candidates =
    entries?.value?.filter(
      (e) =>
        e.title.toLowerCase().includes(query.trim().toLowerCase()) ||
        e.id.includes(query.trim()),
    ) || [];
  return (
    <Modal
      title={
        draft
          ? existing
            ? "审校词条补充"
            : "审校收录草稿"
          : "用 Skill 整理知识"
      }
      close={() => {
        if (!busy) close();
      }}
    >
      <div className="formstack skill-capture" aria-busy={!!busy}>
        {error && <Notice error>{error}</Notice>}
        {!draft ? (
          <>
            {!library?.value && <Loading error={library?.error} />}
            <div className="skill-pills" aria-label="整理方式">
              {library?.value?.map((s) => (
                <button
                  key={s.id}
                  disabled={!!busy}
                  aria-pressed={skill === s.id}
                  onClick={() => choose(s.id)}
                >
                  {s.name.replace(" Skill", "")}
                </button>
              ))}
            </div>
            <p className="secondary">
              {library?.value?.find((s) => s.id === skill)?.tagline}
            </p>
            {!!messages.length && (
              <details className="capture-context">
                <summary>
                  {wholeConversation ? "整段对话" : "选中问答"} ·{" "}
                  {messages.length} 条消息
                </summary>
                {messages.map((m) => (
                  <div key={m.id}>
                    <strong>{m.role === "user" ? "我的提问" : "Codex"}</strong>
                    <MD>{m.content_md}</MD>
                  </div>
                ))}
              </details>
            )}
            <fieldset className="capture-inputs" disabled={!!busy}>
              {existing ? (
                <>
                  <Field label="搜索目标已有词条">
                    <input
                      value={query}
                      placeholder="输入标题或词条 ID"
                      onChange={(e) => search(e.target.value)}
                    />
                  </Field>
                  <Field label="目标已有词条">
                    <select
                      value={target}
                      onChange={(e) => setTarget(e.target.value)}
                    >
                      <option value="">请选择词条</option>
                      {targetEntry && !candidates.includes(targetEntry) && (
                        <option value={targetEntry.id}>
                          {targetEntry.title}
                        </option>
                      )}
                      {candidates.map((e) => (
                        <option key={e.id} value={e.id}>
                          {e.title}
                        </option>
                      ))}
                    </select>
                  </Field>
                </>
              ) : (
                classification()
              )}
              <Field label="标题提示（可选）">
                <input value={hint} onChange={(e) => setHint(e.target.value)} />
              </Field>
              <Field label="参考笔记、论文摘要或补充要求">
                <textarea
                  rows={messages.length ? 2 : 4}
                  value={raw}
                  onChange={(e) => setRaw(e.target.value)}
                />
              </Field>
              <details className="capture-sources">
                <summary>
                  选择本地资料{ids.length ? " · 已选 " + ids.length : ""}
                </summary>
                {sources?.value?.map((s) => (
                  <div key={s.id} className="source-option">
                    <label>
                      <input
                        type="checkbox"
                        disabled={!s.ai_authorized}
                        checked={ids.includes(s.id)}
                        onChange={(e) =>
                          select(
                            e.target.checked
                              ? [...ids, s.id]
                              : ids.filter((i) => i !== s.id),
                          )
                        }
                      />{" "}
                      {s.title}
                    </label>
                    {!s.ai_authorized && (
                      <button
                        onClick={async () => {
                          try {
                            await write("/sources/" + enc(s.id), "PATCH", {
                              ai_authorized: true,
                            });
                          } catch (e) {
                            fail((e as Error).message);
                          }
                        }}
                      >
                        授权给 AI
                      </button>
                    )}
                  </div>
                ))}
              </details>
            </fieldset>
            {openProject && (
              <button
                className="skill-text-link"
                disabled={!!busy}
                onClick={openProject}
              >
                整理项目卡
              </button>
            )}
            <div className="capture-actions">
              <button
                className="primary"
                disabled={!ready || !!busy || !library?.value}
                onClick={() => void generate(false)}
              >
                调用 Skill 生成预览
              </button>
              <button
                disabled={!ready || !!busy || !library?.value}
                onClick={() => void generate(true)}
              >
                扩展并直接收录
              </button>
            </div>
          </>
        ) : (
          <>
            <div className="skill-pills">
              <button
                disabled={!!busy}
                aria-pressed={!editing}
                onClick={() => edit(false)}
              >
                专著预览
              </button>
              <button
                disabled={!!busy}
                aria-pressed={editing}
                onClick={() => edit(true)}
              >
                微调字段
              </button>
            </div>
            {existing && <strong>补充到《{targetEntry?.title}》</strong>}
            {editing && !existing ? (
              <>
                <Field label="标题">
                  <input
                    value={draft.title || ""}
                    onChange={(e) => show({ ...draft, title: e.target.value })}
                  />
                </Field>
                <Field label="摘要">
                  <textarea
                    value={draft.summary || ""}
                    onChange={(e) =>
                      show({ ...draft, summary: e.target.value })
                    }
                  />
                </Field>
                <Field label="标签">
                  <input
                    value={draft.tags?.join("，") || ""}
                    onChange={(e) =>
                      show({ ...draft, tags: e.target.value.split(/[,，]/) })
                    }
                  />
                </Field>
                {classification()}
              </>
            ) : (
              <div className="capture-lead">
                {!existing && (
                  <>
                    <h2>{draft.title}</h2>
                    <MD>{draft.summary || ""}</MD>
                  </>
                )}
                <div className="row">
                  <span className="badge">{bucket?.title}</span>
                  {sub && (
                    <span className="badge">
                      {bucket?.sections.find((s) => s.id === sub)?.title}
                    </span>
                  )}
                  {fields.coverage_scope && (
                    <span className="badge">
                      {fields.coverage_scope === "abstract_only"
                        ? "仅摘要或转述"
                        : "全文"}
                    </span>
                  )}
                </div>
              </div>
            )}
            <UsageChip usage={usage} />
            <Honest notes={draft.honesty_notes} />
            <Cites items={draft.citations} />
            {Object.entries(fields)
              .filter(
                ([key]) =>
                  !["category_id", "subtopic_id", "coverage_scope"].includes(
                    key,
                  ),
              )
              .map(([key, value]) => {
                const name = fieldName(key),
                  label = labels[name] || name;
                if (!editing && (!value || !value.length)) return null;
                if (editing && Array.isArray(value))
                  return (
                    <fieldset key={key} className="capture-list">
                      <legend>{label}</legend>
                      {value.map((item, i) => (
                        <div className="capture-list-item" key={i}>
                          <textarea
                            aria-label={label + " " + (i + 1)}
                            rows={name.startsWith("related_") ? 1 : 3}
                            value={item}
                            onChange={(e) =>
                              updateField(
                                key,
                                value.map((v, j) =>
                                  i === j ? e.target.value : v,
                                ),
                              )
                            }
                          />
                          <button
                            aria-label={"移除" + label + " " + (i + 1)}
                            onClick={() =>
                              updateField(
                                key,
                                value.filter((_, j) => j !== i),
                              )
                            }
                          >
                            移除
                          </button>
                        </div>
                      ))}
                      <button onClick={() => updateField(key, [...value, ""])}>
                        添加一项
                      </button>
                    </fieldset>
                  );
                if (editing && !Array.isArray(value))
                  return (
                    <Field key={key} label={label}>
                      <textarea
                        rows={
                          name.endsWith("_md") || name === "diagram_mermaid"
                            ? 6
                            : 2
                        }
                        value={value || ""}
                        onChange={(e) => updateField(key, e.target.value)}
                      />
                    </Field>
                  );
                return (
                  <section className="capture-section" key={key}>
                    <h3>{label}</h3>
                    {name === "diagram_mermaid" ? (
                      <MermaidFigure code={String(value)} />
                    ) : name.startsWith("related_") && Array.isArray(value) ? (
                      <div className="skill-chips">
                        {value.map((id) => (
                          <span className="badge" key={id}>
                            {(name === "related_practice_ids"
                              ? practices?.value
                              : entries?.value
                            )?.find((e) => e.id === id)?.title || id}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <MD>
                        {Array.isArray(value)
                          ? value.join("\n\n")
                          : value || ""}
                      </MD>
                    )}
                  </section>
                );
              })}
            <div className="capture-actions">
              <button disabled={!!busy} onClick={() => show(undefined)}>
                返回配置
              </button>
              <button
                className="primary"
                disabled={!!busy || (!existing && !draft.title?.trim())}
                onClick={() => void save()}
              >
                确认收录并打开
              </button>
            </div>
          </>
        )}
        {busy &&
          (busy === "正在收录…" ? (
            <p role="status">{busy}</p>
          ) : (
            <AiThinking label={busy} />
          ))}
      </div>
    </Modal>
  );
}
