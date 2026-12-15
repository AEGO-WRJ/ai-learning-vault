import type { Usage } from "./types";
import { UsageChip } from "./UsageUi";
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { changed, api, write, useLoad, enc } from "./api";
import { Action, Cites, Field, Honest, MD, Modal, Notice } from "./ui";
import {
  type Branch,
  type Entry,
  type EntryBody,
  type Source,
  type Citation,
} from "./types";
import { SkillCaptureModal } from "./SkillCaptureModal";
import MermaidFigure from "./MermaidFigure";

export function CategorySelect({
  value,
  change,
  automatic = false,
}: {
  value: string;
  change: (v: string) => void;
  automatic?: boolean;
}) {
  const tree = useLoad<Branch[]>("/taxonomy");
  return (
    <Field label="归属专题">
      <select value={value} onChange={(e) => change(e.target.value)}>
        {automatic && <option value="">自动归类</option>}
        {tree?.value?.map((b) => (
          <option key={b.id} value={b.id}>
            {b.title}
          </option>
        ))}
      </select>
    </Field>
  );
}
type Draft = {
  usage?: Usage;
  title: string;
  summary: string;
  tags: string[];
  body: EntryBody;
  citations: Citation[];
  honesty_notes: string[];
};
const names: Record<string, string> = {
  diagram_mermaid: "Mermaid 图解代码",
  overview: "项目概述",
  personal_contribution: "本人贡献",
  results: "实验结果",
  limitations: "局限",
  key_decisions: "关键决策",
  related_entry_ids: "关联概念与项目",
  related_paper_ids: "关联论文",
  related_practice_ids: "关联练习",
  interview_short_pitch: "面试短版",
  experiment_conditions: "实验条件",
};
type SynthesizeProps = {
  close: () => void;
  initialCategory?: string;
  initialSource?: string;
};

export function SynthesizeModal(props: SynthesizeProps) {
  const [project, setProject] = useState(false);
  if (!project)
    return (
      <SkillCaptureModal {...props} openProject={() => setProject(true)} />
    );
  return <ProjectDraftModal {...props} back={() => setProject(false)} />;
}

function ProjectDraftModal({
  back,
  close,
  initialSource = "",
  initialCategory = "projects",
}: {
  close: () => void;
  initialCategory?: string;
  initialSource?: string;
  back: () => void;
}) {
  const [cat, category] = useState(initialCategory),
    [hint, title] = useState(""),
    [raw, text] = useState(""),
    [ids, select] = useState<string[]>(initialSource ? [initialSource] : []),
    [draft, set] = useState<Draft>(),
    [fields, edit] = useState<Record<string, string>>({}),
    [error, fail] = useState("");
  const sources = useLoad<Source[]>("/sources"),
    nav = useNavigate();
  return (
    <Modal title={draft ? "审校项目草稿" : "整理项目卡"} close={close}>
      <div className="formstack">
        {error && <Notice error>{error}</Notice>}
        <CategorySelect value={cat} change={category} />
        {!draft ? (
          <>
            <button className="skill-text-link" onClick={back}>
              返回内置 Skill
            </button>
            <Field label="标题提示">
              <input value={hint} onChange={(e) => title(e.target.value)} />
            </Field>
            <fieldset className="relation-picker">
              <legend>参考资料</legend>
              {sources?.value?.map((s) => (
                <div className="row" key={s.id}>
                  <label>
                    <input
                      type="checkbox"
                      disabled={!s.ai_authorized}
                      checked={ids.includes(s.id)}
                      onChange={() =>
                        select(
                          ids.includes(s.id)
                            ? ids.filter((id) => id !== s.id)
                            : [...ids, s.id],
                        )
                      }
                    />
                    {s.title}
                  </label>
                  {s.ai_authorized ? (
                    <small className="verified">已授权</small>
                  ) : (
                    <Action
                      run={() =>
                        write("/sources/" + s.id, "PATCH", {
                          ai_authorized: true,
                        })
                      }
                    >
                      授权给 AI
                    </Action>
                  )}
                </div>
              ))}
            </fieldset>
            <Field label="参考笔记 / 博客 / 摘要文本">
              <textarea
                rows={5}
                value={raw}
                onChange={(e) => text(e.target.value)}
              />
            </Field>
            <Action
              className="primary"
              thinking="Codex 正在整理项目卡…"
              disabled={!ids.length && !raw.trim()}
              run={async () => {
                fail("");
                try {
                  const d = await api<Draft>("/entries/synthesize", "POST", {
                    entry_type: "project",
                    category_id: cat,
                    title_hint: hint,
                    source_ids: ids,
                    raw_text: raw,
                  });
                  changed();
                  set(d);
                  edit(
                    Object.fromEntries(
                      Object.entries(d.body)
                        .filter(
                          ([k]) =>
                            ![
                              "category_id",
                              "results",
                              "key_decisions",
                            ].includes(k),
                        )
                        .map(([k, v]) => [
                          k,
                          Array.isArray(v) ? v.join("\n") : String(v),
                        ]),
                    ),
                  );
                } catch (e) {
                  fail(String(e));
                }
              }}
            >
              生成草稿
            </Action>
          </>
        ) : (
          <>
            <Field label="标题">
              <input
                value={draft.title}
                onChange={(e) => set({ ...draft, title: e.target.value })}
              />
            </Field>
            <Field label="摘要">
              <textarea
                value={draft.summary}
                onChange={(e) => set({ ...draft, summary: e.target.value })}
              />
            </Field>
            <Field label="标签（逗号分隔）">
              <input
                value={draft.tags.join("，")}
                onChange={(e) =>
                  set({ ...draft, tags: e.target.value.split(/[,，]/) })
                }
              />
            </Field>
            <UsageChip usage={draft.usage} />
            <Honest notes={draft.honesty_notes} />
            <Cites items={draft.citations} />
            {Object.entries(fields).map(([k, v]) => (
              <section key={k}>
                <Field label={names[k] || k}>
                  <textarea
                    value={v}
                    rows={3}
                    onChange={(e) => edit({ ...fields, [k]: e.target.value })}
                  />
                </Field>
                {k === "diagram_mermaid" && v ? (
                  <MermaidFigure code={v} />
                ) : k.endsWith("_md") ? (
                  <MD>{v}</MD>
                ) : null}
              </section>
            ))}
            {(["key_decisions", "results"] as const).map((key) =>
              draft.body[key]?.map((claim, i) => (
                <section key={key + i}>
                  <Field label={names[key]}>
                    <textarea
                      value={claim.claim_text}
                      onChange={(e) =>
                        set({
                          ...draft,
                          body: {
                            ...draft.body,
                            [key]: draft.body[key]?.map((c, j) =>
                              j === i
                                ? { ...c, claim_text: e.target.value }
                                : c,
                            ),
                          },
                        })
                      }
                    />
                  </Field>
                  <Cites items={claim.citations} />
                </section>
              )),
            )}
            <div className="row">
              <button onClick={() => set(undefined)}>返回输入</button>
              <Action
                className="primary"
                disabled={!draft.title.trim()}
                run={async () => {
                  try {
                    const body = Object.fromEntries(
                      Object.entries(fields).map(([k, v]) => [
                        k,
                        Array.isArray(draft.body[k as keyof EntryBody])
                          ? v.split("\n").filter(Boolean)
                          : v,
                      ]),
                    );
                    const e = await write<Entry>("/entries", "POST", {
                      title: draft.title,
                      summary: draft.summary,
                      tags: draft.tags.filter(Boolean),
                      entry_type: "project",
                      source_id: draft.citations[0]?.source_id,
                      citations: draft.citations,
                      body: {
                        ...draft.body,
                        ...body,
                        category_id: cat,
                        honesty_notes: draft.honesty_notes,
                      },
                    });
                    close();
                    nav("/entries/" + enc(e.id));
                  } catch (e) {
                    fail(String(e));
                  }
                }}
              >
                确认入库并打开
              </Action>
            </div>
          </>
        )}
      </div>
    </Modal>
  );
}
