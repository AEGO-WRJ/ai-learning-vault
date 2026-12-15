import type { Usage } from "./types";
import { UsageChip } from "./UsageUi";
import { ReaderToc } from "./ReaderToc";
import { CategorySelect } from "./SynthesizeModal";
import { MonographDiagram } from "./MonographDiagrams";
import MermaidFigure from "./MermaidFigure";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Link, useParams, useLocation } from "react-router-dom";
import {
  Pencil,
  Quote,
  MessagesSquare,
  Mic,
  ShieldCheck,
  RotateCw,
  Plus,
  Trash2,
  ExternalLink,
  ChevronLeft,
} from "lucide-react";
import { api, useLoad, write, enc } from "./api";
import {
  kinds,
  type Chunk,
  type Claim,
  type Entry,
  type EntryRef,
  type EntryBody,
  type Question,
  type Source,
  type Anchor,
} from "./types";
import {
  Action,
  Cite,
  Cites,
  Field,
  Honest,
  Loading,
  MD,
  Modal,
  Notice,
  plainWiki,
  useFlows,
} from "./ui";
import { PaperMeta, PaperQuestions, PaperActions, Scope } from "./PapersPage";
async function bodyPatch(e: Entry, fields: EntryBody) {
  const latest = await api<Entry>("/entries/" + e.id);
  return write("/entries/" + e.id, "PATCH", {
    body: { ...latest.body, ...fields },
  });
}
function EditEntry({ item, close }: { item: Entry; close: () => void }) {
  const choices = useLoad<EntryRef[]>("/entries");
  const [title, set] = useState(item.title),
    [summary, desc] = useState(item.summary),
    [body, setBody] = useState({ ...item.body }),
    [tags, setTags] = useState(item.tags.join("，"));
  const fields: Partial<Record<keyof EntryBody, string>> =
    item.entry_type === "concept"
      ? {
          intuition_example: "直觉示例",
          principles_md: "原理",
          implementation_md: "实现",
          formulas_md: "公式",
          misconceptions: "常见误解",
        }
      : item.entry_type === "project"
        ? {
            overview: "项目概述",
            interview_short_pitch: "面试口述短版",
            experiment_conditions: "实验条件",
            limitations: "实验局限",
          }
        : {
            why_worth_reading: "为什么值得读",
            what_verified: "作者验证了什么",
            where_to_start: "先看哪里",
            method_md: "方法",
            ablations_md: "消融实验",
            open_checks: "待验证之处",
          };
  fields.diagram_mermaid = "Mermaid 图解代码";
  fields.recent_models_md = "近期模型演化";
  return (
    <Modal title="编辑条目" close={close}>
      <div className="formstack">
        <CategorySelect
          automatic
          value={body.category_id || ""}
          change={(v) => {
            const next = { ...body };
            if (v) next.category_id = v;
            else delete next.category_id;
            setBody(next);
          }}
        />
        <Field label="标题">
          <input value={title} onChange={(e) => set(e.target.value)} />
        </Field>
        <Field label="标签（用逗号分隔）">
          <input value={tags} onChange={(e) => setTags(e.target.value)} />
        </Field>
        <Field label="简短说明">
          <textarea value={summary} onChange={(e) => desc(e.target.value)} />
        </Field>
        {Object.entries(fields).map(([k, label]) => {
          const key = k as keyof EntryBody,
            v = body[key],
            list = ["misconceptions", "limitations", "open_checks"].includes(k);
          return (
            <Field key={k} label={label + (list ? "（每行一项）" : "")}>
              <textarea
                value={Array.isArray(v) ? v.join("\n") : String(v || "")}
                onChange={(e) =>
                  setBody({
                    ...body,
                    [k]: list ? e.target.value.split("\n") : e.target.value,
                  })
                }
              />
            </Field>
          );
        })}
        <fieldset className="relation-picker">
          <legend>关联条目</legend>
          <p className="muted">勾选后，对方条目也会显示返回本条的链接。</p>
          {choices?.error && <Notice error>{choices.error}</Notice>}
          {choices?.value
            ?.filter((e) => e.id !== item.id)
            .map((e) => {
              const fields = [
                "related_entry_ids",
                "related_project_ids",
                "related_paper_ids",
              ] as const;
              const checked = fields.some((field) =>
                body[field]?.includes(e.id),
              );
              return (
                <label key={e.id}>
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => {
                      const next = { ...body };
                      for (const field of fields) {
                        if (next[field]?.includes(e.id))
                          next[field] = next[field]?.filter(
                            (id) => id !== e.id,
                          );
                      }
                      if (!checked) {
                        const field =
                          e.entry_type === "paper"
                            ? "related_paper_ids"
                            : "related_entry_ids";
                        next[field] = [...(next[field] || []), e.id];
                      }
                      setBody(next);
                    }}
                  />
                  <small>{kinds[e.entry_type]}</small>
                  {e.title}
                </label>
              );
            })}
        </fieldset>
        <Action
          className="primary"
          disabled={!title.trim()}
          run={async () => {
            await write("/entries/" + item.id, "PATCH", {
              title,
              summary,
              body,
              tags: tags
                .split(/[,，]/)
                .map((x) => x.trim())
                .filter(Boolean),
            });
            close();
          }}
        >
          保存修改
        </Action>
      </div>
    </Modal>
  );
}
function Fold({
  title,
  children,
  defaultOpen = false,
}: {
  title: string;
  children: ReactNode;
  defaultOpen?: boolean;
}) {
  return (
    <details className="fold" open={defaultOpen}>
      <summary>{title}</summary>
      <div>{children}</div>
    </details>
  );
}
function Related({ item }: { item: Entry }) {
  const practice = item.body.related_practice_ids || [];
  const problems = useLoad<{ id: string; title: string }[]>(
    practice.length ? "/practice/problems" : null,
  );
  const refs = new Map<string, EntryRef>();
  for (const ref of [
    ...(item.related_entries || []),
    ...(item.backlinks || []),
  ])
    refs.set(ref.id, ref);
  const links = Array.from(refs.values());
  const isProject = item.entry_type === "project";
  const groups = isProject
    ? [
        {
          label: "关联概念与论文",
          entries: links.filter((e) => e.entry_type !== "project"),
        },
        {
          label: "关联项目",
          entries: links.filter((e) => e.entry_type === "project"),
        },
      ]
    : [
        {
          label: "关联论文",
          entries: links.filter((e) => e.entry_type === "paper"),
        },
        {
          label: "关联概念与项目",
          entries: links.filter((e) => e.entry_type !== "paper"),
        },
      ];
  return (
    <section id="sec-links" className="related-grid">
      <h2>关联脉络</h2>
      {groups
        .filter((g) => g.entries.length)
        .map((group) => (
          <div className="relation-row" key={group.label}>
            <h3>{group.label}</h3>
            <div>
              {group.entries.map((e) => (
                <Link
                  className="related-chip"
                  key={e.id}
                  to={"/entries/" + enc(e.id)}
                  title={plainWiki(e.summary)}
                >
                  <small>{kinds[e.entry_type]}</small>
                  <span>{e.title}</span>
                </Link>
              ))}
            </div>
          </div>
        ))}
      {practice.length > 0 && (
        <div className="relation-row">
          <h3>关联练习</h3>
          <div>
            {practice.map((id) => (
              <Link
                key={id}
                className="related-chip"
                to={"/practice?p=" + enc(id)}
              >
                <small>练习</small>
                <span>
                  {problems?.value?.find((p) => p.id === id)?.title || id}
                </span>
              </Link>
            ))}
          </div>
        </div>
      )}
      {!links.length && !practice.length && (
        <p className="muted">编辑条目可添加关联论文、概念或项目。</p>
      )}
    </section>
  );
}
function QuestionForm({
  item,
  initial,
  close,
}: {
  item: Entry;
  initial: { text: string; source?: string; locator?: string };
  close: () => void;
}) {
  const [question, set] = useState(initial.text),
    [src, source] = useState(initial.source || ""),
    [loc, locator] = useState(initial.locator || ""),
    sources = useLoad<Source[]>("/sources"),
    chunks = useLoad<{ chunks: Chunk[] }>(
      src ? "/sources/" + src + "/content" : null,
    );
  return (
    <Modal title="记为待学问题" close={close}>
      <div className="formstack">
        <Field label="待学问题">
          <textarea
            autoFocus
            value={question}
            onChange={(e) => set(e.target.value)}
          />
        </Field>
        <Field label="关联资料（可选）">
          <select
            value={src}
            onChange={(e) => {
              source(e.target.value);
              locator("");
            }}
          >
            <option value="">仅关联本项目</option>
            {sources?.value?.map((s) => (
              <option key={s.id} value={s.id}>
                {s.title}
              </option>
            ))}
          </select>
        </Field>
        {src && (
          <Field label="原文位置">
            <select value={loc} onChange={(e) => locator(e.target.value)}>
              <option value="">整份资料</option>
              {chunks?.value?.chunks.map((c) => (
                <option key={c.id}>{c.locator_label}</option>
              ))}
            </select>
          </Field>
        )}
        <Action
          className="primary"
          disabled={!question.trim()}
          run={async () => {
            await write("/projects/" + item.id + "/questions", "POST", {
              question_text: question,
              source_id: src || null,
              locator_label: loc || null,
            });
            close();
          }}
        >
          保存待学问题
        </Action>
      </div>
    </Modal>
  );
}
function Project({ item, add }: { item: Entry; add: () => void }) {
  const [usage,setUsage]=useState<Usage>();
  const b = item.body,
    [contribution, set] = useState(b.personal_contribution || ""),
    sources = useLoad<Source[]>("/sources"),
    questions = useLoad<Question[]>("/projects/" + item.id + "/questions");
  const ids = new Set([
      item.source_id,
      ...(item.evidence_links || []).map((c) => c.source_id),
    ]),
    unauthorized =
      sources?.value?.filter((s) => ids.has(s.id) && !s.ai_authorized) || [];
  const hash = useLocation().hash,
    visited = useRef("");
  useEffect(() => {
    if (
      hash.startsWith("#question-") &&
      questions?.value &&
      visited.current !== hash
    ) {
      document.getElementById(hash.slice(1))?.scrollIntoView();
      visited.current = hash;
    }
  }, [hash, questions?.value]);
  function claims(items: Claim[] = []) {
    return items.map((c, i) => (
      <div className="claim" key={i}>
        <MD>{c.claim_text}</MD>
        <Cites
          entry={item.id}
          items={
            c.citations ||
            item.evidence_links?.filter((l) => l.claim_text === c.claim_text)
          }
        />
      </div>
    ));
  }
  return (
    <>
      {unauthorized.length > 0 && (
        <Notice>
          有 {unauthorized.length} 份关联资料尚未授权。{" "}
          <Action
            run={async () => {
              for (const s of unauthorized)
                await write("/sources/" + s.id, "PATCH", {
                  ai_authorized: true,
                });
            }}
          >
            授权相关资料给 Codex
          </Action>
        </Notice>
      )}
      <section>
        <div className="sectionline">
          <h2>项目概述</h2>
          <Action
            thinking="正在用 Codex 刷新项目卡…" run={async()=>setUsage((await write<{usage:Usage}>("/projects/"+item.id+"/generate-card","POST")).usage)}
          >
            <RotateCw size={14} />用 Codex 刷新项目卡
          </Action>
        </div>
        <UsageChip usage={usage}/><MD>{b.overview || item.summary}</MD>
      </section>
      <Related item={item} />
      <section>
        <h2>本人负责部分</h2>
        <textarea
          aria-label="本人负责部分"
          value={contribution}
          onChange={(e) => set(e.target.value)}
        />
        <div className="row">
          <Action
            run={() =>
              write("/projects/" + item.id + "/contribution", "PATCH", {
                personal_contribution: contribution,
                contribution_confirmed: true,
              })
            }
          >
            <ShieldCheck size={15} />
            确认本人贡献
          </Action>
          {b.contribution_confirmed &&
            contribution === b.personal_contribution && (
              <span className="verified">已确认</span>
            )}
        </div>
      </section>
      <section>
        <h2>面试口述短版</h2>
        <blockquote>
          {b.interview_short_pitch || "尚未填写短版自述。"}
        </blockquote>
      </section>
      <section>
        <h2>关键决策与证据锚点</h2>
        {claims(b.key_decisions)}
      </section>
      <section>
        <h2>实验条件与局限</h2>
        <MD>{b.experiment_conditions}</MD>
        {claims(b.results)}
        <Honest notes={b.limitations} />
      </section>
      <section id="questions">
        <div className="sectionline">
          <h2>待学问题</h2>
          <button onClick={add}>
            <Plus size={14} />
            添加问题
          </button>
        </div>
        {questions?.value?.map((q) => (
          <div key={q.id} id={"question-" + q.id} className="questionrow">
            <Action
              title="切换解决状态"
              run={() =>
                write("/projects/questions/" + q.id, "PATCH", {
                  status: q.status === "open" ? "resolved" : "open",
                })
              }
            >
              {q.status === "resolved" ? "已解决" : "待解决"}
            </Action>
            <div>
              {q.question_text}
              {q.source_id && (
                <Cite
                  entry={item.id}
                  c={{
                    source_id: q.source_id,
                    locator_label: q.locator_label || "",
                  }}
                />
              )}
            </div>
            <Action
              title="删除问题"
              run={() => write("/projects/questions/" + q.id, "DELETE")}
            >
              <Trash2 size={13} />
            </Action>
          </div>
        ))}
      </section>
    </>
  );
}
function Paper({ item }: { item: Entry }) {
  const [judgment, set] = useState(item.body.user_judgment || ""),
    b = item.body;
  return (
    <>
      <div className="row">
        <Scope scope={b.coverage_scope} />
        {b.url && /^https?:\/\//i.test(b.url) && (
          <a href={b.url} target="_blank" rel="noreferrer">
            打开原文 <ExternalLink size={12} />
          </a>
        )}
      </div>
      <PaperQuestions paper={item} />
      <PaperMeta paper={item} full />
      <Cites items={item.evidence_links} entry={item.id} />
      <PaperActions paper={item} />
      <Related item={item} />
      <section className="editorial-section" id="sec-paper-method">
        <h2>方法与实现</h2>
        <MD>{b.method_md}</MD>
      </section>
      <section id="sec-paper-ablations">
        <h2>实验设计与关键消融</h2>
        <MD>{b.ablations_md || "未报告"}</MD>
      </section>
      <section id="sec-paper-checks">
        <h2>局限性、演进脉络与面试深挖</h2>
        <MD>{b.open_checks?.length
          ? b.open_checks.some((text) => /^### /m.test(text))
            ? b.open_checks.join("\n\n")
            : b.open_checks.map((text) => "- " + text).join("\n")
          : "未报告"}</MD>
      </section>
      <section id="sec-paper-judgment">
        <h2><label htmlFor="paper-judgment">我的判断</label></h2>
        <textarea id="paper-judgment" value={judgment} onChange={(e) => set(e.target.value)} />
        <Action run={() => bodyPatch(item, { user_judgment: judgment })}>
          保存我的判断
        </Action>
      </section>
    </>
  );
}
export function EntryDetail() {
  const { id = "" } = useParams(),
    res = useLoad<Entry>("/entries/" + enc(id));
  return res?.value ? (
    <Reader key={id} item={res.value} />
  ) : (
    <Loading error={res?.error} />
  );
}
function Reader({ item }: { item: Entry }) {
  const b = item.body,
    flows = useFlows(),
    loc = useLocation(),
    reader = useRef<HTMLDivElement>(null),
    [edit, setEdit] = useState(false),
    [selection, sel] = useState<{ quote: string; x: number; y: number } | null>(
      null,
    ),
    [question, askQ] = useState<{
      text: string;
      source?: string;
      locator?: string;
    } | null>(null);
  useEffect(() => {
    if (loc.hash) document.getElementById(loc.hash.slice(1))?.scrollIntoView();
  }, [loc.hash]);
  useEffect(() => {
    function change() {
      const s = window.getSelection(),
        quote = s?.toString().trim();
      if (
        !s?.rangeCount ||
        !quote ||
        !reader.current?.contains(s.anchorNode) ||
        !reader.current?.contains(s.focusNode)
      ) {
        sel(null);
        return;
      }
      const r = s.getRangeAt(0).getBoundingClientRect();
      sel({
        quote,
        x: Math.max(10, Math.min(innerWidth - 280, r.left)),
        y: Math.max(65, r.top - 44),
      });
    }
    document.addEventListener("selectionchange", change);
    return () => document.removeEventListener("selectionchange", change);
  }, []);
  async function selectionAnchor(): Promise<Anchor> {
    const quote = selection?.quote || "",
      ids = new Set([
        item.source_id,
        ...(item.evidence_links || []).map((c) => c.source_id),
      ]);
    for (const id of ids) {
      if (!id) continue;
      const raw = await api<{ chunks: Chunk[] }>("/sources/" + id + "/content"),
        hit = raw.chunks.find((c) => c.content.includes(quote));
      if (hit)
        return {
          anchor_entry_id: item.id,
          anchor_source_id: id,
          anchor_locator: hit.locator_label,
          anchor_quote: quote,
        };
    }
    return {
      anchor_entry_id: item.id,
      anchor_locator: "条目正文",
      anchor_quote: quote,
    };
  }
  return (
    <div className="reader-layout">
      <div className="reader">
        <Link to="/wiki" className="back">
          <ChevronLeft size={14} />
          专题目录
        </Link>
        <div className="tagline">
          {kinds[item.entry_type]}　{item.tags.join(" / ")}
        </div>
        <h1>{item.title}</h1>
        <div className="actions reader-actions">
          <Action run={() => flows.ask({ anchor_entry_id: item.id })}>
            <MessagesSquare size={15} />
            针对本条目提问
          </Action>
          <Action
            thinking="Codex 正在出题…" run={() =>
              flows.interview(
                item.entry_type === "concept" ? "topic" : item.entry_type,
                item.entry_type === "concept" ? item.title : item.id,
                item.id,
              )
            }
          >
            <Mic size={15} />
            考考我
          </Action>
          {item.entry_type !== "project" && <Action run={() => write("/entries/"+item.id+"/mastery","POST",{mastered:!item.mastered})}>{item.mastered ? "已掌握" : "标记已掌握 (+25 XP)"}</Action>}
          <button onClick={() => setEdit(true)}>
            <Pencil size={14} />
            编辑条目
          </button>
        </div>
        <div ref={reader} className="readbody">
          {item.entry_type === "concept" ? (
            <>
              <section id="sec-intuition">
                <h2>一句话直觉</h2>
                <blockquote>
                  <MD>{b.intuition_example || item.summary}</MD>
                </blockquote>
                <Cites items={item.evidence_links} entry={item.id} />
              </section>
              {(b.diagram_id || b.diagram_mermaid) && (
                <section id="sec-diagram">
                  <h2>核心图解</h2>
                  {b.diagram_id && <MonographDiagram id={b.diagram_id} />}
                  {b.diagram_mermaid && (
                    <MermaidFigure code={b.diagram_mermaid} />
                  )}
                </section>
              )}
              <section id="sec-principles">
                <h2>底层原理与对比</h2>
                <MD>{b.principles_md}</MD>
              </section>
              <section id="sec-formulas">
                <h2>关键公式与算例</h2>
                <MD>{b.formulas_md}</MD>
              </section>
              {b.recent_models_md && (
                <section className="editorial-section" id="sec-recent-models">
                  <h2>近期主流模型演化与取舍</h2>
                  <MD>{b.recent_models_md}</MD>
                </section>
              )}
              <Related item={item} />
              <section id="sec-impl">
                <Fold title="最小实现骨架">
                  <MD>{b.implementation_md}</MD>
                </Fold>
              </section>
              <section id="sec-misconceptions">
                <h2>高频面试误区</h2>
                <ol>
                  {b.misconceptions?.map((m, i) => (
                    <li key={i}>
                      <MD>{m}</MD>
                    </li>
                  ))}
                </ol>
                <Action
                  thinking="Codex 正在出题…" run={() => flows.interview("topic", item.title, item.id)}
                >
                  考考我
                </Action>
              </section>
            </>
          ) : item.entry_type === "paper" ? (
            <Paper item={item} />
          ) : (
            <Project item={item} add={() => askQ({ text: "" })} />
          )}
          {item.entry_type !== "paper" && !!b.open_checks?.length && <section>
            <h2>待核验的问题</h2>
            {b.open_checks.map((check, i) => <MD key={i}>{check}</MD>)}
          </section>}
          <Honest notes={b.honesty_notes} />
          {item.entry_type !== "concept" && b.diagram_mermaid && (
            <section>
              <h2>核心图解</h2>
              <MermaidFigure code={b.diagram_mermaid} />
            </section>
          )}
          {item.entry_type !== "concept" && b.recent_models_md && (
            <section>
              <h2>近期模型演化</h2>
              <MD>{b.recent_models_md}</MD>
            </section>
          )}
          <section id="sec-saved-qa">
            <h2>已沉淀的问答</h2>
            {b.saved_qa?.length ? (
              b.saved_qa.map((a, i) => {
                const answer = <>
                  <MD>{a.content_md}</MD>
                  <Cites items={a.citations} entry={item.id} />
                  <Honest notes={a.missing_evidence_notes} />
                </>;
                return item.entry_type === "paper"
                  ? <div key={i}><h3>{a.question}</h3>{answer}</div>
                  : <Fold key={i} title={a.question}>{answer}</Fold>;
              })
            ) : (
              <p className="muted">存回本条目的问答会出现在这里。</p>
            )}
          </section>
        </div>
        {selection && (
          <div
            className="selectionbar"
            style={{ left: selection.x, top: selection.y }}
            onMouseDown={(e) => e.preventDefault()}
          >
            <Action run={async () => flows.ask(await selectionAnchor())}>
              <Quote size={14} />
              针对选段追问
            </Action>
            {item.entry_type === "project" && (
              <Action
                run={async () => {
                  const a = await selectionAnchor();
                  askQ({
                    text: a.anchor_quote || "",
                    source: a.anchor_source_id || undefined,
                    locator: a.anchor_source_id
                      ? a.anchor_locator || undefined
                      : undefined,
                  });
                  sel(null);
                }}
              >
                记为待学问题
              </Action>
            )}
          </div>
        )}
        {edit && <EditEntry item={item} close={() => setEdit(false)} />}{" "}
        {question && (
          <QuestionForm
            item={item}
            initial={question}
            close={() => askQ(null)}
          />
        )}
      </div>
      <ReaderToc root={reader} />
    </div>
  );
}
