import { MonographDiagram } from "./MonographDiagrams";
import { SynthesizeModal, CategorySelect } from "./SynthesizeModal";
import type { Branch } from "./types";
import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Plus,
  Search,
  Trash2,
  BookOpen,
  Newspaper,
  FolderOpen,
} from "lucide-react";
import { enc, useLoad, write } from "./api";
import { kinds, type Entry, type Kind } from "./types";
import { Action, Field, Heading, Loading, Modal, plainWiki } from "./ui";
function groups(branch: Branch) {
  const known = new Set(
    branch.sections.flatMap((s) => s.entries.map((e) => e.id)),
  );
  const extra = branch.entries.filter((e) => !known.has(e.id));
  return extra.length
    ? [
        ...branch.sections,
        { id: "other", title: "其他条目", subtitle: "", entries: extra },
      ]
    : branch.sections;
}
const treeEntry = (e: Branch["entries"][number]) => (
  <Link key={e.id} to={"/entries/" + enc(e.id)}>
    {e.title}
  </Link>
);
export function WikiDirectory() {
  const [type, setType] = useState(""),
    [q, setQ] = useState(""),
    [tag, setTag] = useState(""),
    [create, show] = useState(false),
    [remove, del] = useState<Entry | null>(null);
  const [branch, choose] = useState(""),
    [expanded, expand] = useState<string[]>([]),
    [draft, setDraft] = useState(false);
  const tree = useLoad<Branch[]>("/taxonomy"),
    current = tree?.value?.find((b) => b.id === branch);
  const all = useLoad<Entry[]>("/entries"),
    params = new URLSearchParams();
  if (type) params.set("type", type);
  if (tag) params.set("tag", tag);
  if (q) params.set("q", q);
  const hits = useLoad<Entry[]>("/entries?" + params.toString());
  const rows = hits?.value?.filter(
    (e) => !current || current.entries.some((i) => i.id === e.id),
  );
  const roadmap = current && current.sections.length > 0 && !q.trim();
  const results = new Map(rows?.map((e) => [e.id, e]));
  const renderRow = (e: Entry) => (
    <div className="directoryrow" key={e.id}>
      <span className="fileicon">
        {e.entry_type === "paper" ? (
          <Newspaper />
        ) : e.entry_type === "project" ? (
          <FolderOpen />
        ) : (
          <BookOpen />
        )}
      </span>
      <div>
        <div className="tagline">
          {kinds[e.entry_type]}　{e.tags.join(" / ")}
        </div>
        <h3>
          <Link to={"/entries/" + e.id}>{e.title}</Link>
        </h3>
        <p>{plainWiki(e.summary)}</p>
      </div>
      <button className="icon delete" title="删除条目" onClick={() => del(e)}>
        <Trash2 size={15} />
      </button>
    </div>
  );
  return (
    <>
      <Heading title="专题目录">
        <button onClick={() => setDraft(true)}>用 Codex 整理草稿</button>
        <button className="primary" onClick={() => show(true)}>
          <Plus size={16} />
          新建条目
        </button>
      </Heading>
      <div className="topic-layout">
        <nav className="topic-tree" aria-label="专题树">
          <button aria-pressed={!branch} onClick={() => choose("")}>
            全部条目
          </button>
          {tree?.value?.map((b) => (
            <div key={b.id}>
              <button
                aria-expanded={expanded.includes(b.id)}
                aria-pressed={b.id === branch}
                onClick={() => {
                  choose(b.id);
                  expand(
                    expanded.includes(b.id)
                      ? expanded.filter((id) => id !== b.id)
                      : [...expanded, b.id],
                  );
                }}
              >
                {b.title}
                <small>{b.entries.length}</small>
              </button>
              {expanded.includes(b.id) &&
                (b.sections.length
                  ? groups(b).map((s) => (
                      <div className="tree-section" key={s.id}>
                        <span>{s.title}</span>
                        {s.entries.map(treeEntry)}
                      </div>
                    ))
                  : b.entries.map(treeEntry))}
            </div>
          ))}
        </nav>
        <div className="topic-results">
          {current && (
            <header>
              <h2>{current.title}</h2>
              <p>{current.description}</p>
              {roadmap && (
                <>
                  <p className="volume-count">
                    {current.sections.length} 个层次 ·{" "}
                    {current.sections.reduce((n, s) => n + s.entries.length, 0)}{" "}
                    篇完全体
                  </p>
                  {current.roadmap_diagram_id && (
                    <MonographDiagram id={current.roadmap_diagram_id} />
                  )}
                </>
              )}
            </header>
          )}
          <div className="directoryfilter">
            <div className="tabs">
              {[["", "全部"], ...Object.entries(kinds)].map(([k, v]) => (
                <button
                  className={k === type ? "on" : ""}
                  key={k}
                  onClick={() => setType(k)}
                >
                  {v}
                </button>
              ))}
            </div>
            <div className="row">
              <select
                aria-label="标签"
                value={tag}
                onChange={(e) => setTag(e.target.value)}
              >
                <option value="">所有标签</option>
                {[...new Set(all?.value?.flatMap((e) => e.tags))].map((t) => (
                  <option key={t}>{t}</option>
                ))}
              </select>
              <div className="inputicon">
                <Search size={15} />
                <input
                  placeholder="搜索目录"
                  value={q}
                  onChange={(e) => setQ(e.target.value)}
                />
              </div>
            </div>
          </div>
          <div className="directorylist">
            {rows ? (
              rows.length ? (
                roadmap ? (
                  groups(current).map((s) => {
                    const ordered = s.entries.flatMap((ref) => {
                      const match = results.get(ref.id);
                      return match ? [match] : [];
                    });
                    return (
                      ordered.length > 0 && (
                        <section className="volume-section" key={s.id}>
                          <h3>{s.title}</h3>
                          {s.subtitle && <p>{s.subtitle}</p>}
                          {ordered.map(renderRow)}
                        </section>
                      )
                    );
                  })
                ) : (
                  rows.map(renderRow)
                )
              ) : (
                <p>没有匹配的条目。</p>
              )
            ) : (
              <Loading error={hits?.error} />
            )}
          </div>
          {roadmap && current.linked_papers.length > 0 && (
            <section className="volume-papers">
              <h3>关联经典论文</h3>
              {current.linked_papers.map((p) => (
                <Link to={"/entries/" + enc(p.id)} key={p.id}>
                  <span>{p.arxiv_id || "论文"}</span>
                  {p.title}
                </Link>
              ))}
            </section>
          )}
        </div>
      </div>
      {draft && (
        <SynthesizeModal
          initialCategory={branch || undefined}
          close={() => setDraft(false)}
        />
      )}
      {create && <Create initialCategory={branch} close={() => show(false)} />}{" "}
      {remove && (
        <Modal title="删除条目" close={() => del(null)}>
          <div className="formstack">
            <p>确认删除《{remove.title}》及其关联问题和证据记录？</p>
            <Action
              className="danger"
              run={async () => {
                await write("/entries/" + remove.id, "DELETE");
                del(null);
              }}
            >
              确认删除
            </Action>
          </div>
        </Modal>
      )}
    </>
  );
}
function Create({
  close,
  initialCategory,
}: {
  close: () => void;
  initialCategory: string;
}) {
  const [cat, choose] = useState(initialCategory);
  const [type, setType] = useState<Kind>("concept"),
    [title, set] = useState(""),
    [summary, desc] = useState(""),
    navigate = useNavigate();
  return (
    <Modal title="创建百科条目" close={close}>
      <div className="formstack">
        <CategorySelect automatic value={cat} change={choose} />
        <Field label="条目类型">
          <select
            value={type}
            onChange={(e) => setType(e.target.value as Kind)}
          >
            {Object.entries(kinds).map(([k, v]) => (
              <option key={k} value={k}>
                {v}
              </option>
            ))}
          </select>
        </Field>
        <Field label="标题">
          <input
            autoFocus
            value={title}
            onChange={(e) => set(e.target.value)}
          />
        </Field>
        <Field label="简短说明">
          <textarea value={summary} onChange={(e) => desc(e.target.value)} />
        </Field>
        <Action
          className="primary"
          disabled={!title.trim()}
          run={async () => {
            const e = await write<Entry>("/entries", "POST", {
              entry_type: type,
              title,
              summary,
              body: cat ? { category_id: cat } : {},
            });
            close();
            navigate("/entries/" + enc(e.id));
          }}
        >
          创建条目
        </Action>
      </div>
    </Modal>
  );
}
