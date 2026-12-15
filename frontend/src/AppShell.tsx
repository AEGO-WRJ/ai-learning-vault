import { GrowthContext, SidebarLevelCard, XpToastHost } from "./GrowthUi";
import { Sprout, BriefcaseBusiness } from "lucide-react";
import { UsageContext, GlobalQuotaCard } from "./UsageUi";
import type { UsageSummary, GrowthSummary } from "./types";
import { SynthesizeModal } from "./SynthesizeModal";
import { useEffect, useRef, useState } from "react";
import {
  Link,
  NavLink,
  Outlet,
  useLocation,
  useNavigate,
} from "react-router-dom";
import {
  LibraryBig,
  BookOpen,
  FolderTree,
  Newspaper,
  MessagesSquare,
  AudioLines,
  SquareCode,
  SlidersHorizontal,
  Search,
  FilePlus2,
  Moon,
  Sun,
  Menu,
  PanelLeftClose,
  FileText,
  CornerDownLeft,
  ArrowUpLeft,
  Quote,
  ChevronRight,
  HardDrive,
} from "lucide-react";
import {
  Desk,
  Action,
  AuthSwitch,
  Field,
  Modal,
  Loading,
  useFlows,
  Notice,
} from "./ui";
import { enc, useLoad, write } from "./api";
import {
  kinds,
  sourceKinds,
  type Source,
  type Entry,
  type Citation,
  type Chunk,
  type Health,
} from "./types";
const navGroups = [
  {
    group: "百科",
    links: [
      { to: "/", title: "首页与精选", Icon: BookOpen },
      { to: "/wiki", title: "专题目录", Icon: FolderTree },
      { to: "/papers", title: "论文发现", Icon: Newspaper },
    ],
  },
  {
    group: "问答与面试",
    links: [
      { to: "/ask", title: "我来问", Icon: MessagesSquare },
      { to: "/interview", title: "AI 来问", Icon: AudioLines },
      { to: "/real-interviews", title: "真实面试", Icon: BriefcaseBusiness },
    ],
  },
  {
    group: "成长与配置",
    links: [
      { to: "/growth", title: "成长与技能树", Icon: Sprout },
      { to: "/practice", title: "算法与算子练习", Icon: SquareCode },
      { to: "/settings", title: "资料与 Codex", Icon: SlidersHorizontal },
    ],
  },
];
export function ImportModal({
  close,
  digest = false,
  afterImport,
}: {
  close: () => void;
  digest?: boolean;
  afterImport?: (id: string, authorized: boolean) => void;
}) {
  const [mode, tab] = useState("upload"),
    [file, setFile] = useState<File | null>(null),
    [path, setPath] = useState(""),
    [title, setTitle] = useState(""),
    [kind, setKind] = useState(""),
    [authorized, auth] = useState(false),
    [content, setContent] = useState("");
  async function save(organize = false) {
    let source: Source | undefined;
    if (digest)
      await write("/papers/import-digest", "POST", {
        title: title || "具身智能周报",
        content,
        ai_authorized: authorized,
      });
    else if (mode === "path")
      source = await write<Source>("/sources/import", "POST", {
        path,
        title: title || undefined,
        kind: kind || undefined,
        ai_authorized: authorized,
      });
    else {
      if (!file) return;
      const data = new FormData();
      data.set("file", file);
      if (title) data.set("title", title);
      if (kind) data.set("kind", kind);
      data.set("ai_authorized", String(authorized));
      source = await write<Source>("/sources/import", "POST", data);
    }
    close();
    if (organize && source) afterImport?.(source.id, authorized);
  }
  return (
    <Modal title={digest ? "导入周报" : "导入资料"} close={close}>
      <div className="formstack">
        {!digest && (
          <div className="tabs">
            {[
              ["upload", "上传文件"],
              ["path", "本机路径"],
            ].map(([v, t]) => (
              <button
                key={v}
                className={v === mode ? "on" : ""}
                onClick={() => tab(v)}
              >
                {t}
              </button>
            ))}
          </div>
        )}
        {digest ? (
          <Field label="周报正文">
            <textarea
              rows={8}
              placeholder="粘贴周报及论文链接"
              value={content}
              onChange={(e) => setContent(e.target.value)}
            />
          </Field>
        ) : mode === "upload" ? (
          <Field label="选择资料文件">
            <input
              type="file"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
            />
          </Field>
        ) : (
          <Field label="文件绝对路径">
            <input
              value={path}
              onChange={(e) => setPath(e.target.value)}
              placeholder="D:\\notes\\experiment.md"
            />
          </Field>
        )}
        <Field label="标题（可选）">
          <input value={title} onChange={(e) => setTitle(e.target.value)} />
        </Field>
        {!digest && (
          <Field label="资料类型">
            <select value={kind} onChange={(e) => setKind(e.target.value)}>
              <option value="">根据文件识别</option>
              {Object.entries(sourceKinds).map(([k, v]) => (
                <option key={k} value={k}>
                  {v}
                </option>
              ))}
            </select>
          </Field>
        )}
        <label className="check">
          <input
            type="checkbox"
            checked={authorized}
            onChange={(e) => auth(e.target.checked)}
          />
          授权此资料给 AI
        </label>
        <Action
          className="primary"
          disabled={
            digest ? !content.trim() : mode === "path" ? !path.trim() : !file
          }
          run={() => save()}
        >
          {digest ? "导入周报" : "导入资料"}
        </Action>
        {afterImport && (
          <Action
            disabled={mode === "path" ? !path.trim() : !file}
            run={() => save(true)}
          >
            导入并整理草稿
          </Action>
        )}
      </div>
    </Modal>
  );
}
type DrawerState = {
  c: Citation;
  el?: HTMLElement;
  entry?: string;
  scroll: number;
};
function EvidenceDrawer({
  state,
  close,
}: {
  state: DrawerState;
  close: (restore?: boolean) => void;
}) {
  const { c, entry } = state,
    flows = useFlows(),
    sources = useLoad<Source[]>("/sources"),
    raw = useLoad<{ chunks: Chunk[] }>(
      "/sources/" + enc(c.source_id) + "/content",
    ),
    src = sources?.value?.find((s) => s.id === c.source_id);
  const chunks = raw?.value?.chunks || [],
    hit =
      chunks.find((ch) => ch.locator_label === c.locator_label) ||
      chunks.find(
        (ch) => c.quote_excerpt && ch.content.includes(c.quote_excerpt),
      ) ||
      chunks[0];
  const labelRange = /L(\d+)(?:[-–]L?(\d+))?$/.exec(c.locator_label);
  const start =
      c.line_start ?? (labelRange ? Number(labelRange[1]) : undefined),
    end =
      c.line_end ??
      (labelRange ? Number(labelRange[2] || labelRange[1]) : undefined);
  const mark = useRef<HTMLDivElement>(null);
  const citedPage = c.page_num ?? hit?.page_num;
  useEffect(() => {
    mark.current?.scrollIntoView({ block: "center" });
  }, [hit?.id]);
  return (
    <Modal drawer title="证据原文" close={() => close(true)}>
      <div className="drawerbody">
        <div className="row">
          <span className="badge">
            {sourceKinds[src?.kind || ""] || "资料"}
          </span>
          {src && <AuthSwitch id={src.id} enabled={!!src.ai_authorized} />}
        </div>
        <h2>{src?.title}</h2>
        <p className="mono muted">{c.locator_label || hit?.locator_label}</p>
        {!raw?.value ? (
          <Loading error={raw?.error} />
        ) : (
          <div className="sourcecode">
            {chunks.map((ch) => (
              <div key={ch.id} ref={ch === hit ? mark : undefined}>
                {ch.page_num && (
                  <div className="muted">第 {ch.page_num} 页</div>
                )}
                {ch.content.split("\n").map((line, i) => {
                  const n = ch.line_start + i;
                  const lit =
                    !!c.locator_label &&
                    (!citedPage || ch.page_num === citedPage) &&
                    (start !== undefined
                      ? n >= start && n <= (end ?? start)
                      : ch === hit);
                  return (
                    <div
                      key={n}
                      className={"sourceline " + (lit ? "highlight" : "")}
                    >
                      <span>{n}</span>
                      <code>{line || " "}</code>
                    </div>
                  );
                })}
              </div>
            ))}
          </div>
        )}
      </div>
      <footer className="drawerfoot">
        <button onClick={() => close(true)}>
          <ArrowUpLeft size={15} />
          返回原阅读位置
        </button>
        <Action
          className="primary"
          disabled={!hit}
          run={async () => {
            const selected = window.getSelection()?.toString() || "";
            const ch =
              chunks.find((x) => selected && x.content.includes(selected)) ||
              hit;
            await flows.ask({
              anchor_entry_id: entry,
              anchor_source_id: c.source_id,
              anchor_locator: ch.locator_label,
              anchor_quote:
                selected && ch.content.includes(selected)
                  ? selected
                  : c.quote_excerpt && ch.content.includes(c.quote_excerpt)
                    ? c.quote_excerpt
                    : ch.content,
            });
            close();
          }}
        >
          <Quote size={14} />
          针对此段追问
        </Action>
      </footer>
    </Modal>
  );
}
export function AppShell() {
  const summary = useLoad<UsageSummary>('/usage');
  const growth = useLoad<GrowthSummary>('/growth');
  const [draft, setDraft] = useState(false),
    [draftSource, setDraftSource] = useState("");
  const [dark, setDark] = useState(localStorage.getItem("theme") === "dark"),
    [menu, toggle] = useState(false),
    [importing, setImport] = useState(false),
    [drawer, setDrawer] = useState<DrawerState | null>(null),
    [error, setError] = useState("");
  const [q, setQ] = useState(""),
    [term, setTerm] = useState(""),
    [focused, focus] = useState(false),
    search = useRef<HTMLInputElement>(null);
  const loc = useLocation(),
    navigate = useNavigate(),
    health = useLoad<{ codex: Health }>("/health"),
    current = navGroups
      .flatMap((g) => g.links)
      .find((l) => l.to === loc.pathname),
    group =
      navGroups.find((g) => g.links.some((l) => l.to === loc.pathname))
        ?.group || "百科";
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    localStorage.setItem("theme", dark ? "dark" : "light");
  }, [dark]);
  useEffect(() => {
    toggle(false);
    focus(false);
    setQ("");
    window.scrollTo(0, 0);
  }, [loc.pathname, loc.search]);
  useEffect(() => {
    const t = setTimeout(() => setTerm(q.trim()), 130);
    return () => clearTimeout(t);
  }, [q]);
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        search.current?.focus();
      }
      if (e.key === "Escape") {
        focus(false);
        toggle(false);
      }
    };
    const fail = (e: Event) => setError((e as CustomEvent<string>).detail);
    window.addEventListener("keydown", handler);
    window.addEventListener("vault-error", fail);
    return () => {
      window.removeEventListener("keydown", handler);
      window.removeEventListener("vault-error", fail);
    };
  }, []);
  const entries = useLoad<Entry[]>(
      term && focused ? "/entries?q=" + enc(term) : null,
    ),
    sources = useLoad<Source[]>(
      term && focused ? "/sources?q=" + enc(term) : null,
    );
  const open = (c: Citation, el?: HTMLElement, entry?: string) => {
    focus(false);
    const origin = el?.closest(".searchresults") ? search.current || el : el;
    setDrawer({ c, el: origin, entry, scroll: window.scrollY });
  };
  function close(restore = false) {
    const old = drawer;
    setDrawer(null);
    if (restore && old)
      requestAnimationFrame(() => {
        if (old.el?.isConnected) {
          old.el.focus({ preventScroll: true });
          const reduced = matchMedia(
            "(prefers-reduced-motion: reduce)",
          ).matches;
          old.el.scrollIntoView({
            behavior: reduced ? "instant" : "smooth",
            block: "nearest",
          });
          if (!reduced)
            old.el.animate(
              [
                { outline: "3px solid var(--accent-cobalt)" },
                { outline: "0px solid transparent" },
              ],
              { duration: 650 },
            );
        } else window.scrollTo({ top: old.scroll, behavior: "smooth" });
      });
  }
  return (
    <GrowthContext.Provider value={growth}><UsageContext.Provider value={summary?.value}><Desk.Provider value={{ open }}>
      <div className={"shell " + (menu ? "nav-open" : "")}>
        {menu && (
          <button
            className="navscrim"
            aria-label="收起侧栏"
            onClick={() => toggle(false)}
          />
        )}
        <aside className="rail">
          <Link className="brand" to="/">
            <span className="brandmark">
              <LibraryBig size={23} />
            </span>
            <div>
              <strong>研习手记</strong>
              <small>个人学习知识库</small>
            </div>
          </Link>
          <nav>
            {navGroups.map((g) => (
              <section key={g.group}>
                <div className="navlabel">{g.group}</div>
                {g.links.map(({ to, title, Icon }) => (
                  <NavLink key={to} end={to === "/"} to={to}>
                    <Icon size={18} />
                    {title}
                    {to === "/settings" && (
                      <i
                        className={
                          "dot " +
                          (health?.value?.codex.logged_in ? "green" : "")
                        }
                      />
                    )}
                  </NavLink>
                ))}
              </section>
            ))}
          </nav>
          <SidebarLevelCard/><GlobalQuotaCard/><div className="railfoot">
            <HardDrive size={17} />
            <span>本地工作空间</span>
            <span className="mono">v0.5</span>
          </div>
        </aside>
        <div className="stage">
          <header className="topbar">
            <button
              className="mobile icon"
              aria-label="展开导航"
              onClick={() => toggle(!menu)}
            >
              {menu ? <PanelLeftClose /> : <Menu />}
            </button>
            <div className="crumb">
              {group}
              <ChevronRight size={13} />
              <b>{current?.title || "条目阅读"}</b>
            </div>
            <div
              className="searchbox"
              onKeyDown={(e) => {
                const hits = Array.from(
                  e.currentTarget.querySelectorAll<HTMLButtonElement>(
                    ".searchresults button",
                  ),
                );
                if (!hits.length) return;
                if (e.key === "Enter" && e.target === search.current) {
                  e.preventDefault();
                  hits[0].click();
                  return;
                }
                if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
                e.preventDefault();
                const pos = hits.indexOf(e.target as HTMLButtonElement);
                hits[
                  (pos + (e.key === "ArrowDown" ? 1 : -1) + hits.length) %
                    hits.length
                ].focus();
              }}
              onBlur={(e) => {
                if (!e.currentTarget.contains(e.relatedTarget)) focus(false);
              }}
            >
              <Search size={16} />
              <input
                ref={search}
                value={q}
                onFocus={() => focus(true)}
                onChange={(e) => {
                  setQ(e.target.value);
                  focus(true);
                }}
                placeholder="搜索词条、代码与原文"
                aria-label="全局搜索"
              />
              <kbd>Ctrl K</kbd>
              {focused && q.trim() && (
                <div className="searchresults">
                  <b>百科条目</b>
                  {entries?.value?.map((e) => (
                    <button
                      key={e.id}
                      onClick={() => navigate("/entries/" + e.id)}
                    >
                      {e.title}
                      <small>{kinds[e.entry_type]}</small>
                    </button>
                  ))}
                  {entries?.value?.length === 0 && <p>没有匹配条目</p>}
                  <b>原文片段</b>
                  {sources?.value?.flatMap((s) =>
                    (s.matching_chunks || []).map((ch) => (
                      <button
                        key={ch.id}
                        onClick={(e) => open(ch, e.currentTarget)}
                      >
                        <FileText size={14} />
                        <span>{ch.locator_label}</span>
                        <CornerDownLeft size={13} />
                      </button>
                    )),
                  )}
                  {sources?.value?.length === 0 && <p>没有匹配原文</p>}
                  {(sources?.error || entries?.error) && (
                    <Notice error>{sources?.error || entries?.error}</Notice>
                  )}
                </div>
              )}
            </div>
            <button
              onClick={() => {
                setDraftSource("");
                setDraft(true);
              }}
            >
              整理草稿
            </button>
            <button className="importbtn" onClick={() => setImport(true)}>
              <FilePlus2 size={15} />
              导入资料
            </button>
            <button
              className="icon"
              aria-label={dark ? "切换浅色主题" : "切换深色主题"}
              onClick={() => setDark(!dark)}
            >
              {dark ? <Sun size={17} /> : <Moon size={17} />}
            </button>
          </header>
          <main>
            <Outlet />
          </main>
        </div>
      </div>
      {draft && (
        <SynthesizeModal
          initialSource={draftSource}
          close={() => setDraft(false)}
        />
      )}
      {importing && (
        <ImportModal
          afterImport={(id, authorized) => {
            setDraftSource(authorized ? id : "");
            setDraft(true);
          }}
          close={() => setImport(false)}
        />
      )}{" "}
      {drawer && <EvidenceDrawer state={drawer} close={close} />}{" "}
      {error && (
        <Modal title="操作未完成" close={() => setError("")}>
          <div className="formstack">
            <Notice error>{error}</Notice>
            <Link to="/settings" onClick={() => setError("")}>
              查看资料与 Codex 设置
            </Link>
          </div>
        </Modal>
      )}
      <XpToastHost />
    </Desk.Provider></UsageContext.Provider></GrowthContext.Provider>
  );
}
