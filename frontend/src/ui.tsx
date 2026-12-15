import { AiThinking } from "./UsageUi";
import {
  createContext,
  lazy,
  Suspense,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { Link, useNavigate } from "react-router-dom";
import { LoaderCircle, Link2, X, TriangleAlert } from "lucide-react";
import { write, report, enc } from "./api";
import type { Citation, Anchor, QA, Mode, Interview } from "./types";
export const Desk = createContext<{
  open: (c: Citation, el?: HTMLElement, entry?: string) => void;
}>({ open: () => {} });
export const useDesk = () => useContext(Desk);
export function AuthSwitch({ id, enabled }: { id: string; enabled: boolean }) {
  const [busy, setBusy] = useState(false);
  return (
    <button
      type="button"
      role="switch"
      aria-checked={enabled}
      aria-label="授权给 AI"
      className="authswitch"
      disabled={busy}
      onClick={async () => {
        setBusy(true);
        try {
          await write("/sources/" + enc(id), "PATCH", {
            ai_authorized: !enabled,
          });
        } catch (e) {
          report(e);
        } finally {
          setBusy(false);
        }
      }}
    >
      <span aria-hidden="true" className="switchtrack">
        <i />
      </span>
      {enabled ? "已授权给 AI" : "授权给 AI"}
    </button>
  );
}
export function Cite({ c, entry }: { c: Citation; entry?: string }) {
  const { open } = useDesk();
  return (
    <button
      className="cite"
      title={c.locator_label}
      onClick={(e) => open(c, e.currentTarget, entry)}
    >
      <Link2 size={13} />
      {c.locator_label || "查看原文"}
    </button>
  );
}
export function Cites({
  items = [],
  entry,
}: {
  items?: Citation[];
  entry?: string;
}) {
  return (
    <div className="anchors">
      {items.map((c, i) => (
        <Cite key={i} c={c} entry={entry} />
      ))}
    </div>
  );
}
export function Action({
  run,
  children,
  className = "",
  disabled = false,
  thinking,
  title,
}: {
  run: () => unknown;
  children: ReactNode;
  className?: string;
  disabled?: boolean;
  thinking?: string;
  title?: string;
}) {
  const [busy, set] = useState(false);
  return (
    <button
      type="button"
      className={className}
      title={title}
      disabled={busy || disabled}
      onClick={async () => {
        set(true);
        try {
          await run();
        } catch (e) {
          report(e);
        } finally {
          set(false);
        }
      }}
    >
      {busy && thinking ? <AiThinking label={thinking}/> : <>{busy && <LoaderCircle className="spin" size={15} />} {children}</>}
    </button>
  );
}
export function useFlows() {
  const navigate = useNavigate();
  return {
    ask: async (anchor: Anchor = {}, draft = "") => {
      const s = await write<QA>("/qa/sessions", "POST", anchor);
      navigate("/ask?s=" + enc(s.id), { state: { draft } });
    },
    interview: async (mode: Mode, key: string, entryId?: string) => {
      const payload =
        (mode === "topic" || mode === "free")
          ? { topic: key, entry_id: entryId }
          : mode === "practice"
            ? { problem_id: key }
            : { entry_id: key };
      const s = await write<Interview>("/interviews", "POST", {
        mode,
        ...payload,
      });
      navigate("/interview?s=" + enc(s.id));
    },
  };
}
const RenderedMarkdown = lazy(() => import("./RenderedMarkdown"));
export function MD({ children }: { children?: string }) {
  return (
    <div className="prose">
      <Suspense fallback={<p>{children}</p>}>
        <RenderedMarkdown text={children || ""} />
      </Suspense>
    </div>
  );
}
export function Notice({
  children,
  error = false,
}: {
  children: ReactNode;
  error?: boolean;
}) {
  return (
    <div
      className={"notice " + (error ? "error" : "")}
      role={error ? "alert" : "note"}
    >
      <TriangleAlert size={16} />
      <div>{children}</div>
    </div>
  );
}
export function Honest({ notes }: { notes?: string[] }) {
  return notes?.length ? (
    <Notice>
      {notes.map((n, i) => (
        <div key={i}>{n}</div>
      ))}
    </Notice>
  ) : null;
}
export function Loading({ error }: { error?: string }) {
  return error ? (
    <Notice error>
      {error} <Link to="/settings">查看设置</Link>
    </Notice>
  ) : (
    <p className="muted" role="status">
      正在读取…
    </p>
  );
}
export function Modal({
  title,
  children,
  close,
  drawer = false,
}: {
  title: string;
  children: ReactNode;
  close: () => void;
  drawer?: boolean;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    ref.current?.showModal();
    const el = ref.current;
    return () => el?.close();
  }, []);
  return (
    <dialog
      ref={ref}
      className={drawer ? "drawer" : "modal"}
      onCancel={(e) => {
        e.preventDefault();
        close();
      }}
      onClick={(e) => {
        if (e.target === ref.current) {
          const r = ref.current.getBoundingClientRect();
          if (
            e.clientX < r.left ||
            e.clientX > r.right ||
            e.clientY < r.top ||
            e.clientY > r.bottom
          )
            close();
        }
      }}
      aria-label={title}
    >
      <header className="modalhead">
        <h2>{title}</h2>
        <button className="icon" aria-label="关闭" onClick={close}>
          <X size={18} />
        </button>
      </header>
      {children}
    </dialog>
  );
}
export function Field({
  label,
  children,
}: {
  label: string;
  children: ReactNode;
}) {
  return (
    <label className="field">
      <span>{label}</span>
      {children}
    </label>
  );
}
export function Heading({
  title,
  children,
}: {
  title: string;
  children?: ReactNode;
}) {
  return (
    <header className="heading">
      <h1>{title}</h1>
      <div className="actions">{children}</div>
    </header>
  );
}
export function plainWiki(text = "") {
  return text
    .replace(/\[\[([^|\]]+)\|([^\]]+)\]\]/g, "$2")
    .replace(/\[\[([^\]]+)\]\]/g, "$1");
}
