import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
} from "react";
import { Link } from "react-router-dom";
import type { GrowthSummary, XpAward } from "./types";

export const GrowthContext = createContext<
  { value?: GrowthSummary; error?: string } | undefined
>(undefined);
export const useGrowth = () => useContext(GrowthContext);

export function ProgressBar({
  value,
  label,
}: {
  value: number;
  label: string;
}) {
  return (
    <progress
      className="xp-progress"
      max={100}
      value={value}
      aria-label={label}
    />
  );
}

export function SidebarLevelCard() {
  const growth = useGrowth()?.value;
  if (!growth) return null;
  return (
    <Link className="sidebar-level" to="/growth">
      <div>
        <b className="lv-pill">Lv.{growth.level}</b>
        <strong>{growth.title}</strong>
        <small>{growth.total_xp} XP</small>
      </div>
      <ProgressBar value={growth.progress_percent} label="总等级进度" />
      <span className="sidebar-attrs">
        {growth.attributes.map((a, i) => (
          <span key={a.id}>{["理论", "工程", "实战"][i]} Lv.{a.level}</span>
        ))}
      </span>
    </Link>
  );
}

function Toast({
  award,
  close,
}: {
  award: XpAward;
  close: (id: string) => void;
}) {
  useEffect(() => {
    const timer = window.setTimeout(() => close(award.id), 4500);
    return () => window.clearTimeout(timer);
  }, [award.id, close]);
  return (
    <button
      className={award.leveled_up ? "xp-up" : ""}
      onClick={() => close(award.id)}
    >
      <b>+{award.amount} XP</b> · {award.attribute_name} · {award.label}
      {award.leveled_up && (
        <strong>
          升级至 Lv.{award.level} · {award.title}
        </strong>
      )}
    </button>
  );
}
export function XpToastHost() {
  const [items, set] = useState<XpAward[]>([]);
  const close = useCallback(
    (id: string) => set((old) => old.filter((e) => e.id !== id)),
    [],
  );
  useEffect(() => {
    const onXp = (event: Event) =>
      set((old) => old.concat((event as CustomEvent<XpAward[]>).detail));
    window.addEventListener("vault-xp", onXp);
    return () => window.removeEventListener("vault-xp", onXp);
  }, []);
  return (
    <div className="xp-toast-stack" aria-live="polite">
      {items.map((e) => (
        <Toast key={e.id} award={e} close={close} />
      ))}
    </div>
  );
}
