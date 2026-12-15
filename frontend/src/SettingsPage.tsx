import { UsageContext, UsagePanel } from "./UsageUi";
import { useContext, useState } from "react";
import { SlidersHorizontal, Activity, FolderOpen } from "lucide-react";
import type { Source, Settings, Health } from "./types";
import { sourceKinds } from "./types";
import { api, changed, useLoad, write } from "./api";
import { Action, AuthSwitch, Desk, Field, Heading, Loading } from "./ui";
import { PrefEditor } from "./PapersPage";
import { SkillLibrary } from "./SkillLibrary";
export function SettingsPage() {
  const data = useLoad<Settings>("/settings"),
    sources = useLoad<Source[]>("/sources");
  return (
    <>
      <Heading title="资料与 Codex" />
      <div className="settingsgrid">
        {data?.value ? (
          <Engine initial={data.value} />
        ) : (
          <Loading error={data?.error} />
        )}
        <PrefEditor />
      </div>
      <section>
        <h2>模型用量与额度</h2>
        <UsagePanel />
      </section>
      <SkillLibrary />
      <div className="sectionline">
        <h2>
          <FolderOpen size={18} />
          本地资料与 AI 授权
        </h2>
      </div>
      <p className="secondary">
        撤销授权会移除 codex_stage 中的资料副本，并重置当前 AI 线程。
      </p>
      <div className="tablewrap">
        <table>
          <thead>
            <tr>
              <th>资料名称</th>
              <th>类型</th>
              <th>定位范围</th>
              <th>AI 授权</th>
              <th>原文</th>
            </tr>
          </thead>
          <tbody>
            {sources?.value?.map((s) => (
              <SourceRow key={s.id} s={s} />
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
function SourceRow({ s }: { s: Source }) {
  const { open } = useContext(Desk);
  return (
    <tr>
      <td>{s.title}</td>
      <td>{sourceKinds[s.kind]}</td>
      <td className="mono">{s.locator_summary || "暂无定位"}</td>
      <td>
        <AuthSwitch id={s.id} enabled={!!s.ai_authorized} />
      </td>
      <td>
        <button
          onClick={(e) =>
            open({ source_id: s.id, locator_label: "" }, e.currentTarget)
          }
        >
          查看原文
        </button>
      </td>
    </tr>
  );
}
function Engine({ initial }: { initial: Settings }) {
  const active = useContext(UsageContext)?.active_model;
  const [s, set] = useState(initial),
    [saved, save] = useState(false),
    [checked, check] = useState<Health | null>(null),
    res = useLoad<{ codex: Health }>("/health"),
    h = checked || res?.value?.codex;
  function field<K extends keyof Settings>(k: K, v: Settings[K]) {
    set({ ...s, [k]: v });
    save(false);
  }
  return (
    <section className="panel formstack">
      <div className="sectionline">
        <h2>
          <SlidersHorizontal size={18} />
          Codex 引擎
        </h2>
        <span className={"badge " + (h?.logged_in ? "green" : "amber")}>
          {h?.logged_in ? "已登录" : h ? "尚未就绪" : "检测中"}
        </span>
      </div>
      {h && (
        <div className="enginedetail">
          <code>{h.version || "未检测到版本"}</code>
          <p>{h.error || h.login_status}</p>
        </div>
      )}
      <Field label="可执行文件路径">
        <input
          value={s.codex_path || ""}
          placeholder={h?.path || "自动查找 codex.exe"}
          onChange={(e) => field("codex_path", e.target.value || null)}
        />
      </Field>
      <div className="twocol">
        <Field label="默认模型">
          <input
            value={s.default_model || ""}
            placeholder={
              active
                ? "默认（当前：" + active + "）"
                : "跟随 Codex 默认"
            }
            onChange={(e) => field("default_model", e.target.value || null)}
          />
        </Field>
        <Field label="推理强度">
          <select
            value={s.reasoning_effort || ""}
            onChange={(e) => field("reasoning_effort", e.target.value || null)}
          >
            <option value="">跟随默认设置</option>
            {["minimal", "low", "medium", "high", "xhigh"].map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        </Field>
      </div>
      <Field label="网络代理">
        <select
          value={s.proxy_mode}
          onChange={(e) =>
            field("proxy_mode", e.target.value as Settings["proxy_mode"])
          }
        >
          <option value="system">自动跟随系统代理</option>
          <option value="custom">手动指定代理</option>
          <option value="direct">禁用代理直连</option>
        </select>
      </Field>
      {s.proxy_mode === "custom" && (
        <Field label="代理 URL">
          <input
            value={s.proxy_url || ""}
            onChange={(e) => field("proxy_url", e.target.value || null)}
            placeholder="http://127.0.0.1:7890"
          />
        </Field>
      )}
      {s.detected_system_proxy && (
        <small className="secondary">
          检测到系统代理 <code>{s.detected_system_proxy}</code>
        </small>
      )}
      <div className="actions">
        <Action
          className="primary"
          run={async () => {
            const {
              codex_path,
              default_model,
              reasoning_effort,
              proxy_mode,
              proxy_url,
            } = s;
            await write("/settings", "PUT", {
              codex_path,
              default_model,
              reasoning_effort,
              proxy_mode,
              proxy_url,
            });
            save(true);
          }}
        >
          {saved ? "设置已保存" : "保存引擎设置"}
        </Action>
        <Action
          run={async () => {
            check(await api<Health>("/settings/codex-check", "POST"));
            changed();
          }}
        >
          <Activity size={14} />
          检查 Codex 状态
        </Action>
      </div>
    </section>
  );
}
