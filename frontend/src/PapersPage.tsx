import type { Usage } from "./types";
import { UsageChip } from "./UsageUi";
import { useState } from "react";
import { Link } from "react-router-dom";
import {
  Bookmark,
  ThumbsUp,
  ThumbsDown,
  ExternalLink,
  CalendarDays,
  RotateCw,
  FilePlus2,
  Network,
} from "lucide-react";
import { useLoad, write } from "./api";
import { Action, Cites, Field, Heading, Loading, Modal, Notice } from "./ui";
import { ImportModal } from "./AppShell";
import type { Entry, Weekly, Preferences } from "./types";
export function Scope({ scope }: { scope?: string }) {
  return (
    <span className={"badge " + (scope === "abstract_only" ? "amber" : "blue")}>
      {scope === "abstract_only"
        ? "仅摘要"
        : scope === "full_paper" || scope === "pdf_extracted"
          ? "全文"
          : "范围待补充"}
    </span>
  );
}
export function PaperActions({ paper }: { paper: Entry }) {
  const [choice, setChoice] = useState(""),
    [reason, setReason] = useState("");
  const b = paper.body,
    endpoint = "/papers/" + paper.id + "/feedback";
  return (
    <div className="paperactions">
      <Action
        className={b.bookmarked ? "selected" : ""}
        run={() => write(endpoint, "POST", { bookmarked: !b.bookmarked })}
      >
        <Bookmark size={14} fill={b.bookmarked ? "currentColor" : "none"} />
        {b.bookmarked ? "已收藏" : "收藏"}
      </Action>
      {[
        ["worth_reading", "值得读"],
        ["less_like_this", "少推这类"],
      ].map(([key, t], i) => (
        <button
          key={key}
          className={b.feedback === key ? "selected" : ""}
          onClick={() => {
            setChoice(key);
            setReason(b.feedback_reason || "");
          }}
        >
          {i ? <ThumbsDown size={14} /> : <ThumbsUp size={14} />} {t}
        </button>
      ))}
      {choice && (
        <Modal
          title={choice === "worth_reading" ? "值得读" : "少推这类"}
          close={() => setChoice("")}
        >
          <div className="formstack">
            <Field label="推荐反馈理由（可选）">
              <textarea
                value={reason}
                onChange={(e) => setReason(e.target.value)}
              />
            </Field>
            <Action
              className="primary"
              run={async () => {
                await write(endpoint, "POST", { feedback: choice, reason });
                setChoice("");
              }}
            >
              保存反馈
            </Action>
          </div>
        </Modal>
      )}
    </div>
  );
}
export function PaperMeta({
  paper,
  full = false,
}: {
  paper: Entry;
  full?: boolean;
}) {
  const b = paper.body,
    items = [
      ["测试硬件", b.hardware],
      ["对照方案", b.baseline],
      ["指标范围", b.metric_scope],
      ...(full
        ? [
            ["适用条件", b.applicable_conditions],
            ["渠道来源", b.channels?.join("、")],
          ]
        : []),
    ];
  return (
    <dl className="metatable">
      {items.map(([label, v]) => (
        <div key={label}>
          <dt>{label}</dt>
          <dd className={!v || v === "未报告" ? "unreported" : ""}>
            {v || "未报告"}
          </dd>
        </div>
      ))}
    </dl>
  );
}
export function PaperQuestions({ paper }: { paper: Entry }) {
  return (
    <dl className="threeq">
      {[
        ["为什么值得读", paper.body.why_worth_reading],
        ["作者验证了什么", paper.body.what_verified],
        ["先看哪里", paper.body.where_to_start],
      ].map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{v || "待补充"}</dd>
        </div>
      ))}
    </dl>
  );
}
function AttentionPlate() {
  const tiles = (x: number, y: number, fill: string) =>
    Array.from({ length: 25 }, (_, i) => {
      const a = i % 5,
        b = Math.floor(i / 5),
        xx = x + (a - b) * 9,
        yy = y + (a + b) * 4.4;
      return (
        <path
          key={i}
          d={`M${xx} ${yy} l8.4 4.1 -8.4 4.1 -8.4 -4.1Z`}
          fill={i === 12 || i === 13 ? "#8acbff" : fill}
          stroke="#94bfff"
          strokeWidth=".5"
        />
      );
    });
  return (
    <svg
      className="plate"
      viewBox="0 0 540 152"
      role="img"
      aria-label="FlashAttention 分块计算示意：从 HBM 读取 Q、K、V，在 SRAM 中计算注意力"
    >
      <defs>
        <pattern id="grid" width="13" height="13" patternUnits="userSpaceOnUse">
          <path d="M13 0H0V13" fill="none" stroke="#7297d3" strokeWidth=".38" />
        </pattern>
      </defs>
      <rect width="540" height="152" fill="#18315c" />
      <rect width="540" height="152" fill="url(#grid)" />
      <g transform="translate(0,4)">
        <g>
          {tiles(95, 49, "#345c98")}
          {tiles(95, 39, "#365f9f")}
          {tiles(95, 29, "#4c79b3")}
        </g>
        <path
          d="M148 66 H190 L211 48 H245 M310 68 H364"
          stroke="#98baff"
          strokeDasharray="4 4"
          fill="none"
        />
        {tiles(268, 27, "#477dc4")}
        {tiles(417, 43, "#4072b1")}
        <g fill="#d7e8ff" fontFamily="Consolas,monospace" fontSize="11">
          <text x="48" y="120">
            HBM / Q, K, V
          </text>
          <text x="224" y="104">
            SRAM / tile
          </text>
          <text x="387" y="120">
            Output
          </text>
        </g>
      </g>
    </svg>
  );
}
export function PaperStrip({
  paper,
  feature = false,
}: {
  paper: Entry;
  feature?: boolean;
}) {
  const b = paper.body;
  return (
    <article className={"paperstrip " + (feature ? "featured" : "")}>
      <div className="paperby">
        <Scope scope={b.coverage_scope} />
        <span className="mono muted">{b.arxiv_id || b.venue_or_date}</span>
      </div>
      <h2 className="paper-title">
        <Link to={"/entries/" + paper.id}>{paper.title}</Link>
      </h2>
      <p className="byline">{b.authors || "作者未报告"}</p>
      {feature && b.arxiv_id === "2205.14135" && <AttentionPlate />}
      <PaperQuestions paper={paper} />
      <details className="compactmeta" open>
        <summary>实验条件与测量范围</summary>
        <PaperMeta paper={paper} />
      </details>
      <Cites items={paper.evidence_links} entry={paper.id} />
      <div className="paperfoot">
        <PaperActions paper={paper} />
        <Link to={"/entries/" + paper.id}>
          阅读条目 <ExternalLink size={12} />
        </Link>
      </div>
    </article>
  );
}

export function PrefEditor() {
  const prefs = useLoad<Preferences>("/papers/preferences");
  return prefs?.value ? (
    <PrefForm key={JSON.stringify(prefs.value)} data={prefs.value} />
  ) : (
    <Loading error={prefs?.error} />
  );
}
function PrefForm({ data }: { data: Preferences }) {
  const [focus, set] = useState(data.focus_directions.join("，")),
    [teams, setTeams] = useState(data.target_teams.join("，")),
    [saved, save] = useState(false);
  const list = (s: string) =>
    s
      .split(/[,，、\n]/)
      .map((t) => t.trim())
      .filter(Boolean);
  return (
    <div className="panel formstack">
      <h2>
        <Network size={18} />
        关注方向与重点团队
      </h2>
      <Field label="关注方向（用逗号分隔）">
        <textarea
          rows={3}
          value={focus}
          onChange={(e) => {
            set(e.target.value);
            save(false);
          }}
        />
      </Field>
      <Field label="重点团队">
        <input
          value={teams}
          onChange={(e) => {
            setTeams(e.target.value);
            save(false);
          }}
        />
      </Field>
      <Action
        run={async () => {
          await write("/papers/preferences", "PUT", {
            focus_directions: list(focus),
            target_teams: list(teams),
          });
          save(true);
        }}
      >
        {saved ? "偏好已保存" : "保存偏好"}
      </Action>
    </div>
  );
}
export function PapersPage() {
  const [usage, setUsage] = useState<Usage | null>();
  const weekly = useLoad<Weekly>("/papers/weekly"),
    [modal, set] = useState(false),
    [previous, keepPrevious] = useState<Entry[]>([]),
    [warning, warn] = useState("");
  return (
    <>
      <Heading title="论文发现">
        <button onClick={() => set(true)}>
          <FilePlus2 size={15} />
          导入周报
        </button>
        <Action
          thinking="Codex 正在按偏好检索并精选本周论文…"
          className="primary"
          run={async () => {
            try {
              const r = await write<Weekly>("/papers/discover", "POST");
              setUsage(r.usage);
              warn(r.discovery_warning || "");
              keepPrevious(
                r.discovery_warning ? weekly?.value?.picks || [] : [],
              );
            } catch (e) {
              warn((e as Error).message);
            }
          }}
        >
          <RotateCw size={15} />
          刷新本周论文
        </Action>
      </Heading>
      <UsageChip usage={usage} />
      {warning && (
        <Notice>
          {warning}
          {previous.length > 0 && (
            <div>
              <strong>刷新前的精选</strong>
              <div className="chiplinks">
                {previous.map((p) => (
                  <Link key={p.id} to={"/entries/" + p.id}>
                    {p.title}
                  </Link>
                ))}
              </div>
            </div>
          )}
        </Notice>
      )}
      <div className="editorialgrid">
        <section>
          <div className="sectionline">
            <h2>本周精选</h2>
            <span className="monolabel">
              <CalendarDays size={13} />
              {weekly?.value?.week}
            </span>
          </div>
          {weekly?.value ? (
            weekly.value.picks.length ? (
              weekly.value.picks.map((p, i) => (
                <PaperStrip key={p.id} paper={p} feature={i === 0} />
              ))
            ) : (
              <p>本周暂无精选，可刷新检索或导入周报。</p>
            )
          ) : (
            <Loading error={weekly?.error} />
          )}
        </section>
        <aside>
          <PrefEditor />
        </aside>
      </div>
      {modal && <ImportModal digest close={() => set(false)} />}
    </>
  );
}
