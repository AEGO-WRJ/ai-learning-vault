import { useState } from "react";
import { Link } from "react-router-dom";
import {
  CalendarDays,
  BookMarked,
  FolderOpen,
  ChevronRight,
  CheckCircle2,
  Layers3,
  BookOpen,
  GitBranch,
} from "lucide-react";
import { useLoad } from "./api";
import {
  kinds,
  type Entry,
  type Kind,
  type Problem,
  type Weekly,
} from "./types";
import { PaperStrip } from "./PapersPage";
import { Loading, plainWiki } from "./ui";
function StudyProject({ item }: { item: Entry }) {
  const detail = useLoad<Entry>("/entries/" + item.id),
    qs = detail?.value?.open_questions || [];
  return (
    <article className="studyproject">
      <div className="row">
        <span className="fileicon">
          <FolderOpen size={20} />
        </span>
        <span className="subtlelabel">项目手记</span>
      </div>
      <h3>
        <Link to={"/entries/" + item.id}>{item.title}</Link>
      </h3>
      <p>{plainWiki(item.summary)}</p>
      {item.body.contribution_confirmed && (
        <span className="verified">
          <CheckCircle2 size={13} />
          本人贡献已确认
        </span>
      )}
      <div className="questionslinks">
        <strong>
          待学问题 <span>{qs.length}</span>
        </strong>
        {qs.map((q) => (
          <Link key={q.id} to={"/entries/" + item.id + "#question-" + q.id}>
            {q.question_text}
            <ChevronRight size={13} />
          </Link>
        ))}
      </div>
    </article>
  );
}
export function WikiHome() {
  const weekly = useLoad<Weekly>("/papers/weekly"),
    entries = useLoad<Entry[]>("/entries"),
    problems = useLoad<Problem[]>("/practice/problems"),
    [tab, set] = useState<Kind | "practice">("concept");
  return (
    <>
      <header className="homehead">
        <div>
          <h1>学习案头</h1>
          <p>具身智能、模型推理与系统优化</p>
        </div>
        <div className="weekstamp">
          <CalendarDays size={15} />
          {weekly?.value?.week || "本周"}
        </div>
      </header>
      <div className="editorialgrid">
        <section>
          <div className="sectionline">
            <h2>
              <BookMarked size={19} />
              本周论文精选
              {weekly?.value && (
                <small className="pick-count">
                  共 {weekly.value.picks.length} 篇
                </small>
              )}
            </h2>
            <Link to="/papers">
              论文发现 <ChevronRight size={14} />
            </Link>
          </div>
          {weekly?.value ? (
            weekly.value.picks.length ? (
              weekly.value.picks
                .slice(0, 3)
                .map((p, i) => <PaperStrip key={p.id} paper={p} feature={!i} />)
            ) : (
              <Link to="/papers">检索本周论文</Link>
            )
          ) : (
            <Loading error={weekly?.error} />
          )}
        </section>
        <aside>
          <div className="sectionline">
            <h2>
              <GitBranch size={18} />
              继续研习
            </h2>
          </div>
          {entries?.value
            ?.filter((e) => e.entry_type === "project")
            .slice(0, 3)
            .map((e) => (
              <StudyProject key={e.id} item={e} />
            ))}
          <div className="sectionline indexhead">
            <h2>
              <Layers3 size={17} />
              资料索引
            </h2>
            <Link to="/wiki">浏览七大专题</Link>
          </div>
          <div className="indextabs">
            {(["concept", "project", "paper", "practice"] as const).map((k) => (
              <button
                key={k}
                className={k === tab ? "on" : ""}
                onClick={() => set(k)}
              >
                {k === "practice" ? "练习" : kinds[k]}
              </button>
            ))}
          </div>
          <div className="indexlist">
            {(tab === "practice"
              ? problems?.value
              : entries?.value?.filter((e) => e.entry_type === tab)
            )?.map((e) => (
              <Link
                key={e.id}
                to={
                  tab === "practice"
                    ? "/practice?p=" + e.id
                    : "/entries/" + e.id
                }
              >
                <BookOpen size={14} />
                {e.title}
                <ChevronRight size={13} />
              </Link>
            ))}
          </div>
        </aside>
      </div>
    </>
  );
}
