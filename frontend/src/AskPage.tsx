import { UsageChip, AiThinking, formatTokens } from "./UsageUi";
import { useEffect, useRef, useState } from "react";
import { Link, useLocation, useSearchParams } from "react-router-dom";
import { Plus, Send, Quote, Trash2 } from "lucide-react";
import { enc, useLoad, write } from "./api";
import type { QA, Entry, Source, Answer } from "./types";
import {
  Action,
  Cite,
  Cites,
  Field,
  Heading,
  Honest,
  Loading,
  MD,
  Modal,
  Notice,
} from "./ui";
import { SkillCaptureModal } from "./SkillCaptureModal";
import { SkillLibrary, type SkillId } from "./SkillLibrary";

const starters = [
  "用通俗例子讲清 FlashMLA 和 FlashAttention-3 的区别",
  "DeepSeek-V3 为什么用无辅助损失负载均衡？",
  "Thor 六帧推理里具体省了哪次拷贝？",
];
const actions: [SkillId, string][] = [
  ["concept-monograph", "扩展为概念专著"],
  ["paper-deep-dive", "整理为论文精读"],
  ["knowledge-expand-update", "扩充已有词条"],
];
export function AskPage() {
  const [params, setParams] = useSearchParams();
  const sessions = useLoad<QA[]>("/qa/sessions"),
    entries = useLoad<Entry[]>("/entries"),
    sources = useLoad<Source[]>("/sources");
  const id = params.get("s") || "";
  const [blank, reset] = useState(0),
    [deleting, remove] = useState<QA>();
  const name = (s: QA) =>
    s.title ||
    entries?.value?.find((e) => e.id === s.anchor_entry_id)?.title ||
    sources?.value?.find((e) => e.id === s.anchor_source_id)?.title ||
    "新对话";
  function start() {
    setParams({});
    reset((n) => n + 1);
  }
  return (
    <>
      <Heading title="我来问">
        <button onClick={start}>
          <Plus size={15} />
          新对话
        </button>
      </Heading>
      <div className="workbench qa">
        <aside className="history">
          <h3>对话记录</h3>
          {!sessions?.value ? (
            <Loading error={sessions?.error} />
          ) : (
            !sessions.value.length && (
              <p className="history-hint">暂无对话记录</p>
            )
          )}
          {sessions?.value?.map((s) => (
            <div className="session-row" key={s.id}>
              <button
                className={s.id === id ? "active" : ""}
                onClick={() => setParams({ s: s.id })}
              >
                <span>{name(s)}</span>
                <small>
                  {s.message_count} 条消息　{s.created_at.slice(5, 10)}
                </small>
              </button>
              <button
                className="session-delete"
                aria-label={"删除对话 " + name(s)}
                onClick={() => remove(s)}
              >
                <Trash2 size={14} />
              </button>
            </div>
          ))}
        </aside>
        <Conversation
          key={id || "blank" + blank}
          id={id}
          entries={entries?.value || []}
          sources={sources?.value || []}
          selectSession={(s) =>
            setParams({ s }, { replace: true, state: null })
          }
        />
      </div>
      {deleting && (
        <Modal title="删除这段对话？" close={() => remove(undefined)}>
          <p>
            将删除《{name(deleting)}》的聊天记录。已收录的词条和问答仍可阅读。
          </p>
          <div className="row">
            <button onClick={() => remove(undefined)}>取消</button>
            <Action
              run={async () => {
                await write("/qa/sessions/" + enc(deleting.id), "DELETE");
                if (id === deleting.id) start();
                remove(undefined);
              }}
            >
              删除对话
            </Action>
          </div>
        </Modal>
      )}
    </>
  );
}

function Conversation({
  id,
  entries,
  sources,
  selectSession,
}: {
  id: string;
  entries: Entry[];
  sources: Source[];
  selectSession: (id: string) => void;
}) {
  const data = useLoad<QA>(id ? "/qa/sessions/" + enc(id) : null),
    session = data?.value;
  const location = useLocation();
  const [text, type] = useState<string>(location.state?.draft || ""),
    [pending, sendState] = useState("");
  const [anchor, anchorTo] = useState(""),
    [error, fail] = useState("");
  const [saving, save] = useState<QA["messages"][number]>();
  const [capture, setCapture] = useState<{
    skill: SkillId;
    messages: QA["messages"];
    whole: boolean;
  }>();
  const composer = useRef<HTMLTextAreaElement>(null),
    stream = useRef<HTMLDivElement>(null);
  const active = useRef(true),
    creating = useRef(""),
    lock = useRef(false);
  const thread = session?.messages || [];
  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
    };
  }, []);
  useEffect(() => {
    if (stream.current) stream.current.scrollTop = stream.current.scrollHeight;
  }, [thread.length, pending]);
  const entry = entries.find(
    (e) => e.id === (session?.anchor_entry_id || anchor),
  );
  const source = sources.find((s) => s.id === session?.anchor_source_id);
  const latest = [...thread].reverse().find((m) => m.role === "assistant");
  async function send() {
    const question = text.trim();
    if (!question || lock.current) return;
    lock.current = true;
    sendState(question);
    fail("");
    try {
      if (!id && !creating.current) {
        const created = await write<QA>(
          "/qa/sessions",
          "POST",
          anchor ? { anchor_entry_id: anchor } : {},
        );
        creating.current = created.id;
      }
      const key = id || creating.current;
      await write("/qa/sessions/" + enc(key) + "/messages", "POST", {
        content_md: question,
      });
      if (!active.current) return;
      type("");
      if (!id) selectSession(key);
    } catch (e) {
      if (active.current) fail((e as Error).message);
    } finally {
      lock.current = false;
      if (active.current) sendState("");
    }
  }
  function openTurn(skill: SkillId, at: number) {
    const previous = thread[at - 1];
    setCapture({
      skill,
      messages:
        previous?.role === "user" ? [previous, thread[at]] : [thread[at]],
      whole: false,
    });
  }
  if (id && !session) return <Loading error={data?.error} />;
  return (
    <>
      <section
        className="conversation chat-desk"
        aria-label="自由对话与 Skill 收录"
      >
        <div className="chat-stream" ref={stream} aria-live="polite">
          {!thread.length && !pending && (
            <div className="chat-start">
              <h2>{entry?.title || source?.title || "今天想弄清什么？"}</h2>
              <p>提问、追问，再把值得保留的回答收进知识库。</p>
              {!id && (
                <div className="starter-prompts">
                  {starters.map((label, i) => (
                    <button
                      key={label}
                      onClick={() => {
                        type(label);
                        anchorTo(
                          i === 2 && entries.some((e) => e.id === "thor")
                            ? "thor"
                            : "",
                        );
                        composer.current?.focus();
                      }}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
          {!!thread.length && (
            <h2>
              {session?.title || entry?.title || source?.title || "新对话"}
            </h2>
          )}
          {thread.map((m, i) => (
            <article key={m.id} className={"message " + m.role}>
              <div className="speaker">
                {m.role === "assistant" ? "Codex" : "我的提问"}
              </div>
              <MD>{m.content_md}</MD>
              {m.role === "assistant" && (
                <>
                  <Cites items={m.citations} entry={entry?.id} />
                  <Honest notes={m.missing_evidence_notes} />
                  <UsageChip usage={m.usage} />
                  <div className="turn-actions">
                    {actions.map(([skill, label]) => (
                      <button key={skill} onClick={() => openTurn(skill, i)}>
                        {label}
                      </button>
                    ))}
                    <button onClick={() => save(m)}>存回原问答</button>
                  </div>
                </>
              )}
            </article>
          ))}
          {pending && (
            <>
              <article className="message user">
                <div className="speaker">我的提问</div>
                <MD>{pending}</MD>
              </article>
              <AiThinking label="Codex 正在思考并作答…" />
            </>
          )}
        </div>
        {error && (
          <Notice error>
            {error} <Link to="/settings">检查 Codex 设置</Link>
          </Notice>
        )}
        <div className="composer">
          <textarea
            ref={composer}
            aria-label="提问"
            placeholder="输入问题或继续追问…"
            readOnly={!!pending}
            value={pending ? "" : text}
            onChange={(e) => type(e.target.value)}
            onKeyDown={(e) => {
              if (
                e.ctrlKey &&
                e.key === "Enter" &&
                !e.nativeEvent.isComposing
              ) {
                e.preventDefault();
                void send();
              }
            }}
          />
          <div className="row">
            <small>Ctrl + Enter</small>
            <button
              className="primary"
              disabled={!!pending || !text.trim()}
              onClick={() => void send()}
            >
              <Send size={14} />
              发送
            </button>
          </div>
        </div>
      </section>
      <aside className="context chat-context">
        <h3>
          <Quote size={16} /> 本轮上下文
        </h3>
        {!!thread.length && (
          <small>
            会话已报告用量 {formatTokens(session?.session_tokens)} tok
          </small>
        )}
        {entry && <Link to={"/entries/" + enc(entry.id)}>{entry.title}</Link>}
        {source && (
          <Cite
            c={{
              source_id: source.id,
              locator_label: session?.anchor_locator || "",
              quote_excerpt: session?.anchor_quote || "",
            }}
            entry={entry?.id}
          />
        )}
        {!source && session?.anchor_locator && (
          <span className="badge">{session.anchor_locator}</span>
        )}
        {session?.anchor_quote && (
          <blockquote>{session.anchor_quote}</blockquote>
        )}
        {!entry && !source && (
          <p className="secondary">自由提问 · 通用技术知识</p>
        )}
        {entry?.entry_type === "project" || source ? (
          <p className="secondary">依据已授权的本地材料作答</p>
        ) : null}
        {latest && (
          <>
            <h3>回答引用</h3>
            {latest.citations.length ? (
              <Cites items={latest.citations} entry={entry?.id} />
            ) : (
              <p className="muted">本轮未引用本地资料</p>
            )}
          </>
        )}
        <SkillLibrary
          capture={
            latest
              ? (skill) => setCapture({ skill, messages: thread, whole: true })
              : undefined
          }
        />
      </aside>
      {capture && (
        <SkillCaptureModal
          close={() => setCapture(undefined)}
          initialSkill={capture.skill}
          initialTarget={entry?.id}
          sessionId={id}
          messages={capture.messages}
          wholeConversation={capture.whole}
        />
      )}
      {saving && (
        <Save
          id={id}
          msg={saving}
          entries={entries}
          initial={entry?.id}
          close={() => save(undefined)}
        />
      )}
    </>
  );
}
function Save({
  id,
  msg,
  entries,
  initial,
  close,
}: {
  id: string;
  msg: Answer & { id: string };
  entries: Entry[];
  initial?: string;
  close: () => void;
}) {
  const [target, set] = useState(initial || entries[0]?.id || ""),
    [text, edit] = useState(msg.content_md);
  return (
    <Modal title="编辑并存回词条" close={close}>
      <div className="formstack">
        <Field label="目标词条">
          <select value={target} onChange={(e) => set(e.target.value)}>
            {entries.map((e) => (
              <option key={e.id} value={e.id}>
                {e.title}
              </option>
            ))}
          </select>
        </Field>
        <Field label="回答正文">
          <textarea
            rows={8}
            value={text}
            onChange={(e) => edit(e.target.value)}
          />
        </Field>
        <Action
          className="primary"
          disabled={!target || !text.trim()}
          run={async () => {
            await write("/qa/sessions/" + id + "/save-to-entry", "POST", {
              entry_id: target,
              message_id: msg.id,
              content_md: text,
            });
            close();
          }}
        >
          存回词条
        </Action>
      </div>
    </Modal>
  );
}
