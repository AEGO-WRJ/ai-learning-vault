import json
import sqlite3
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, Request


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def row(raw):
    if raw is None:
        raise HTTPException(404, "记录不存在")
    return {
        k.removesuffix("_json"): json.loads(v)
        if k.endswith("_json") and v is not None
        else v
        for k, v in dict(raw).items()
    }


def many(db, sql, args=()):
    return [row(r) for r in db.execute(sql, args)]


def get(db, table, key):
    return row(db.execute(f"SELECT * FROM {table} WHERE id=?", (key,)).fetchone())


def values(fields):
    return [
        encode(v) if k.endswith("_json") and v is not None else v
        for k, v in fields.items()
    ]


def insert(db, table, **fields):
    fields.setdefault("id", uuid4().hex)
    db.execute(
        f"INSERT INTO {table} ({','.join(fields)}) VALUES ({','.join('?' for _ in fields)})",
        values(fields),
    )
    return fields["id"]


def update(db, table, key, **fields):
    if fields:
        db.execute(
            f"UPDATE {table} SET {','.join(k + '=?' for k in fields)} WHERE id=?",
            [*values(fields), key],
        )
    return get(db, table, key)


class VaultConnection(sqlite3.Connection):
    """Rollback imported file snapshots together with their SQLite rows."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.new_snapshots = []
        self.usage_receipts = []
        self.projection_changed = False

    def __exit__(self, exc_type, exc, tb):
        try:
            result = super().__exit__(exc_type, exc, tb)
            # A rejected draft still consumed tokens. Save its receipt after rollback.
            if exc_type is not None and self.usage_receipts:
                for receipt in self.usage_receipts:
                    insert(self, "ai_usage_events", **receipt)
                self.commit()
            return result
        except Exception:
            self.discard_snapshots()
            raise
        finally:
            if exc_type is not None:
                self.discard_snapshots()
            self.new_snapshots.clear()
            self.usage_receipts.clear()

    def discard_snapshots(self):
        for path in self.new_snapshots:
            path.unlink(missing_ok=True)


def connect(root):
    db = sqlite3.connect(
        Path(root) / "knowledge.db",
        timeout=30,
        check_same_thread=False,
        factory=VaultConnection,
    )
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    return db


def database(request: Request):
    db = connect(request.app.state.root)
    try:
        with db:
            if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
                db.execute("BEGIN IMMEDIATE")
            yield db
    except Exception:
        if db.projection_changed:
            from .services.codex_client import project

            project(db, request.app.state.root)
        raise
    finally:
        db.close()


def initialize(db):
    db.executescript("""
    PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS sources(id TEXT PRIMARY KEY,title TEXT NOT NULL,kind TEXT NOT NULL,origin_path TEXT,stored_path TEXT NOT NULL,ai_authorized INTEGER DEFAULT 0,metadata_json TEXT DEFAULT '{}',created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS source_chunks(id TEXT PRIMARY KEY,source_id TEXT NOT NULL REFERENCES sources ON DELETE CASCADE,locator_type TEXT,locator_label TEXT,line_start INTEGER,line_end INTEGER,page_num INTEGER,content TEXT,metadata_json TEXT DEFAULT '{}');
    CREATE TABLE IF NOT EXISTS entries(id TEXT PRIMARY KEY,entry_type TEXT NOT NULL,title TEXT NOT NULL,slug TEXT UNIQUE,summary TEXT DEFAULT '',tags_json TEXT DEFAULT '[]',body_json TEXT DEFAULT '{}',source_id TEXT REFERENCES sources,updated_at TEXT DEFAULT CURRENT_TIMESTAMP,created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(object_id UNINDEXED,kind UNINDEXED,text);
    CREATE TABLE IF NOT EXISTS evidence_links(id TEXT PRIMARY KEY,entry_id TEXT REFERENCES entries ON DELETE CASCADE,claim_text TEXT,source_id TEXT NOT NULL REFERENCES sources,chunk_id TEXT REFERENCES source_chunks,locator_label TEXT NOT NULL,quote_excerpt TEXT,evidence_status TEXT DEFAULT 'verified');
    CREATE TABLE IF NOT EXISTS learning_questions(id TEXT PRIMARY KEY,entry_id TEXT REFERENCES entries ON DELETE CASCADE,source_id TEXT REFERENCES sources,locator_label TEXT,question_text TEXT,status TEXT DEFAULT 'open',notes TEXT DEFAULT '',created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS xp_events(
        id TEXT PRIMARY KEY, dedupe_key TEXT UNIQUE NOT NULL, attribute TEXT NOT NULL,
        action TEXT NOT NULL, amount INTEGER NOT NULL, label TEXT NOT NULL, ref_type TEXT,
        ref_id TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS entry_mastery(
        entry_id TEXT PRIMARY KEY REFERENCES entries ON DELETE CASCADE, mastered_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS real_interviews(
        id TEXT PRIMARY KEY, company TEXT NOT NULL, role TEXT DEFAULT '', round_name TEXT DEFAULT '一面',
        interview_date TEXT NOT NULL, status TEXT DEFAULT 'in_progress', focus_branch TEXT DEFAULT '',
        summary_notes TEXT DEFAULT '', linked_entry_ids_json TEXT DEFAULT '[]',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS real_interview_questions(
        id TEXT PRIMARY KEY, interview_id TEXT NOT NULL REFERENCES real_interviews ON DELETE CASCADE,
        question_text TEXT NOT NULL, my_answer_summary TEXT DEFAULT '', stuck_point TEXT DEFAULT '',
        improvement_note TEXT DEFAULT '', status TEXT DEFAULT 'open', linked_entry_id TEXT REFERENCES entries ON DELETE SET NULL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS ai_usage_events(id TEXT PRIMARY KEY,feature TEXT NOT NULL,ref_id TEXT,model TEXT,reasoning_effort TEXT,input_tokens INTEGER DEFAULT 0,cached_input_tokens INTEGER DEFAULT 0,output_tokens INTEGER DEFAULT 0,reasoning_tokens INTEGER DEFAULT 0,total_tokens INTEGER DEFAULT 0,duration_ms INTEGER DEFAULT 0,created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS qa_sessions(id TEXT PRIMARY KEY,title TEXT,codex_thread_id TEXT,anchor_entry_id TEXT REFERENCES entries ON DELETE SET NULL,anchor_source_id TEXT REFERENCES sources,anchor_locator TEXT,anchor_quote TEXT,created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS qa_messages(id TEXT PRIMARY KEY,usage_json TEXT,session_id TEXT REFERENCES qa_sessions ON DELETE CASCADE,role TEXT,content_md TEXT,citations_json TEXT DEFAULT '[]',missing_evidence_notes_json TEXT DEFAULT '[]',created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS interview_sessions(id TEXT PRIMARY KEY,mode TEXT,entry_id TEXT REFERENCES entries ON DELETE SET NULL,problem_id TEXT REFERENCES practice_problems,topic TEXT,codex_thread_id TEXT,status TEXT DEFAULT 'active',review_json TEXT,created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS interview_turns(id TEXT PRIMARY KEY,usage_json TEXT,session_id TEXT REFERENCES interview_sessions ON DELETE CASCADE,question TEXT,user_answer TEXT,hint_used INTEGER DEFAULT 0,hint TEXT,skipped INTEGER DEFAULT 0,followup_branch TEXT,evaluation_json TEXT);
    CREATE TABLE IF NOT EXISTS practice_problems(id TEXT PRIMARY KEY,category TEXT,title TEXT,prompt_md TEXT,io_spec TEXT,examples_json TEXT,starter_code TEXT,hints_json TEXT,reference_code TEXT,test_suite_py TEXT,related_entry_ids_json TEXT);
    CREATE TABLE IF NOT EXISTS practice_submissions(id TEXT PRIMARY KEY,problem_id TEXT REFERENCES practice_problems,code TEXT,execution_result_json TEXT,ai_review_json TEXT,created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS paper_preferences(id TEXT PRIMARY KEY,focus_directions_json TEXT,target_teams_json TEXT);
    CREATE TABLE IF NOT EXISTS paper_runs(id TEXT PRIMARY KEY,week TEXT,candidates_json TEXT,picks_json TEXT,created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS app_settings(id TEXT PRIMARY KEY,codex_path TEXT,default_model TEXT,reasoning_effort TEXT,proxy_mode TEXT NOT NULL DEFAULT 'system',proxy_url TEXT);
    """)
    with db:
        db.execute("BEGIN IMMEDIATE")
        for table in ("qa_messages", "interview_turns"):
            if "usage_json" not in {r[1] for r in db.execute(f"PRAGMA table_info({table})")}:
                db.execute(f"ALTER TABLE {table} ADD COLUMN usage_json TEXT")
        if "title" not in {c[1] for c in db.execute("PRAGMA table_info(qa_sessions)")}:
            db.execute("ALTER TABLE qa_sessions ADD COLUMN title TEXT")
            db.execute("""UPDATE qa_sessions SET title=(SELECT substr(trim(content_md),1,28) FROM qa_messages
                          WHERE session_id=qa_sessions.id AND role='user' ORDER BY rowid LIMIT 1)""")
        columns = {c[1] for c in db.execute("PRAGMA table_info(app_settings)")}
        if "proxy_mode" not in columns:
            db.execute(
                "ALTER TABLE app_settings ADD COLUMN proxy_mode TEXT NOT NULL DEFAULT 'system'"
            )
        if "proxy_url" not in columns:
            db.execute("ALTER TABLE app_settings ADD COLUMN proxy_url TEXT")
    for table, kind, expr in [
        (
            "entries",
            "entry",
            "new.title||' '||new.summary||' '||new.body_json||' '||new.tags_json",
        ),
        ("source_chunks", "chunk", "new.locator_label||' '||new.content"),
    ]:
        add = f"INSERT INTO entries_fts VALUES(new.id,'{kind}',{expr});"
        remove = f"DELETE FROM entries_fts WHERE object_id=old.id AND kind='{kind}';"
        for event, operation in [
            ("INSERT", add),
            ("DELETE", remove),
            ("UPDATE", remove + add),
        ]:
            db.execute(
                f"CREATE TRIGGER IF NOT EXISTS idx_{table}_{event} AFTER {event} ON {table} BEGIN {operation} END"
            )
