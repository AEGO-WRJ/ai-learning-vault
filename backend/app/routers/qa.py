from fastapi import APIRouter, Depends, HTTPException, Request
from .. import schemas as s
from ..db import database, get, insert, many, update
from ..services import ai, vault, growth

router = APIRouter(prefix="/api")
DB = Depends(database, scope="function")


def session(db, key):
    result = get(db, "qa_sessions", key)
    result["messages"] = many(
        db, "SELECT * FROM qa_messages WHERE session_id=? ORDER BY rowid", (key,)
    )
    counts = [(m.get('usage') or {}).get('total_tokens') for m in result['messages'] if m['role'] == 'assistant']
    result['session_tokens'] = result['total_tokens'] = (sum(n for n in counts if n is not None)
                                                       if not counts or any(n is not None for n in counts) else None)
    return result


@router.get("/qa/sessions")
def sessions(db=DB):
    return many(db, """SELECT s.*, (SELECT count(*) FROM qa_messages m WHERE m.session_id=s.id) AS message_count
                       FROM qa_sessions s ORDER BY s.rowid DESC""")


@router.post("/qa/sessions")
def start(payload: s.Anchor, db=DB):
    if payload.anchor_quote and not (
        payload.anchor_source_id or payload.anchor_entry_id
    ):
        raise HTTPException(422, "选段需要关联来源")
    if payload.anchor_locator and payload.anchor_source_id:
        vault.verify_anchor(
            db, payload.anchor_source_id, payload.anchor_locator, payload.anchor_quote
        )
    return session(db, insert(db, "qa_sessions", **payload.model_dump()))


@router.get("/qa/sessions/{key}")
def conversation(key: str, db=DB):
    return session(db, key)


@router.delete("/qa/sessions/{key}")
def delete_session(key: str, db=DB):
    get(db, "qa_sessions", key)
    db.execute("DELETE FROM qa_sessions WHERE id=?", (key,))
    return {"deleted": key}


@router.post("/qa/sessions/{key}/messages")
def send(key: str, payload: s.Message, req: Request, db=DB):
    current = get(db, "qa_sessions", key)
    sid = current["anchor_source_id"]
    data = {"question": payload.content_md}
    general = not sid
    if not payload.content_md.strip():
        raise HTTPException(422, "请填写问题")
    if sid and get(db, "sources", sid)["ai_authorized"]:
        data.update(
            source_id=sid,
            locator=current["anchor_locator"],
            quote=current["anchor_quote"],
        )
    if current["anchor_entry_id"]:
        data["entry_id"] = current["anchor_entry_id"]
        item = vault.entry(db, current["anchor_entry_id"])
        general = general and item["entry_type"] != "project"
        if (
            not item["source_id"]
            or get(db, "sources", item["source_id"])["ai_authorized"]
        ):
            data["entry_title"] = item["title"]
            if not sid and current["anchor_quote"]:
                data["entry_quote"] = current["anchor_quote"]
        data["linked_source_ids"] = [
            e["source_id"]
            for e in item["evidence_links"]
            if get(db, "sources", e["source_id"])["ai_authorized"]
        ]
    tid, response, usage = ai.ask_with_usage(
        req,
        db,
        "清楚回答当前问题，必要时给出推导或示例；保留真实的证据与测量局限。",
        data,
        ai.Answer,
        current["codex_thread_id"],
        allow_general_knowledge=general, feature="qa", ref_id=key,
    )
    insert(
        db, "qa_messages", session_id=key, role="user", content_md=payload.content_md
    )
    update(db, "qa_sessions", key, codex_thread_id=tid,
           title=current["title"] or " ".join(payload.content_md.split())[:28])
    mid = insert(
        db,
        "qa_messages",
        session_id=key,
        role="assistant", usage_json=usage,
        content_md=response["content_md"],
        citations_json=response["citations"],
        missing_evidence_notes_json=response["missing_evidence_notes"],
    )
    return get(db, "qa_messages", mid)


@router.post("/qa/sessions/{key}/save-to-entry")
def save(key: str, payload: s.Save, db=DB):
    msg = get(db, "qa_messages", payload.message_id)
    if msg["session_id"] != key or msg["role"] != "assistant":
        raise HTTPException(422, "请指定本会话的一轮回答")
    original = db.execute(
        """SELECT content_md FROM qa_messages WHERE session_id=? AND role='user' AND rowid <
         (SELECT rowid FROM qa_messages WHERE id=?) ORDER BY rowid DESC LIMIT 1""",
        (key, payload.message_id),
    ).fetchone()
    saved = get(db, "entries", payload.entry_id)["body"].get("saved_qa", [])
    item = vault.body_update(
        db,
        payload.entry_id,
        {
            "saved_qa": [
                *saved,
                dict(msg, question=original[0], content_md=payload.content_md),
            ]
        },
    )
    return dict(item, xp_awarded=growth.credit(db, "qa_save", payload.entry_id, suffix=msg["id"]))
