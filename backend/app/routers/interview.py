from fastapi import APIRouter, Depends, HTTPException, Request
from .. import schemas as s
from ..db import database, get, insert, many, update
from ..services import ai, vault, growth

router = APIRouter(prefix="/api/interviews")
DB = Depends(database, scope="function")


def interview(db, key):
    item = get(db, "interview_sessions", key)
    item["turns"] = many(
        db, "SELECT * FROM interview_turns WHERE session_id=? ORDER BY rowid", (key,)
    )
    return item


@router.get("")
def sessions(db=DB):
    return many(db, "SELECT * FROM interview_sessions ORDER BY rowid DESC")


@router.get("/{key}")
def detail(key: str, db=DB):
    return interview(db, key)


@router.post("")
def start(payload: s.Interview, req: Request, db=DB):
    context = payload.model_dump()
    if payload.mode in ("project", "paper"):
        item = vault.entry(db, payload.entry_id, payload.mode)
        context["subject"] = (
            item["title"]
            if not item["source_id"]
            or get(db, "sources", item["source_id"])["ai_authorized"]
            else payload.mode
        )
    elif payload.mode == "practice":
        context["subject"] = get(db, "practice_problems", payload.problem_id)["title"]
    elif not payload.topic:
        raise HTTPException(422, "请输入面试主题")
    key = insert(db, "interview_sessions", **payload.model_dump())
    thread, next_turn, usage = ai.ask_with_usage(
        req, db, "作为面试官，就所选主题只提出一个开场问题。", context, ai.Next, feature="interview_start", ref_id=key
    )
    update(db,"interview_sessions",key,codex_thread_id=thread)
    insert(
        db,
        "interview_turns",
        session_id=key,
        usage_json=usage, question=next_turn["question"],
        followup_branch=next_turn["followup_branch"],
    )
    return interview(db, key)


@router.post("/{key}/respond")
def respond(key: str, payload: s.Respond, req: Request, db=DB):
    current = interview(db, key)
    if current["status"] != "active":
        raise HTTPException(409, "本场面试已结束")
    turn = current["turns"][-1]
    if payload.action == "answer" and not payload.answer.strip():
        raise HTTPException(422, "请输入回答")
    data = dict(mode=current["mode"], topic=current["topic"], **payload.model_dump())
    tid = current["codex_thread_id"]
    if tid:
        data["question"] = turn["question"]
    if payload.action == "finish":
        data["turns"] = (
            [
                {
                    "question": t["question"],
                    "turn_id": t["id"],
                    "answer": t["user_answer"],
                    "skipped": t["skipped"],
                }
                for t in current["turns"]
            ]
            if tid
            else []
        )
        tid, review, usage = ai.ask_with_usage(
            req,
            db,
            "结束面试，按对应 turn_id 复盘原回答与缺漏，列出重答题、可核对的资料与可修订的短版。关联练习只选题库已有 ID。",
            dict(
                data,
                practice_catalog=many(db, "SELECT id,title FROM practice_problems"),
            ),
            ai.Recap,
            tid, feature="interview_finish", ref_id=key,
        )
        update(db, "interview_sessions", key, status="finished", review_json=dict(review, usage=usage))
    elif payload.action == "hint":
        tid, hint, usage = ai.ask_with_usage(
            req, db, "仅给当前题的一条线索，不进入下一题。", data, ai.Answer, tid, feature='interview_hint', ref_id=key
        )
        update(
            db,
            "interview_turns",
            turn["id"],
            hint_used=True, usage_json={**(turn.get("usage") or {}), "hint_usage":usage,
                "hints":[*(turn.get("usage") or {}).get("hints", []), usage]},
            hint="\n\n".join(
                part for part in [turn["hint"], hint["content_md"]] if part
            ),
        )
    else:
        tid, follow, usage = ai.ask_with_usage(
            req,
            db,
            "根据具体回答选择一个分支追问；跳过时换一道题。只问一题。",
            data,
            ai.Next,
            tid, feature="interview_answer", ref_id=key,
        )
        update(
            db,
            "interview_turns",
            turn["id"],
            user_answer=payload.answer or None,
            skipped=payload.action == "skip",
            evaluation_json={
                k: follow[k]
                for k in ("content_md", "citations", "missing_evidence_notes")
            },
        )
        insert(
            db,
            "interview_turns",
            session_id=key,
            usage_json=usage, question=follow["question"],
            followup_branch=follow["followup_branch"],
        )
    update(db, "interview_sessions", key, codex_thread_id=tid)
    return dict(interview(db, key), usage=usage,
                xp_awarded=growth.finished_mock(db,key) if payload.action == "finish" else [])


@router.post("/{key}/apply-pitch")
def apply(key: str, payload: s.Pitch, db=DB):
    session = get(db, "interview_sessions", key)
    if session["status"] != "finished" or session["mode"] != "project":
        raise HTTPException(409, "请先完成项目面试")
    return vault.body_update(db, session["entry_id"], payload.model_dump())
