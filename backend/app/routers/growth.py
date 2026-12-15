from fastapi import APIRouter, Depends, HTTPException

from .. import schemas as s
from ..db import database, get, insert, many, update
from ..services import growth
from ..taxonomy import BRANCH_SECTIONS

router = APIRouter(prefix="/api")
DB = Depends(database, scope="function")


@router.get("/growth")
def progress(db=DB):
    return growth.summary(db)


@router.post("/entries/{key}/mastery")
def mastery(key: str, payload: s.MasteryUpdate, db=DB):
    item = get(db, "entries", key)
    if item["entry_type"] not in ("concept", "paper"):
        raise HTTPException(422, "请选择概念或论文")
    events = []
    if payload.mastered:
        db.execute("INSERT OR IGNORE INTO entry_mastery(entry_id) VALUES(?)", (key,))
        events = growth.credit(db, "master_entry", key)
    else:
        db.execute("DELETE FROM entry_mastery WHERE entry_id=?", (key,))
    return dict(entry_id=key, mastered=payload.mastered, xp_awarded=events)


INTERVIEW_LIST = """SELECT i.*,
    (SELECT count(*) FROM real_interview_questions WHERE interview_id=i.id) AS question_count,
    (SELECT count(*) FROM real_interview_questions WHERE interview_id=i.id AND status='reviewed'
        AND trim(improvement_note)<>'') AS reviewed_count,
    (SELECT coalesce(sum(amount),0) FROM xp_events WHERE ref_type='real_interview' AND ref_id=i.id) AS xp_earned
    FROM real_interviews i"""


@router.get("/real-interviews")
def interviews(status: s.InterviewStatus | None = None, db=DB):
    return many(
        db,
        INTERVIEW_LIST
        + " WHERE (? IS NULL OR i.status=?) ORDER BY i.interview_date DESC,i.rowid DESC",
        (status, status),
    )


@router.get("/real-interviews/{key}")
def detail(key: str, db=DB):
    rows = many(db, INTERVIEW_LIST + " WHERE i.id=?", (key,))
    if not rows:
        raise HTTPException(404, "面试记录不存在")
    return dict(
        rows[0],
        questions=many(
            db,
            "SELECT * FROM real_interview_questions WHERE interview_id=? ORDER BY rowid",
            (key,),
        ),
    )


def metadata(db, payload):
    fields = payload.model_dump(mode="json", exclude_unset=True, exclude={"questions"})
    if fields.get("focus_branch") and fields["focus_branch"] not in {
        *BRANCH_SECTIONS,
        "practice",
    }:
        raise HTTPException(422, "未知的技术方向")
    if "linked_entry_ids" in fields:
        ids = list(dict.fromkeys(fields.pop("linked_entry_ids")))
        for key in ids:
            get(db, "entries", key)
        fields["linked_entry_ids_json"] = ids
    return fields


def milestone(db, key, status):
    return (
        growth.credit(db, "real_" + status, key)
        if status in ("passed", "offer")
        else []
    )


def question_result(db, item):
    if item["status"] == "reviewed" and not item["improvement_note"].strip():
        raise HTTPException(422, "标记已复盘前请写下改进后的回答")
    events = (
        growth.credit(db, "real_question", item["id"], parent=item["interview_id"])
        if item["status"] == "reviewed"
        else []
    )
    return dict(item, xp_awarded=events)


@router.post("/real-interviews/{key}/questions", status_code=201)
def add_question(key: str, payload: s.RealQuestionCreate, db=DB):
    get(db, "real_interviews", key)
    fields = payload.model_dump()
    if fields["linked_entry_id"]:
        get(db, "entries", fields["linked_entry_id"])
    qid = insert(db, "real_interview_questions", interview_id=key, **fields)
    return question_result(db, get(db, "real_interview_questions", qid))


@router.post("/real-interviews", status_code=201)
def create(payload: s.RealInterviewCreate, db=DB):
    fields = metadata(db, payload)
    fields.setdefault("interview_date", payload.interview_date.isoformat())
    key = insert(db, "real_interviews", **fields)
    events = growth.credit(db, "real_interview", key) + milestone(
        db, key, payload.status
    )
    for question in payload.questions:
        events.extend(add_question(key, question, db)["xp_awarded"])
    return dict(detail(key, db), xp_awarded=events)


def touch(db, table, key):
    db.execute(f"UPDATE {table} SET updated_at=CURRENT_TIMESTAMP WHERE id=?", (key,))


@router.patch("/real-interviews/{key}")
def edit(key: str, payload: s.RealInterviewUpdate, db=DB):
    fields = metadata(db, payload)
    update(db, "real_interviews", key, **fields)
    touch(db, "real_interviews", key)
    events = milestone(db, key, fields.get("status"))
    return dict(detail(key, db), xp_awarded=events)


def owned_question(db, key, qid):
    item = get(db, "real_interview_questions", qid)
    if item["interview_id"] != key:
        raise HTTPException(404, "此面试中没有这道真题")


@router.patch("/real-interviews/{key}/questions/{qid}")
def edit_question(key: str, qid: str, payload: s.RealQuestionUpdate, db=DB):
    owned_question(db, key, qid)
    fields = payload.model_dump(exclude_unset=True)
    if fields.get("linked_entry_id"):
        get(db, "entries", fields["linked_entry_id"])
    touch(db, "real_interview_questions", qid)
    return question_result(db, update(db, "real_interview_questions", qid, **fields))


@router.delete("/real-interviews/{key}/questions/{qid}")
def delete_question(key: str, qid: str, db=DB):
    owned_question(db, key, qid)
    db.execute("DELETE FROM real_interview_questions WHERE id=?", (qid,))
    return {"deleted": qid}


@router.delete("/real-interviews/{key}")
def delete(key: str, db=DB):
    get(db, "real_interviews", key)
    db.execute("DELETE FROM real_interviews WHERE id=?", (key,))
    return {"deleted": key}
