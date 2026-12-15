from fastapi import APIRouter, Depends, Request
from .. import schemas as s
from ..db import database, get, insert, many, update
from ..services import ai, vault, growth

router = APIRouter(prefix="/api")
DB = Depends(database, scope="function")


@router.post("/projects/{key}/generate-card")
def card(key: str, req: Request, db=DB):
    item = vault.entry(db, key, "project")
    sources = {item["source_id"], *(e["source_id"] for e in item["evidence_links"])}
    _, card, usage = ai.ask_with_usage(
        req,
        db,
        "根据授权材料生成待确认项目卡。所有结果与决策须给出证据。",
        {"entry_id": key},
        ai.Card,
        sources=sources, feature="project_card", ref_id=key,
    )
    for claim in card["results"] + card["key_decisions"]:
        for citation in claim["citations"]:
            chunk = vault.verify_anchor(
                db,
                citation["source_id"],
                citation["locator_label"],
                citation["quote_excerpt"],
            )
            if not db.execute(
                "SELECT 1 FROM evidence_links WHERE entry_id=? AND chunk_id=? AND claim_text=?",
                (key, chunk, claim["claim_text"]),
            ).fetchone():
                insert(
                    db,
                    "evidence_links",
                    entry_id=key,
                    chunk_id=chunk,
                    claim_text=claim["claim_text"],
                    **citation,
                )
    if item["body"].get("contribution_confirmed"):
        card["personal_contribution"] = item["body"]["personal_contribution"]
    else:
        card["contribution_confirmed"] = False
    return dict(vault.body_update(db, key, card), usage=usage)


@router.patch("/projects/{key}/contribution")
def contribution(key: str, payload: s.Contribution, db=DB):
    vault.entry(db, key, "project")
    fields = payload.model_dump()
    item = vault.body_update(db, key, fields)
    return dict(item, xp_awarded=growth.entry_edit(db, item, fields))


@router.get("/projects/{key}/questions")
def questions(key: str, db=DB):
    vault.entry(db, key, "project")
    return many(
        db, "SELECT * FROM learning_questions WHERE entry_id=? ORDER BY rowid", (key,)
    )


@router.post("/projects/{key}/questions")
def add_question(key: str, payload: s.Question, db=DB):
    vault.entry(db, key, "project")
    if payload.locator_label:
        vault.verify_anchor(db, payload.source_id, payload.locator_label, None)
    return get(
        db,
        "learning_questions",
        insert(db, "learning_questions", entry_id=key, **payload.model_dump()),
    )


@router.patch("/projects/questions/{qid}")
def edit_question(qid: str, payload: s.QuestionEdit, db=DB):
    return update(
        db, "learning_questions", qid, **payload.model_dump(exclude_none=True)
    )


@router.delete("/projects/questions/{qid}")
def remove_question(qid: str, db=DB):
    get(db, "learning_questions", qid)
    db.execute("DELETE FROM learning_questions WHERE id=?", (qid,))
    return {"deleted": qid}
