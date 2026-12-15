from fastapi import APIRouter, Depends, Request, HTTPException
from .. import schemas as s
from ..db import database, get, insert, many, update
from ..services import ai, practice, growth

router = APIRouter(prefix="/api/practice/problems")
DB = Depends(database, scope="function")


@router.get("")
def problems(category: str | None = None, db=DB):
    return many(
        db,
        "SELECT id,category,title,prompt_md,related_entry_ids_json FROM practice_problems WHERE (? IS NULL OR category=?)",
        (category, category),
    )


@router.get("/{key}")
def problem(key: str, db=DB):
    return get(db, "practice_problems", key)


@router.get("/{key}/submissions")
def history(key: str, db=DB):
    problem(key, db)
    return many(
        db,
        "SELECT * FROM practice_submissions WHERE problem_id=? ORDER BY rowid DESC",
        (key,),
    )


@router.post("/{key}/run")
def execute(key: str, payload: s.Submission, db=DB):
    result = practice.run(problem(key, db), payload.code)
    item = get(
        db,
        "practice_submissions",
        insert(
            db,
            "practice_submissions",
            problem_id=key,
            code=payload.code,
            execution_result_json=result,
        ),
    )

    return dict(item, xp_awarded=growth.passed_practice(db,key) if result.get("passed") is True else [])


@router.post("/{key}/review")
def review(key: str, payload: s.Review, req: Request, db=DB):
    p = problem(key, db)
    if payload.submission_id:
        prior = get(db, "practice_submissions", payload.submission_id)
        if prior["problem_id"] != key or prior["code"] != payload.code:
            raise HTTPException(409, "提交与待审阅代码不匹配")
    _, notes, usage = ai.ask_with_usage(
        req,
        db,
        "审阅提交的具体代码，指出复杂度、边界或数值问题，并提出一个追问。",
        {"problem": p["prompt_md"], "code": payload.code},
        ai.CodeReview,
        sources=[], feature="practice_review", ref_id=key,
    )
    notes['usage'] = usage
    awards = growth.credit(db, "practice_review", key)
    if payload.submission_id:
        item = update(
            db, "practice_submissions", payload.submission_id, ai_review_json=notes
        )
        return dict(item, xp_awarded=awards)
    item = get(
        db,
        "practice_submissions",
        insert(
            db,
            "practice_submissions",
            problem_id=key,
            code=payload.code,
            ai_review_json=notes,
        ),
    )
    return dict(item, xp_awarded=awards)
