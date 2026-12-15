from fastapi import APIRouter, Depends, Request

from .. import schemas
from ..db import database
from ..services import skills

router = APIRouter(prefix="/api")
DB = Depends(database, scope="function")


@router.get("/skills")
def list_skills():
    return [skills.definition(key) for key in skills.SKILL_IDS]


@router.post("/skills/{skill_id}/run")
def run_skill(skill_id: str, payload: schemas.SkillRunRequest, req: Request, db=DB):
    return skills.run(db, req, skill_id, payload)


@router.post("/entries/{key}/merge-expansion")
def merge_expansion(key: str, payload: schemas.ReviewedExpansion, db=DB):
    return skills.merge(db, key, payload)
