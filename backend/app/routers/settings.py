from fastapi import APIRouter, Depends, Request, HTTPException
from ..services.telemetry import usage_summary
from ..services.network import validate_proxy, detected_proxy
from ..schemas import Settings
from ..db import database, get, update
from ..services.codex_client import client

router = APIRouter(prefix="/api")
DB = Depends(database, scope="function")




@router.get("/usage")
def usage(db=DB):
    return usage_summary(db, get(db,"app_settings","default"))


@router.get("/settings")
def settings(db=DB):
    return {
        "detected_system_proxy": detected_proxy(),
        **get(db, "app_settings", "default"),
        **get(db, "paper_preferences", "default"),
    }


@router.put("/settings")
def edit(payload: Settings, db=DB):
    fields = payload.model_dump(exclude_unset=True)
    proposed = {**get(db, "app_settings", "default"), **fields}
    if proposed["proxy_mode"] == "custom" and not validate_proxy(proposed["proxy_url"]):
        raise HTTPException(422, "请输入可用的 HTTP 或 HTTPS 代理地址")
    prefs = {
        k + "_json": fields.pop(k)
        for k in ("focus_directions", "target_teams")
        if k in fields
    }
    update(db, "app_settings", "default", **fields)
    update(db, "paper_preferences", "default", **prefs)
    return settings(db)


@router.post("/settings/codex-check")
def health(req: Request, db=DB):
    return client(req, db).check_health()


@router.get("/health")
def overview(req: Request, db=DB):
    return {"status": "ok", "codex": health(req, db)}
