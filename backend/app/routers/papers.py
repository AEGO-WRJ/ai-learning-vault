from fastapi import APIRouter, Depends, Request, HTTPException
from .. import schemas as s
from ..db import database, get, insert, many, update
from ..services import vault, papers, ai
from ..services.codex_client import project
from ..seed import DEFAULT_FOCUS, week

router = APIRouter(prefix="/api/papers")
DB = Depends(database, scope="function")


@router.get("/weekly")
def weekly(db=DB):
    rows = many(db, "SELECT * FROM paper_runs ORDER BY rowid DESC LIMIT 1")
    if not rows:
        return dict(week=week(), picks=[], run_id=None)
    run = rows[0]
    valid = {
        r[0] for r in db.execute("SELECT id FROM entries WHERE entry_type='paper'")
    }
    return dict(
        week=run["week"],
        picks=[vault.entry(db, k) for k in run["picks"] if k in valid],
        run_id=run["id"],
    )


@router.get("/preferences")
def preferences(db=DB):
    return get(db, "paper_preferences", "default")


@router.put("/preferences")
@router.post("/preferences")
def set_preferences(payload: s.Preferences, db=DB):
    return update(
        db,
        "paper_preferences",
        "default",
        focus_directions_json=payload.focus_directions,
        target_teams_json=payload.target_teams,
    )


@router.delete("/preferences")
def reset_preferences(db=DB):
    return set_preferences(s.Preferences(focus_directions=DEFAULT_FOCUS), db)


@router.post("/import-digest")
def digest(payload: s.Digest, req: Request, db=DB):
    source = vault.import_source(
        db,
        req.app.state.root,
        payload.title,
        payload.content.encode(),
        "digest",
        authorized=payload.ai_authorized,
    )
    if payload.ai_authorized:
        project(db, req.app.state.root)
    return {
        "source": source,
        "candidates": papers.digest_candidates(
            payload.title, payload.content, source["id"]
        ),
    }


@router.post("/discover")
def discover(req: Request, db=DB):
    prefs = preferences(db)
    warning = None
    try:
        config = get(db, "app_settings", "default")
        candidates = req.app.state.fetch_papers(
            dict(prefs, proxy_mode=config["proxy_mode"], proxy_url=config["proxy_url"])
        )
    except HTTPException as exc:
        candidates = []
        warning = exc
    for src in many(
        db, "SELECT * FROM sources WHERE kind='digest' AND ai_authorized=1"
    ):
        text = "\n".join(c["content"] for c in vault.chunks(db, src["id"]))
        candidates += papers.digest_candidates(src["title"], text, src["id"])
    pool = papers.merge(candidates)
    if not pool and warning:
        raise warning
    existing = many(db, "SELECT * FROM entries WHERE entry_type='paper'")
    history = [
        dict(title=p["title"], **event)
        for p in existing
        for event in p["body"].get("feedback_history", [])
    ]
    usage = None
    picks = []
    if pool:
        _, selection, usage = ai.ask_with_usage(
            req,
            db,
            "按关注方向与历史反馈，结合实验支撑、可读实现及方向外重要性精选至多三篇。只返回候选 ID。",
            dict(preferences=prefs, feedback=history, candidates=list(pool.values())),
            papers.Selection,
            sources=[], feature="paper_discover", ref_id=week(),
        )
        for pick in selection["picks"]:
            key = pick["candidate_id"]
            if key not in pool or key in picks:
                continue
            candidate = pool[key]
            item = next(
                (
                    p
                    for p in existing
                    if p["body"].get("candidate_id", p["body"].get("arxiv_id")) == key
                    or p["title"].casefold() == candidate["title"].casefold()
                ),
                None,
            )
            fields = dict(
                why_worth_reading=pick["why_worth_reading"],
                where_to_start=pick["where_to_start"],
                channels=candidate["channels"],
            )
            if item:
                fields["channels"] = list(
                    dict.fromkeys(item["body"].get("channels", []) + fields["channels"])
                )
                vault.body_update(db, item["id"], fields)
                entry_id = item["id"]
            else:
                abstract = candidate["abstract"] or "周报仅提供论文链接，尚未取得摘要。"
                sid = vault.import_source(
                    db,
                    req.app.state.root,
                    candidate["title"],
                    abstract.encode(),
                    "arxiv",
                    candidate["url"],
                )["id"]
                body = dict(
                    authors=candidate["authors"],
                    venue_or_date=candidate["date"],
                    url=candidate["url"],
                    candidate_id=key,
                    arxiv_id=None if key.startswith("digest-") else key,
                    coverage_scope="abstract_only",
                    hardware="未报告",
                    baseline="未报告",
                    metric_scope="未报告",
                    ablations_md="未报告",
                    what_verified=abstract,
                    method_md="详见摘要",
                    open_checks=["核对全文实验"],
                    applicable_conditions="未报告",
                    user_judgment="",
                    feedback=None,
                    feedback_reason="",
                    bookmarked=False,
                    **fields,
                )
                entry_id = vault.create_entry(
                    db,
                    entry_type="paper",
                    title=candidate["title"],
                    source_id=sid,
                    summary=abstract,
                    body=body,
                )["id"]
                c = vault.chunks(db, sid)[0]
                insert(
                    db,
                    "evidence_links",
                    entry_id=entry_id,
                    source_id=sid,
                    chunk_id=c["id"],
                    locator_label=c["locator_label"],
                    quote_excerpt=c["content"][:180],
                    claim_text="摘要范围内的作者陈述",
                    evidence_status="partial",
                )
                existing.append(get(db, "entries", entry_id))
            if entry_id not in picks:
                picks.append(entry_id)
            if len(picks) == 3:
                break
    insert(
        db,
        "paper_runs",
        week=week(),
        picks_json=picks,
        candidates_json=list(pool.values()),
    )
    return dict(weekly(db), usage=usage, discovery_warning=warning.detail if warning else None)


@router.post("/{key}/feedback")
def feedback(key: str, payload: s.Feedback, db=DB):
    paper = vault.entry(db, key, "paper")
    fields = payload.model_dump(exclude_unset=True)
    if "reason" in fields:
        fields["feedback_reason"] = fields.pop("reason")
    if "feedback" in fields or "feedback_reason" in fields:
        fields["feedback_history"] = [
            *paper["body"].get("feedback_history", []),
            dict(
                feedback=fields.get("feedback", paper["body"].get("feedback")),
                reason=fields.get(
                    "feedback_reason", paper["body"].get("feedback_reason", "")
                ),
            ),
        ]
    return vault.body_update(db, key, fields)
