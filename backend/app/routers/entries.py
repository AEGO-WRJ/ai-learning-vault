from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import ValidationError
from .. import schemas as s
from ..taxonomy import BRANCHES, topic_tree
from ..services import ai, skills, growth
from ..db import database, get, insert, many, update
from ..services import vault
from ..services.codex_client import project

router = APIRouter(prefix="/api")
DB = Depends(database, scope="function")


@router.get("/taxonomy")
def taxonomy(db=DB):
    return topic_tree(many(db, "SELECT id,title,entry_type,summary,tags_json,body_json FROM entries ORDER BY title,id"))


@router.post("/entries/synthesize")
def synthesize(payload: s.SynthesizeRequest, req: Request, db=DB):
    if payload.category_id not in BRANCHES or not (
        payload.source_ids or payload.raw_text.strip()
    ):
        raise HTTPException(422, "请选择有效专题，并选择资料或粘贴参考文本")
    for sid in set(payload.source_ids):
        source = get(db, "sources", sid)
        if not source["ai_authorized"]:
            raise HTTPException(403, f"请先为《{source['title']}》授权给 AI")
    shape = {
        "concept": ai.SynthesizedDraft,
        "paper": ai.PaperDraft,
        "project": ai.ProjectDraft,
    }[payload.entry_type]
    _, draft, usage = ai.ask_with_usage(
        req,
        db,
        "整理为可审校的中文图文专著。给出具体直觉、可复算的推导与适用条件；可用 Mermaid 流程图。未核实数字列入 honesty_notes，未报告项写未报告。没有可靠的关联 ID 时留空。不得虚构本人贡献或引用。",
        payload.model_dump(),
        shape,
        sources=payload.source_ids, feature="synthesize", ref_id=payload.category_id,
    )
    draft["body"]["category_id"] = payload.category_id
    return dict(draft, usage=usage)


@router.get("/entries")
def entries(type: s.EntryType | None = None, q: str = "", tag: str = "", db=DB):
    catalog = many(db, "SELECT * FROM entries ORDER BY updated_at DESC,rowid")
    items = catalog
    if q.strip():
        hits = vault.match(db, q.strip())
        ids = {h["object_id"] for h in hits}
        source_ids = {
            c["source_id"]
            for c in many(db, "SELECT id,source_id FROM source_chunks")
            if c["id"] in ids
        }
        linked = {
            e["entry_id"]
            for e in many(db, "SELECT entry_id,source_id FROM evidence_links")
            if e["source_id"] in source_ids
        }
        items = [
            i for i in items if i["id"] in ids | linked or i["source_id"] in source_ids
        ]
    filtered = [
        i
        for i in items
        if (not type or i["entry_type"] == type) and (not tag or tag in i["tags"])
    ]
    return vault.attach_relations(filtered, catalog)


@router.post("/entries", status_code=201)
def create(payload: s.Entry, db=DB):
    return skills.save_reviewed(db, payload) if payload.skill_id else skills.save_entry(db, payload)


@router.get("/entries/{key}")
def detail(key: str, db=DB):
    return vault.entry(db, key)


@router.patch("/entries/{key}")
def edit(key: str, payload: s.EntryEdit, db=DB):
    fields = payload.model_dump(exclude_unset=True)
    if any(v is None and k != "source_id" for k, v in fields.items()):
        raise HTTPException(422, "标题、摘要、标签和正文不能为 null")
    for name in ("body", "tags"):
        if name in fields:
            fields[name + "_json"] = fields.pop(name)
    update(db, "entries", key, **fields)
    db.execute("UPDATE entries SET updated_at=CURRENT_TIMESTAMP WHERE id=?", (key,))
    item = vault.entry(db, key)
    return dict(item, xp_awarded=growth.entry_edit(db, item, fields.get("body_json", {})))


@router.delete("/entries/{key}")
def delete(key: str, db=DB):
    get(db, "entries", key)
    db.execute("DELETE FROM entries WHERE id=?", (key,))
    return {"deleted": key}


@router.post("/entries/{key}/evidence")
def evidence(key: str, payload: s.Evidence, db=DB):
    get(db, "entries", key)
    chunk = vault.verify_anchor(
        db, payload.source_id, payload.locator_label, payload.quote_excerpt
    )
    return get(
        db,
        "evidence_links",
        insert(
            db, "evidence_links", entry_id=key, chunk_id=chunk, **payload.model_dump()
        ),
    )


@router.get("/entries/{key}/evidence")
def evidence_for_entry(key: str, db=DB):
    return vault.entry(db, key)["evidence_links"]


@router.get("/sources")
def sources(q: str = "", db=DB):
    items = many(
        db,
        """SELECT s.*, CASE WHEN s.kind='pdf' THEN printf('%d 页',MAX(c.page_num))
        ELSE printf('L1–L%d',MAX(c.line_end)) END AS locator_summary
        FROM sources s LEFT JOIN source_chunks c ON c.source_id=s.id GROUP BY s.id ORDER BY s.rowid""",
    )
    if q:
        ids = {h["object_id"] for h in vault.match(db, q) if h["kind"] == "chunk"}
        for item in items:
            item["matching_chunks"] = [
                c for c in vault.chunks(db, item["id"]) if c["id"] in ids
            ]
        items = [
            i
            for i in items
            if i["matching_chunks"] or q.casefold() in i["title"].casefold()
        ]
    return items


@router.post("/sources/import", status_code=201)
async def ingest(req: Request, db=DB):
    try:
        if "multipart/form-data" in req.headers.get("content-type", ""):
            async with req.form() as form:
                upload = form.get("file")
                if not hasattr(upload, "read"):
                    raise HTTPException(422, "请选择文件")
                options = s.SourceImport(
                    path=upload.filename or "note.md",
                    **{
                        k: form[k]
                        for k in ("title", "kind", "ai_authorized")
                        if k in form
                    },
                )
                data = await upload.read()
                origin = None
        else:
            options = s.SourceImport.model_validate(await req.json())
            path = Path(options.path)
            data = path.read_bytes()
            origin = str(path.resolve())
    except (OSError, ValueError, ValidationError) as exc:
        raise HTTPException(422, str(exc)) from exc
    result = vault.import_source(
        db,
        req.app.state.root,
        options.title or Path(options.path).name,
        data,
        options.kind,
        origin,
        options.ai_authorized,
        filename=options.path,
    )
    if options.ai_authorized:
        project(db, req.app.state.root)
    return result


@router.patch("/sources/{key}")
def authorize(key: str, payload: s.Authorization, req: Request, db=DB):
    result = update(db, "sources", key, ai_authorized=payload.ai_authorized)
    if not payload.ai_authorized:
        for table in ("qa_sessions", "interview_sessions"):
            db.execute(f"UPDATE {table} SET codex_thread_id=NULL")
    project(db, req.app.state.root)
    return result


@router.get("/sources/{key}/content")
def content(
    key: str,
    line_start: int = Query(1, ge=1),
    line_end: int | None = Query(None, ge=1),
    page_num: int | None = Query(None, ge=1),
    db=DB,
):
    get(db, "sources", key)
    if line_end and line_end < line_start:
        raise HTTPException(422, "行号范围无效")
    chunks = [
        c
        for c in vault.chunks(db, key)
        if (page_num is None or c["page_num"] == page_num)
        and c["line_end"] >= line_start
        and (line_end is None or c["line_start"] <= line_end)
    ]
    lines = []
    for c in chunks:
        lines.extend(
            c["content"].split("\n")[
                max(0, line_start - c["line_start"]) : None
                if line_end is None
                else line_end - c["line_start"] + 1
            ]
        )
    return {"source_id": key, "chunks": chunks, "content": "\n".join(lines)}
