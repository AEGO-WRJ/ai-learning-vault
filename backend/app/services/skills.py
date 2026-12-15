"""Built-in editorial methods, evidence boundaries and additive capture."""
import re
from pathlib import Path

from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError

from .. import schemas as s
from ..db import get, insert, many, update
from ..taxonomy import category, topic_tree
from . import ai, vault
from .growth import credit

DIRECTORY = Path(__file__).resolve().parents[1] / "skills"
SKILL_IDS = ("concept-monograph", "paper-deep-dive", "knowledge-expand-update")
RELATED = ("related_entry_ids", "related_paper_ids", "related_practice_ids")
WIKI = re.compile(r"\[\[([^\]|\n]+)(?:\|([^\]\n]*))?\]\]")


class ClassifiedConcept(ai.ConceptBody):
    subtopic_id: str


class ClassifiedPaper(ai.PaperBody):
    subtopic_id: str


class ConceptDraft(ai.SynthesizedDraft):
    body: ClassifiedConcept


class PaperDraft(ai.PaperDraft):
    body: ClassifiedPaper


class ExpansionDraft(ai.Output):
    patch: s.ExpansionPatch
    citations: list[ai.Citation]
    honesty_notes: list[str]


def definition(key):
    if key not in SKILL_IDS:
        raise HTTPException(404, "没有这个内置 Skill")
    _, header, prompt = (DIRECTORY / f"{key}.md").read_text(encoding="utf8").split("---\n", 2)
    fields = dict(line.split(": ", 1) for line in header.strip().splitlines())
    return {**fields, "description": fields["tagline"], "prompt_md": prompt.strip()}


def authorized(db, sid):
    source = get(db, "sources", sid)
    if not source["ai_authorized"]:
        raise HTTPException(403, f"请先为《{source['title']}》授权给 AI")
    return source


def transcript(db, payload):
    if not payload.session_id:
        if payload.message_ids:
            raise HTTPException(422, "选择消息时需要会话 ID")
        return []
    session = get(db, "qa_sessions", payload.session_id)
    rows = many(db, "SELECT * FROM qa_messages WHERE session_id=? ORDER BY rowid", (session["id"],))
    if payload.message_ids:
        selected = set(payload.message_ids)
        rows = [m for m in rows if m["id"] in selected]
        if len(rows) != len(selected):
            raise HTTPException(422, "选中的消息不属于本会话")
    else:
        end = max((i+1 for i, msg in enumerate(rows) if msg["role"] == "assistant"), default=0)
        rows = rows[:end]
    if not rows:
        raise HTTPException(422, "所选对话还没有可整理的内容")
    if session["anchor_source_id"]:
        authorized(db, session["anchor_source_id"])
    for msg in rows:
        for citation in msg["citations"]:
            authorized(db, citation["source_id"])
    return [{k: m[k] for k in ("id", "role", "content_md", "citations", "missing_evidence_notes")} for m in rows]


def index(db):
    entries = many(db, """SELECT id,title,entry_type,tags_json,
                       json_extract(body_json,'$.category_id') AS category_id,
                       json_extract(body_json,'$.subtopic_id') AS subtopic_id FROM entries ORDER BY title,id""")
    for e in entries:
        e["category_id"] = category({**e, "body": {"category_id": e["category_id"]}})
        e.pop("tags")
    return entries


def relations(db, entries):
    all_ids = {e["id"] for e in entries}
    papers = {e["id"] for e in entries if e["entry_type"] == "paper"}
    practices = {r[0] for r in db.execute("SELECT id FROM practice_problems")}
    return dict(related_entry_ids=all_ids, related_paper_ids=papers, related_practice_ids=practices)


def clean(value, ids):
    if isinstance(value, str):
        return WIKI.sub(lambda m: m[0] if m[1] in ids else (m[2] or m[1]), value)
    if isinstance(value, list):
        return [clean(v, ids) for v in value]
    if isinstance(value, dict):
        return {k: clean(v, ids) for k, v in value.items()}
    return value


def clean_fields(fields, valid, prefix=""):
    result = clean(fields, valid["related_entry_ids"])
    for name in RELATED:
        key = prefix + name
        if key in result:
            result[key] = list(dict.fromkeys(i for i in result[key] if i in valid[name]))
    return result


def save_entry(db, payload):
    item = vault.create_entry(db, **payload.model_dump(exclude={"citations", "skill_id"}))
    save_citations(db, item["id"], payload.citations)
    return vault.entry(db, item["id"])


def save_citations(db, key, citations):
    for cite in citations:
        chunk = vault.verify_anchor(db, cite.source_id, cite.locator_label, cite.quote_excerpt)
        exists = db.execute("""SELECT 1 FROM evidence_links WHERE entry_id=? AND source_id=?
                            AND locator_label=? AND quote_excerpt=?""",
                            (key, cite.source_id, cite.locator_label, cite.quote_excerpt)).fetchone()
        if not exists:
            insert(db, "evidence_links", entry_id=key, chunk_id=chunk, claim_text=cite.quote_excerpt,
                   **cite.model_dump())


def taxonomy_spec():
    return [{k: b[k] for k in ("id", "title")} | {
        "sections": [{"id": v["id"], "title": v["title"]} for v in b["sections"]]
    } for b in topic_tree([])]


def paper_scope(db, body, citations, notes):
    # A conversation or reading note can quote a paper without supplying its text.
    full = False
    for sid in dict.fromkeys(c["source_id"] for c in citations):
        source = authorized(db, sid)
        if source["kind"] not in {"pdf", "markdown"}:
            continue
        chunks = vault.chunks(db, source["id"])
        content = "\n".join(c["content"] for c in chunks)
        has_sections = all(re.search(pattern, content, re.I | re.M) for pattern in (
            r"^\s*[#\d.\s]*(?:methods?|methodology|approach|方法|研究方法)\b",
            r"^\s*[#\d.\s]*(?:experiments?|results?|实验|结果)\b",
        ))
        has_front_and_back = all(re.search(pattern, content, re.I | re.M) for pattern in (
            r"^[#\s]*(?:abstract|摘要)\b", r"^[#\d.\s]*(?:references|bibliography|参考文献)\b",
        ))
        if has_sections and (has_front_and_back or source["metadata"].get("coverage_scope") == "full_paper"):
            full = True
            break
    if body["coverage_scope"] == "full_paper" and full:
        return
    body["coverage_scope"] = "abstract_only"
    for field in ("hardware", "baseline", "metric_scope", "applicable_conditions"):
        if not any(body[field] and body[field] in c["quote_excerpt"] for c in citations):
            body[field] = "未报告"
    body["ablations_md"] = "未报告"
    if not citations:
        body["what_verified"] = "未报告"
    note = "当前依据为摘要、对话或局部材料；实验配置与消融需对照论文全文核验。"
    if note not in notes:
        notes.append(note)


def normalize_draft(db, kind, draft, requested="auto", subsection=None):
    valid = relations(db, index(db))
    body = clean_fields(draft["body"], valid)
    for key in ("title", "summary", "tags", "honesty_notes"):
        draft[key] = clean(draft[key], valid["related_entry_ids"])
    branches = {b["id"]: [v["id"] for v in b["sections"]] for b in taxonomy_spec()}
    if requested in branches:
        body["category_id"] = requested
    branch = category({"body": body, "entry_type": kind, "tags": draft["tags"]})
    body["category_id"] = branch
    sub = subsection or body.get("subtopic_id")
    body["subtopic_id"] = sub if sub in branches[branch] else None
    if kind == "paper":
        paper_scope(db, body, draft["citations"], draft["honesty_notes"])
    draft["title"] = draft["title"].strip()
    if not draft["title"]:
        raise HTTPException(422, "草稿需要标题")
    draft["body"] = body
    return draft


def credit_creation(db, item):
    return dict(item, xp_awarded=credit(db, "skill_create", item["id"]))


def save_reviewed(db, payload):
    kind = definition(payload.skill_id)["entry_type"]
    if payload.entry_type != kind:
        raise HTTPException(422, "草稿与 Skill 类型不一致")
    # Revalidate IDs and evidence after preview; the vault can change during editing.
    data = payload.model_dump()
    for citation in payload.citations:
        authorized(db, citation.source_id)
    if payload.source_id:
        authorized(db, payload.source_id)
    body = data["body"]
    body["subtopic_id"] = body.get("subtopic_id") or ""
    try:
        data["honesty_notes"] = TypeAdapter(list[str]).validate_python(body.pop("honesty_notes", []))
        shape = ClassifiedPaper if kind == "paper" else ClassifiedConcept
        data["body"] = shape.model_validate(body).model_dump()
    except ValidationError as exc:
        raise HTTPException(422, "草稿字段与所选 Skill 的结构不符") from exc
    normalize_draft(db, kind, data)
    data["body"]["honesty_notes"] = data.pop("honesty_notes")
    return credit_creation(db, save_entry(db, s.Entry.model_validate(data)))


def applicable_patch(kind, fields):
    disallowed = {
        "concept": {"append_method_md", "append_ablations_md"},
        "paper": {"append_principles_md", "append_formulas_md", "append_recent_models_md",
                  "append_implementation_md", "add_misconceptions"},
        "project": {k for k in s.ExpansionPatch.model_fields if k.startswith("append_")} | {"add_misconceptions"},
    }
    return {k: v for k, v in fields.items() if k not in disallowed[kind] and v}


def merge(db, key, payload):
    item = get(db, "entries", key)
    body = item["body"].copy()
    tags = item["tags"].copy()
    valid = relations(db, index(db))
    fields = clean_fields(payload.model_dump(exclude={"citations", "honesty_notes"}), valid, "add_")
    for name, value in applicable_patch(item["entry_type"], fields).items():
        if name.startswith("append_"):
            field = name.removeprefix("append_")
            new = value.strip()
            old = body.get(field, "")
            if new and ("\n\n" + new + "\n\n") not in ("\n\n" + old + "\n\n"):
                body[field] = old + ("\n\n" if old else "") + new
        elif name.startswith("add_"):
            field = name.removeprefix("add_")
            values = tags if field == "tags" else list(body.get(field, []))
            for addition in value:
                if addition.strip() and addition not in values:
                    values.append(addition)
            if field != "tags":
                body[field] = values
        elif not body.get("diagram_mermaid"):
            body["diagram_mermaid"] = value
    if payload.honesty_notes:
        body["honesty_notes"] = list(dict.fromkeys(body.get("honesty_notes", []) +
                                                  clean(payload.honesty_notes, valid["related_entry_ids"])))
    for citation in payload.citations:
        authorized(db, citation.source_id)
    save_citations(db, key, payload.citations)
    update(db, "entries", key, tags_json=tags, body_json=body)
    db.execute("UPDATE entries SET updated_at=CURRENT_TIMESTAMP WHERE id=?", (key,))
    changed = tags != item["tags"] or body != item["body"]
    return dict(vault.entry(db, key), xp_awarded=credit(db, "skill_expand", key) if changed else [])


def run(db, req, key, payload):
    spec = definition(key)
    sources = set(payload.source_ids)
    for sid in sources:
        authorized(db, sid)
    messages = transcript(db, payload)
    if not (messages or payload.raw_text.strip() or sources):
        raise HTTPException(422, "请选择对话、填写材料或选择已授权来源")
    sources.update(c["source_id"] for m in messages for c in m["citations"])
    entries = index(db)
    data = {"messages": messages, "raw_text": payload.raw_text, "title_hint": payload.title_hint,
            "category_id": payload.category_id, "subtopic_id": payload.subtopic_id, "catalog": entries,
            "taxonomy": taxonomy_spec(), "practices": many(db, "SELECT id,title FROM practice_problems")}
    kind = spec["entry_type"]
    if spec["mode"] == "update":
        if not payload.target_entry_id:
            raise HTTPException(422, "扩充前请选择目标词条")
        target = get(db, "entries", payload.target_entry_id)
        body = target["body"]
        visible = {n for n in body if n.endswith("_md") or n in
                   {"intuition_example", "misconceptions", "open_checks", "coverage_scope", "diagram_mermaid"}}
        if target["source_id"] and not get(db, "sources", target["source_id"])["ai_authorized"]:
            # The entry may contain copied passages from its primary source.
            data["target"] = {"id": target["id"], "title": target["title"], "fields": sorted(visible),
                              "entry_type": target["entry_type"], "scope": "仅提供结构，来源未授权"}
        else:
            data["target"] = {"id": target["id"], "title": target["title"], "entry_type": target["entry_type"],
                              "body": {n: body[n] for n in visible}}
        shape = ExpansionDraft
    else:
        shape = PaperDraft if kind == "paper" else ConceptDraft
    _, draft, usage = ai.ask_with_usage(req, db, spec["prompt_md"], data, shape, sources=sources, allow_general_knowledge=True, feature=f"skill:{key}", ref_id=payload.session_id or payload.target_entry_id)
    saved = None
    if spec["mode"] == "update":
        valid = relations(db, entries)
        patch = clean_fields(draft["patch"], valid, "add_")
        if target["body"].get("diagram_mermaid"):
            patch.pop("diagram_mermaid", None)
        draft["patch"] = applicable_patch(target["entry_type"], patch)
        draft["honesty_notes"] = clean(draft["honesty_notes"], valid["related_entry_ids"])
        if payload.auto_save:
            saved = merge(db, target["id"], s.ReviewedExpansion(**draft["patch"], citations=draft["citations"],
                                                               honesty_notes=draft["honesty_notes"]))
    else:
        normalize_draft(db, kind, draft, payload.category_id, payload.subtopic_id)
        if payload.auto_save:
            saved = save_entry(db, s.Entry(entry_type=kind, title=draft["title"], summary=draft["summary"],
                               tags=draft["tags"], citations=draft["citations"],
                               source_id=next((c["source_id"] for c in draft["citations"]), None),
                               body={**draft["body"], "honesty_notes": draft["honesty_notes"]}))
            saved = credit_creation(db, saved)
    return {"draft": draft, "saved_entry": saved, "usage": usage, "xp_awarded": saved.pop("xp_awarded", []) if saved else []}
