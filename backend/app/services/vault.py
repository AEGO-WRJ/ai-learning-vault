from io import BytesIO
import re
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException
from pypdf import PdfReader
from ..db import get, insert, many, update


def import_source(
    db,
    root,
    title,
    data,
    kind=None,
    origin=None,
    authorized=False,
    filename=None,
    *,
    source_id=None,
    section_chunks=False,
):
    basename = Path(filename or title).name
    suffix = Path(basename).suffix.lower()
    kind = kind or {
        ".pdf": "pdf",
        ".py": "code",
        ".cpp": "code",
        ".cu": "code",
        ".log": "experiment_log",
    }.get(suffix, "markdown")
    key = source_id or uuid4().hex
    name = key + "_" + re.sub(r"[^\w. -]", "_", basename)[:100].rstrip(". ")
    path = root / "sources" / name
    try:
        if kind == "pdf":
            pages = [
                (i, p.extract_text() or "")
                for i, p in enumerate(PdfReader(BytesIO(data)).pages, 1)
            ]
        else:
            pages = [(None, data.decode("utf-8-sig"))]
    except Exception as exc:
        raise HTTPException(422, "无法解析 PDF 或 UTF-8 资料") from exc
    db.new_snapshots.append(path)
    path.write_bytes(data)
    insert(
        db,
        "sources",
        id=key,
        title=title,
        kind=kind,
        origin_path=origin,
        stored_path=str(path),
        ai_authorized=authorized,
    )
    for page, content in pages:
        lines = content.splitlines() or [""]
        boundaries = [0]
        if section_chunks:
            boundaries.extend(
                i for i, line in enumerate(lines) if i and line.startswith("## ")
            )
        boundaries.append(len(lines))
        ranges = (
            (start, min(start + 40, stop))
            for first, stop in zip(boundaries, boundaries[1:])
            for start in range(first, stop, 40)
        )
        for start, end in ranges:
            prefix = f"{title}:p.{page} " if page else f"{title}:"
            insert(
                db,
                "source_chunks",
                source_id=key,
                locator_type="page_paragraph" if page else "lines",
                locator_label=f"{prefix}L{start + 1}-L{end}",
                line_start=start + 1,
                line_end=end,
                page_num=page,
                content="\n".join(lines[start:end]),
            )
    return get(db, "sources", key)


def chunks(db, source):
    return many(
        db,
        "SELECT * FROM source_chunks WHERE source_id=? ORDER BY page_num,line_start",
        (source,),
    )


LINK_FIELDS = ("related_paper_ids", "related_entry_ids", "related_project_ids")


def attach_relations(items, catalog):
    """Resolve existing targets and reverse edges from the same catalog snapshot."""
    refs = {
        row["id"]: {k: row[k] for k in ("id", "entry_type", "title", "summary")}
        for row in catalog
    }
    requested = {item["id"]: item for item in items}
    for item in items:
        item.update(related_entries=[], backlinks=[])
    for row in catalog:
        source = row["id"]
        seen = {source}
        for field in LINK_FIELDS:
            targets = row["body"].get(field)
            if not isinstance(targets, list):
                continue
            for target in targets:
                if not isinstance(target, str) or target in seen or target not in refs:
                    continue
                seen.add(target)
                if source in requested:
                    requested[source]["related_entries"].append(refs[target])
                if target in requested:
                    requested[target]["backlinks"].append(refs[source])
    return items


def entry(db, key, kind=None):
    item = get(db, "entries", key)
    if kind and item["entry_type"] != kind:
        raise HTTPException(422, "条目类型不匹配")
    # The backlink scan only transfers reference fields, even for long manuscripts.
    links = ",".join(
        f"'{field}',json_extract(body_json,'$.{field}')" for field in LINK_FIELDS
    )
    catalog = many(
        db,
        f"SELECT id,entry_type,title,summary,json_object({links}) AS body_json FROM entries ORDER BY rowid",
    )
    item['mastered'] = bool(db.execute('SELECT 1 FROM entry_mastery WHERE entry_id=?', (key,)).fetchone())
    attach_relations([item], catalog)
    item["evidence_links"] = many(
        db, "SELECT * FROM evidence_links WHERE entry_id=?", (key,)
    )
    item["open_questions"] = many(
        db,
        "SELECT * FROM learning_questions WHERE entry_id=? AND status='open'",
        (key,),
    )
    return item


def create_entry(db, **fields):
    key = fields.pop("id", uuid4().hex)
    fields["slug"] = fields.get("slug") or key
    for field in ("body", "tags"):
        if field in fields:
            fields[field + "_json"] = fields.pop(field)
    insert(db, "entries", id=key, **fields)
    return entry(db, key)


def body_update(db, key, fields):
    return update(
        db, "entries", key, body_json={**get(db, "entries", key)["body"], **fields}
    )


def match(db, q):
    phrase = '"' + q.replace('"', '""') + '"'
    return many(
        db,
        """SELECT object_id,kind FROM entries_fts WHERE entries_fts MATCH ?
        UNION SELECT object_id,kind FROM entries_fts WHERE instr(lower(text),lower(?))>0""",
        (phrase, q),
    )


def verify_anchor(db, source, locator, quote):
    hit = db.execute(
        "SELECT id,content FROM source_chunks WHERE source_id=? AND locator_label=?",
        (source, locator),
    ).fetchone()
    if not hit or (quote and quote not in hit["content"]):
        raise HTTPException(422, "引用无法定位至资料原文")
    return hit["id"]
