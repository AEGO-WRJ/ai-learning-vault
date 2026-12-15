"""Populate an empty vault in the caller's startup transaction."""
from datetime import date

from . import catalog
from .db import insert
from .problems import seed_problems
from .services.vault import chunks, create_entry, import_source

DEFAULT_FOCUS = ["具身智能", "VLA 架构", "推理基础设施", "训练", "数据与预处理"]


def week():
    return date.today().strftime("%G-W%V")


def anchor(chunk):
    return dict(source_id=chunk["source_id"], chunk_id=chunk["id"], locator_label=chunk["locator_label"])


def seed_thor(db, root):
    anchors = {}
    for title, text, kind in (("thor_frame_ring.py", catalog.RING, "code"),
                             ("thor_6frame_bench.md", catalog.BENCH, "experiment_log")):
        source = import_source(db, root, title, text.encode(), kind)
        anchors[title] = anchor(chunks(db, source["id"])[0])

    body = catalog.THOR["body"].copy()
    links = []
    for field, title, claim, quote, status in catalog.THOR_EVIDENCE:
        statement = dict(claim_text=claim, **anchors[title])
        links.append(dict(**statement, quote_excerpt=quote, evidence_status=status))
        if field:
            body[field] = [statement]
    create_entry(db, **(catalog.THOR | dict(source_id=anchors["thor_frame_ring.py"]["source_id"], body=body)))
    for link in links:
        insert(db, "evidence_links", entry_id="thor", **link)
    for question, title in catalog.THOR_QUESTIONS:
        ref = anchors[title]
        insert(db, "learning_questions", entry_id="thor", question_text=question,
               source_id=ref["source_id"], locator_label=ref["locator_label"])


def reading_guide(db, root, key, body):
    url = body["url"]
    import_source(db, root, f"{key} 精读笔记.md", catalog.READING_BRIEFS[key].encode(),
                  "markdown", url, source_id=f"reading-note-{key}", section_chunks=True)
    text = catalog.manuscript(key)
    guide = import_source(db, root, f"{key} 精读笔记（扩展版）.md", text.encode(), "markdown",
                          url, source_id=f"reading-guide-{key}", section_chunks=True)
    sections = catalog.sections(text)
    body.update(method_md=sections["方法与实现"], ablations_md=sections["实验与消融"],
                open_checks=sections["待核对"].split("\n\n"))
    claims = {"## 方法与实现": body["why_worth_reading"], "## 实验与消融": body["what_verified"]}
    links = []
    for chunk in chunks(db, guide["id"]):
        lines = chunk["content"].splitlines()
        if lines and lines[0] in claims:
            links.append(dict(**anchor(chunk), claim_text=claims[lines[0]], quote_excerpt=lines[1]))
    return guide["id"], links


def seed_papers(db, root):
    digest_text = "\n".join(f"{name.removesuffix('.md')} https://arxiv.org/abs/{key}"
                            for key, (name, _) in catalog.WEEKLY_NOTES.items())
    digest = import_source(db, root, "具身智能周报.md", digest_text.encode(), "digest")
    weekly_anchors = {}
    for key, (title, note) in catalog.WEEKLY_NOTES.items():
        source = import_source(db, root, title, note.encode(), "markdown", catalog.PAPERS[key]["url"])
        weekly_anchors[key] = anchor(chunks(db, source["id"])[0])

    for key, spec in catalog.PAPERS.items():
        body = spec.copy()
        header = {k: body.pop(k) for k in ("title", "summary", "tags")}
        body.update(arxiv_id=key, category_id="papers-models", bookmarked=False, channels=["arXiv"])
        if body["coverage_scope"] == "full_paper":
            source_id, links = reading_guide(db, root, key, body)
        else:
            source_id, links = weekly_anchors[key]["source_id"], []
        if key in weekly_anchors:
            body.update(channels=["arXiv", "具身智能周报"], digest_source_id=digest["id"],
                        user_judgment="", feedback=None, feedback_reason="")
            note = catalog.WEEKLY_NOTES[key][1]
            links.insert(0, dict(**weekly_anchors[key], claim_text=body["metric_scope"],
                                 quote_excerpt=note.splitlines()[-1]))
        create_entry(db, id=key, entry_type="paper", source_id=source_id, body=body, **header)
        for link in links:
            insert(db, "evidence_links", entry_id=key, **link)
    picks = list(catalog.WEEKLY_NOTES)
    insert(db, "paper_runs", week=week(), candidates_json=picks, picks_json=picks)


def seed(db, root):
    if db.execute("SELECT 1 FROM app_settings LIMIT 1").fetchone():
        return
    insert(db, "app_settings", id="default")
    insert(db, "paper_preferences", id="default", focus_directions_json=DEFAULT_FOCUS, target_teams_json=[])
    seed_thor(db, root)
    for category_id, concepts in catalog.CONCEPTS.items():
        for key, spec in concepts.items():
            metadata = spec.copy()
            header = {k: metadata.pop(k) for k in ("title", "summary", "tags")}
            body = dict(category_id=category_id, **metadata, **catalog.concept_fields(key))
            create_entry(db, id=key, entry_type="concept", body=body, **header)
    seed_papers(db, root)
    seed_problems(db)
