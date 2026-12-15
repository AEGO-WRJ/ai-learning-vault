import json
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from app.db import connect, initialize
from app.main import create_app


class Runner:
    def __init__(self):
        self.calls = []
        self.citations = []

    def run_turn(self, prompt, schema, thread):
        data = json.loads(prompt.split("\n")[-1])
        self.calls.append((prompt, data, thread))
        name = schema["title"]
        if name == "Answer":
            return "thread-test", dict(content_md="这是通用解释", citations=self.citations,
                                       missing_evidence_notes=[])
        if name == "ExpansionDraft":
            values = {k: [] if v.get("type") == "array" else ""
                      for k, v in schema["$defs"]["ExpansionPatch"]["properties"].items()}
            values.update(append_principles_md="### 新证据\n\n见 [[ipc|共享内存]] 和 [[bad|材料]]",
                          add_tags=["追问"], add_related_entry_ids=["ipc", "bad"])
            return None, dict(patch=values, citations=self.citations, honesty_notes=["待复核"])
        ref = schema["properties"]["body"]["$ref"].split("/")[-1]
        body = {k: [] if v.get("type") == "array" else "尚无实测"
                for k, v in schema["$defs"][ref]["properties"].items()}
        body.update(category_id="invalid", subtopic_id="invalid", related_entry_ids=["ipc", "bad"],
                    related_paper_ids=["ipc", "2205.14135"], related_practice_ids=["gemm", "bad"])
        if "coverage_scope" in body:
            body["coverage_scope"] = "full_paper"
        return None, dict(title="新笔记", summary="[[ipc|共享内存]] 与 [[missing|速记]]",
                          body=body, tags=["缓存"], citations=self.citations, honesty_notes=[])


@pytest.fixture
def desk(tmp_path):
    runner = Runner()
    with TestClient(create_app(tmp_path, client_factory=lambda *_: runner)) as api:
        yield api, runner


def test_inspect_skills_and_capture_turn(desk):
    api, runner = desk
    specs = {s["id"]: s for s in api.get("/api/skills").json()}
    assert set(specs) == {"concept-monograph", "paper-deep-dive", "knowledge-expand-update"}
    spec = specs["concept-monograph"]
    assert spec["mode"] == "create" and "KaTeX" in spec["prompt_md"] and spec["tagline"]
    sid = api.post("/api/qa/sessions", json={}).json()["id"]
    path = "/api/qa/sessions/" + sid
    for question in ("先讲分块", "再讲尾部"):
        assert api.post(path + "/messages", json={"content_md": question}).is_success
    messages = api.get(path).json()["messages"]
    opts = dict(session_id=sid, message_ids=[m["id"] for m in messages[:2]], auto_save=True)
    res = api.post("/api/skills/concept-monograph/run", json=opts)
    assert res.is_success, res.text
    prompt, data, _ = runner.calls[-1]
    assert spec["prompt_md"] in prompt and "先讲分块" in prompt and "再讲尾部" not in prompt
    assert "softmax-concept" in prompt and "arch-blocks" in prompt
    draft = res.json()["draft"]
    assert draft["body"]["category_id"] == "inference" and draft["body"].get("subtopic_id") != "invalid"
    assert draft["body"]["related_entry_ids"] == ["ipc"]
    assert draft["body"]["related_paper_ids"] == ["2205.14135"]
    assert draft["body"]["related_practice_ids"] == ["gemm"]
    assert draft["summary"] == "[[ipc|共享内存]] 与 速记"
    saved = res.json()["saved_entry"]
    assert api.get("/api/entries/" + saved["id"]).json()["summary"] == draft["summary"]
    opted = api.post("/api/skills/concept-monograph/run", json={"session_id": sid}).json()
    assert opted["saved_entry"] is None and "再讲尾部" in runner.calls[-1][0]
    assert api.post("/api/skills/concept-monograph/run", json={**opts, "message_ids":["foreign"]}).status_code == 422


def test_paper_honesty_sources_and_citations(desk):
    api, runner = desk
    path = "/api/skills/paper-deep-dive/run"
    source = api.get("/api/sources").json()[0]["id"]
    assert api.post(path, json={"source_ids": [source]}).status_code == 403
    assert not runner.calls
    result = api.post(path, json={"raw_text": "讨论过一种加速算法", "auto_save": True}).json()
    paper = result["saved_entry"]["body"]
    assert paper["coverage_scope"] == "abstract_only" and paper["honesty_notes"]
    for field in ("hardware", "baseline", "metric_scope", "ablations_md"):
        assert paper[field] == "未报告"
    runner.citations = [dict(source_id=source, locator_label="L1", quote_excerpt="臆造")]
    assert not api.post(path, json={"raw_text":"一则摘要"}).is_success


def test_additive_review_and_direct_save(desk):
    api, _ = desk
    key = "kv-cache"
    url = "/api/entries/" + key
    original = api.get(url).json()
    run = "/api/skills/knowledge-expand-update/run"
    assert api.post(run, json={"raw_text":"新增内容"}).status_code == 422
    opts = {"target_entry_id":key, "raw_text":"新增内容"}
    draft = api.post(run, json=opts).json()["draft"]
    assert api.get(url).json() == original
    patch = {**draft["patch"], "honesty_notes":draft["honesty_notes"]}
    merged = api.post(url + "/merge-expansion", json=patch).json()
    body = merged["body"]
    assert body["principles_md"] == original["body"]["principles_md"] + "\n\n### 新证据\n\n见 [[ipc|共享内存]] 和 材料"
    assert body["implementation_md"] == original["body"]["implementation_md"]
    assert "追问" in merged["tags"] and "待复核" in body["honesty_notes"]
    assert api.post(run, json={**opts, "auto_save":True}).json()["saved_entry"]["body"] == body
    assert api.post(url + "/merge-expansion", json={"principles_md":"覆盖"}).status_code == 422


@pytest.mark.parametrize("anchor,general", [({},True), ({"anchor_entry_id":"thor"},False),
                                          ({"anchor_source_id":"src-log"},False)])
def test_chat_modes_titles_and_delete(desk, anchor, general):
    api, runner = desk
    if "anchor_source_id" in anchor:
        anchor = {"anchor_source_id":api.get("/api/sources").json()[0]["id"]}
    sid = api.post("/api/qa/sessions", json=anchor).json()["id"]
    path = "/api/qa/sessions/" + sid
    assert api.post(path + "/messages", json={"content_md":"解释   第一题"}).is_success
    assert ("通用技术知识" in runner.calls[-1][0]) == general
    assert api.post(path + "/messages", json={"content_md":"第二题"}).is_success
    row = next(s for s in api.get("/api/qa/sessions").json() if s["id"] == sid)
    assert row["title"] == "解释 第一题" and row["message_count"] == 4
    assert api.delete(path).is_success and api.get(path).status_code == 404


def test_existing_database_gets_session_titles(tmp_path):
    with closing(connect(tmp_path)) as db, db:
        initialize(db)
        db.execute("INSERT INTO qa_sessions(id) VALUES ('old')")
        db.execute("INSERT INTO qa_messages(id,session_id,role,content_md) VALUES ('msg','old','user','旧问题')")
        if "title" in {r[1] for r in db.execute("PRAGMA table_info(qa_sessions)")}:
            db.execute("ALTER TABLE qa_sessions DROP COLUMN title")
        initialize(db)
        assert db.execute("SELECT title FROM qa_sessions WHERE id='old'").fetchone()[0] == "旧问题"


def test_reviewed_capture_rechecks_evidence_and_structure(desk, tmp_path):
    api, runner = desk
    path = tmp_path / "article.md"
    path.write_text("# Example\n\n## Abstract\nBlock tiling.\n\n## Methods\nA tiled kernel.\n\n"
                    "## Results\nA measured result.\n\n## References\nPrior work.", encoding="utf8")
    source = api.post("/api/sources/import", json={"path": str(path), "ai_authorized": True}).json()
    sid = source["id"]
    chunk = api.get("/api/sources/" + sid + "/content").json()["chunks"][0]
    runner.citations = [dict(source_id=sid, locator_label=chunk["locator_label"], quote_excerpt="Example")]
    draft = api.post("/api/skills/paper-deep-dive/run", json={"source_ids": [sid]}).json()["draft"]
    assert draft["body"]["coverage_scope"] == "full_paper"
    data = dict(entry_type="paper", skill_id="paper-deep-dive", title=draft["title"], body=draft["body"],
                summary=draft["summary"], citations=draft["citations"], source_id=sid)
    assert api.post("/api/entries", json={**data, "body": {**data["body"], "open_checks": 7}}).status_code == 422
    data["body"]["method_md"] = "见 [[missing|对照实验]]"
    item = api.post("/api/entries", json=data).json()
    assert item["body"]["method_md"] == "见 对照实验" and item["evidence_links"][0]["source_id"] == sid
    assert api.patch("/api/sources/" + sid, json={"ai_authorized": False}).is_success
    assert api.post("/api/entries", json=data).status_code == 403


def test_merge_preserves_intervening_edits_and_diagram(desk):
    api, _ = desk
    url = "/api/entries/kv-cache"
    body = api.get(url).json()["body"]
    body.update(principles_md="编者刚保存的段落", diagram_mermaid="graph LR\nA-->B")
    assert api.patch(url, json={"body": body}).is_success
    patch = {"append_principles_md":"刚保存", "diagram_mermaid":"graph LR\nX-->Y"}
    for attempt in range(2):
        item = api.post(url + "/merge-expansion", json=patch).json()
        assert item["body"]["principles_md"] == "编者刚保存的段落\n\n刚保存"
        assert item["body"]["diagram_mermaid"] == body["diagram_mermaid"]


def test_draft_authorization_citations_and_confirm(tmp_path):
    calls = []

    class Stub:
        def run_turn(self, prompt, schema, thread):
            data = json.loads(prompt.split("\n")[-1])
            calls.append(data)
            evidence = data["evidence"]
            citations = [
                dict(
                    source_id=e["source_id"],
                    locator_label=e["locator_label"],
                    quote_excerpt=e["content"].splitlines()[0],
                )
                for e in evidence
            ]
            fields = schema["$defs"]["ConceptBody"]["properties"]
            return "example", dict(
                title="读书笔记",
                summary="示例",
                tags=[],
                body={
                    k: [] if v["type"] == "array" else "示例" for k, v in fields.items()
                },
                citations=citations,
                honesty_notes=["缺少实测"],
            )

    with TestClient(create_app(tmp_path, client_factory=lambda *_: Stub())) as api:
        path = "/api/entries/synthesize"
        before = api.get("/api/entries").json()
        sources = api.get("/api/sources").json()
        sid = sources[0]["id"]
        assert api.post(path, json={"raw_text": " "}).status_code == 422
        assert api.post(path, json={"source_ids": ["missing"]}).status_code == 404
        assert api.post(path, json={"source_ids": [sid]}).status_code == 403
        assert not calls
        for source in sources[:2]:
            api.patch("/api/sources/" + source["id"], json={"ai_authorized": True})
        resp = api.post(path, json={"source_ids": [sid], "category_id": "inference"})
        assert resp.status_code == 200, resp.text
        d = resp.json()
        assert d["body"]["category_id"] == "inference" and d["honesty_notes"]
        assert {e["source_id"] for e in calls[-1]["evidence"]} == {sid}
        assert api.get("/api/entries").json() == before
        assert (
            api.post(path, json={"raw_text": "本次输入"}).is_success
            and not calls[-1]["evidence"]
        )
        saved = api.post(
            "/api/entries",
            json={
                **{k: d[k] for k in ("title", "summary", "tags", "body", "citations")},
                "entry_type": "concept",
            },
        )
        assert (
            saved.status_code == 201
            and saved.json()["evidence_links"][0]["source_id"] == sid
        )


def test_paper_and_project_synthesis_select_matching_schemas(tmp_path):
    class TypedRunner:
        def run_turn(self, prompt, schema, thread):
            kind = json.loads(prompt.split("\n")[-1])["input"]["entry_type"]
            ref = schema["properties"]["body"]["$ref"].split("/")[-1]
            assert ref == {"paper": "PaperBody", "project": "ProjectBody"}[kind]
            fields = schema["$defs"][ref]["properties"]
            body = {
                k: [] if v["type"] == "array" else "未报告" for k, v in fields.items()
            }
            if kind == "paper":
                body["coverage_scope"] = "abstract_only"
            return "draft", dict(
                title="待核对",
                summary="摘录",
                tags=[],
                body=body,
                citations=[],
                honesty_notes=["缺少全文"],
            )

    with TestClient(
        create_app(tmp_path, client_factory=lambda *_: TypedRunner())
    ) as api:
        for kind, field in [("paper", "coverage_scope"), ("project", "key_decisions")]:
            resp = api.post(
                "/api/entries/synthesize",
                json={"entry_type": kind, "raw_text": "本次摘录"},
            )
            assert resp.is_success and field in resp.json()["body"]
