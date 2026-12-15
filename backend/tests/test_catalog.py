"""Contracts shared by the curated library, reader, evidence drawer and taxonomy."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess

from fastapi.testclient import TestClient
import pytest

from app import catalog
from app.db import connect
from app.main import create_app
from app.seed import seed
from app.taxonomy import BRANCHES

# Section order and reading order are part of the public taxonomy response.
OUTLINE = {
    "architecture": [
        "transformer-norm-ffn positional-encoding-rope", "attention-evolution linear-hybrid-attention",
        "moe-architecture scaling-laws", "mtp-and-objectives frontier-llm-architectures",
    ],
    "multimodal-vla": [
        "vit-siglip-encoders vlm-vision-bridge", "multimodal-mrope visual-token-compression",
        "unified-multimodal-models vlm-hallucination-grounding", "vla-action-heads vla-edge-deployment",
    ],
    "inference": [
        "gpu-memory-roofline softmax-concept", "kv-cache flash-attention-kernels",
        "llm-quantization speculative-decoding", "inference-engines pd-disaggregation",
        "tensorrt-graph-compile ipc",
    ],
    "distributed": [
        "collective-comms-topology distributed-parallelism", "zero-fsdp-sharding megatron-tp-sp",
        "pipeline-1f1b-dualpipe moe-ep-deepep", "context-parallelism-ring mixed-precision-fp8-training",
    ],
    "post-training": [
        "post-training-sft-rl sft-data-rft peft-lora-qlora", "rlhf-ppo-gae dpo-preference-opt",
        "grpo-dapo-rlvr on-policy-distillation", "agentic-rl-infra",
    ],
}
ABSTRACTS = {"2406.09246", "2304.13705"}
FRONTEND = Path(__file__).resolve().parents[2] / "frontend"


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    with TestClient(create_app(tmp_path_factory.mktemp("library"))) as api:
        yield api, {e["id"]: e for e in api.get("/api/entries").json()}


def test_catalog_taxonomy_and_plates(library):
    api, entries = library
    assert Counter(e["entry_type"] for e in entries.values()) == {"concept":42, "paper":21, "project":1}
    assert len(api.get("/api/sources").json()) == 44
    assert len(api.get("/api/practice/problems").json()) == 6
    tree = api.get("/api/taxonomy").json()
    assert [(b["id"], len(b["entries"])) for b in tree] == list(zip(
        [*OUTLINE, "papers-models", "projects"], [8,8,10,8,8,21,1]))
    assert [b["roadmap_diagram_id"] for b in tree[:5]] == [
        "architecture-stack-roadmap", "multimodal-vla-roadmap", "inference-stack-roadmap",
        "distributed-stack-roadmap", "post-training-stack-roadmap",
    ]
    ids = {e["body"]["diagram_id"] for e in entries.values() if e["entry_type"] == "concept"}
    for branch in tree[:5]:
        ids.add(branch["roadmap_diagram_id"])
        assert [[e["id"] for e in s["entries"]] for s in branch["sections"]] == [
            group.split() for group in OUTLINE[branch["id"]]]
        assert all(entries[e["id"]]["body"]["subtopic_id"] == s["id"]
                   for s in branch["sections"] for e in s["entries"])
    assert len(ids) == 47
    assert ids == {p.stem for p in (FRONTEND / "public/diagrams").glob("*.png")}
    registry = (FRONTEND / "src/MonographDiagrams.tsx").read_text(encoding="utf8")
    for key in ids:
        assert f'"{key}":' in registry
        with (FRONTEND / "public/diagrams" / (key + ".png")).open("rb") as f:
            header = f.read(24)
        assert header[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II",header[16:]) == (1536,1024)


def test_manuscripts_and_links(library):
    api, entries = library
    practice = {p["id"] for p in api.get("/api/practice/problems").json()}
    guides = {k for k,e in entries.items() if e["entry_type"] != "project"} - ABSTRACTS
    assert len(guides) == 61 and guides == {p.stem for p in catalog.MANUSCRIPTS.glob("*.md")}
    for key, e in entries.items():
        body = e["body"]
        for field, kind in [("related_entry_ids",None), ("related_paper_ids","paper"), ("related_project_ids","project")]:
            for target in body.get(field, []):
                assert target in entries and (not kind or entries[target]["entry_type"] == kind), (key,target)
                assert key in {b["id"] for b in entries[target]["backlinks"]}, (key,target)
        assert set(body.get("related_practice_ids", [])) <= practice
        if key not in guides:
            continue
        source = catalog.manuscript(key)
        # The reader creates wiki links in prose. Nested Python lists in examples are code.
        prose = re.sub(r"^\x60{3}.*?^\x60{3}", "", source, flags=re.M|re.S)
        refs = set(re.findall(r"\[\[([\w.-]+)(?:\|[^\]\n]+)?\]\]", prose))
        assert refs and refs <= entries.keys(), key
        sections = catalog.sections(source)
        if e["entry_type"] == "paper":
            assert list(sections) == ["方法与实现", "实验与消融", "待核对"]
            assert 115 <= len(source.splitlines()) <= 170
            assert body["method_md"] == sections["方法与实现"] and len(body["method_md"]) >= 1200
            assert body["ablations_md"] == sections["实验与消融"] and len(body["ablations_md"]) >= 350
            assert "\n\n".join(body["open_checks"]) == sections["待核对"] and "面试" in sections["待核对"]
        else:
            assert list(sections) == ["直觉示例","原理","公式","实现","近期模型","常见误解"]
            assert 120 <= len(source.splitlines()) <= 175 and 2500 <= len(source) <= 3800
            assert all(body[k] == v for k,v in catalog.concept_fields(key).items())
            assert 5 <= len(body["misconceptions"]) <= 6
            assert all("误区" in v and "要点" in v for v in body["misconceptions"])
            assert re.findall(r"^### (.+)$", sections["原理"], re.M) == [
                "问题根源与演进脉络","核心机制逐层剖析","工程对比与选型权衡"]
            for field, minimum in [("principles_md",750),("formulas_md",260),("implementation_md",350),("recent_models_md",260)]:
                assert len(body[field]) >= minimum, (key,field)
            rows = [line.strip("|").split("|") for line in sections["原理"].splitlines() if line.startswith("|")]
            assert len(rows) >= 6 and len(rows[0]) >= 4 and all(len(row)==len(rows[0]) for row in rows)
            code = re.search(r"\x60{3}python\n(.*?)\n\x60{3}", sections["实现"], re.S)[1]
            assert 30 <= len(code.splitlines()) <= 60
            compile(code,key,"exec")
    assert "kv-cache" in {e["id"] for e in entries["2309.06180"]["backlinks"]}


def test_evidence_and_reading_scope(library):
    api, entries = library
    for key, e in entries.items():
        if e["entry_type"] != "paper": continue
        paper = api.get("/api/entries/" + key).json()
        body = paper["body"]
        if key in ABSTRACTS:
            assert body["coverage_scope"] == "abstract_only"
            assert body["hardware"] == body["ablations_md"] == "未报告"
            continue
        assert body["coverage_scope"] == "full_paper"
        sid = paper["source_id"]
        chunks = api.get("/api/sources/" + sid + "/content").json()["chunks"]
        source = catalog.manuscript(key).splitlines()
        for chunk in chunks:
            assert chunk["content"] == "\n".join(source[chunk["line_start"]-1:chunk["line_end"]])
        anchored = []
        for link in paper["evidence_links"]:
            if link["source_id"] != sid: continue
            chunk = next(c for c in chunks if c["id"] == link["chunk_id"])
            assert link["locator_label"] == chunk["locator_label"] and link["quote_excerpt"] in chunk["content"]
            anchored.append(chunk["content"].splitlines()[0])
        assert sorted(anchored) == sorted(["## 方法与实现","## 实验与消融"])
    assert [e["id"] for e in api.get("/api/papers/weekly").json()["picks"]] == ["2205.14135","2406.09246","2304.13705"]
    links = api.get("/api/entries/thor").json()["evidence_links"]
    assert Counter(e["evidence_status"] for e in links) == {"verified":2,"missing_metric":1}
    assert any("缺少单项计时" in e["quote_excerpt"] for e in links if e["evidence_status"]=="missing_metric")


def test_existing_vault_skips_seed(tmp_path):
    with TestClient(create_app(tmp_path)) as api:
        paper = api.get("/api/entries/2205.14135").json()
        api.patch("/api/sources/" + paper["source_id"],json={"ai_authorized":True}).raise_for_status()
        body = dict(paper["body"], user_judgment="保留手记", bookmarked=True, saved_qa=[{"question":"自测"}])
        api.patch("/api/entries/" + paper["id"],json={"title":"读者标题","body":body}).raise_for_status()
        api.delete("/api/entries/sft-data-rft").raise_for_status()
    with closing(connect(tmp_path)) as db, db:
        initial = list(db.iterdump())
        seed(db,tmp_path)
        assert db.total_changes == 0
    with TestClient(create_app(tmp_path)) as api:
        assert api.get("/api/entries/sft-data-rft").status_code == 404
    with closing(connect(tmp_path)) as db:
        assert list(db.iterdump()) == initial


def test_live_links_follow_one_sided_edits_and_deletions(tmp_path):
    with TestClient(create_app(tmp_path)) as api:

        def new(kind, title):
            return api.post(
                "/api/entries", json={"entry_type": kind, "title": title}
            ).json()["id"]

        concept, paper, project = (
            new("concept", "读者笔记"),
            new("paper", "论文"),
            new("project", "实验"),
        )
        url = "/api/entries/"
        body = dict(
            related_paper_ids=[paper, paper],
            related_entry_ids=[paper, concept],
            related_project_ids=[project],
            related_practice_ids=["gemm"],
        )
        edited = api.patch(url + concept, json={"body": body}).json()
        assert {r["id"] for r in edited["related_entries"]} == {paper, project}
        assert edited["backlinks"] == []
        for target in [paper, project]:
            assert api.get(url + target).json()["backlinks"] == [
                dict(id=concept, entry_type="concept", title="读者笔记", summary="")
            ]
        assert (
            api.patch(
                url + concept, json={"body": {"related_entry_ids": "oops"}}
            ).status_code
            == 422
        )
        api.patch(url + concept, json={"body": {}})
        assert api.get(url + paper).json()["backlinks"] == []
        api.patch(url + paper, json={"body": {"related_entry_ids": [concept]}})
        assert api.get(url + concept).json()["backlinks"][0]["id"] == paper
        api.delete(url + paper)
        assert api.get(url + concept).json()["backlinks"] == []


def test_taxonomy_tracks_edited_membership_order_and_one_sided_links(tmp_path):
    with TestClient(create_app(tmp_path)) as api:

        def create(kind, body):
            response = api.post(
                "/api/entries", json=dict(entry_type=kind, title="读者笔记", body=body)
            )
            assert response.is_success
            return response.json()["id"]

        p = create("paper", {})
        concept = create(
            "concept",
            dict(
                category_id="inference",
                subtopic_id="hardware-memory",
                order=0,
                related_paper_ids=[p, p],
            ),
        )

        def branch():
            return next(
                b for b in api.get("/api/taxonomy").json() if b["id"] == "inference"
            )

        assert branch()["sections"][0]["entries"][0]["id"] == concept
        assert [item["id"] for item in branch()["linked_papers"]].count(p) == 1
        api.patch(
            "/api/entries/" + concept, json={"body": {"category_id": "inference"}}
        )
        assert p not in [item["id"] for item in branch()["linked_papers"]]
        assert concept in [e["id"] for e in branch()["entries"]]
        assert all(
            e["id"] != concept for s in branch()["sections"] for e in s["entries"]
        )
        api.patch("/api/entries/" + p, json={"body": {"related_entry_ids": [concept]}})
        assert p in [item["id"] for item in branch()["linked_papers"]]


def test_topic_tree_and_old_tags(tmp_path):
    with TestClient(create_app(tmp_path)) as api:
        key = api.post(
            "/api/entries",
            json=dict(title="我的笔记", entry_type="concept", tags=["分布式计算"]),
        ).json()["id"]
        tree = api.get("/api/taxonomy").json()
        assert [b["id"] for b in tree] == list(BRANCHES)
        assert all(b["entries"] for b in tree)
        assert any(e["id"] == key for e in tree[3]["entries"])
        assert (
            api.patch(
                "/api/entries/" + key, json={"body": {"category_id": "wrong"}}
            ).status_code
            == 422
        )
        api.patch("/api/entries/" + key, json={"body": {"category_id": "projects"}})
        assert key in [e["id"] for e in api.get("/api/taxonomy").json()[-1]["entries"]]


def test_all_entry_math_renders_in_the_reader(library):
    _, entries = library
    counts = render_entry_math(list(entries.values()))
    assert set(counts) == entries.keys()
    assert all(counts[key] > 0 for key,e in entries.items() if e["entry_type"] == "concept")


def render_entry_math(entries):
    frontend = Path(__file__).resolve().parents[2] / "frontend"
    if not shutil.which("node") or not (frontend / "node_modules/rehype-katex").is_dir():
        pytest.skip("Install frontend dependencies to validate Reader KaTeX rendering")
    result = subprocess.run(
        ["node", "--input-type=module", "-e", KATEX_CHECK], cwd=frontend,
        input=json.dumps(entries, ensure_ascii=False), capture_output=True, text=True, encoding="utf8",
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


KATEX_CHECK = """
import fs from "node:fs";
import { unified } from "unified";
import parse from "remark-parse";
import gfm from "remark-gfm";
import math from "remark-math";
import html from "remark-rehype";
import katex from "rehype-katex";
import { visit } from "unist-util-visit";

const renderer = unified().use(parse).use(gfm).use(math).use(html).use(katex);
const counts = {};
for (const entry of JSON.parse(fs.readFileSync(0, "utf8"))) {
    const body = { ...entry.body };
    if (Array.isArray(body.open_checks)) body.open_checks = body.open_checks.join("\\n\\n");
    const fields = [entry.title, entry.summary, body];
    let count = 0;
    while (fields.length) {
        const field = fields.pop();
        if (field && typeof field === "object") fields.push(...Object.values(field));
        if (typeof field !== "string" || !field.includes("$")) continue;
        const ast = renderer.parse(field);
        let expressions = 0;
        let rendered = 0;
        visit(ast, node => {
            if (node.type === "math" || node.type === "inlineMath") expressions++;
        });
        const output = await renderer.run(ast);
        visit(output, "element", node => {
            const classes = node.properties.className ?? [];
            if (classes.includes("katex-error")) throw Error(entry.id + " " + node.properties.title);
            if (classes.includes("katex")) rendered++;
        });
        if (rendered !== expressions) throw Error(entry.id + " lost an expression");
        count += rendered;
    }
    counts[entry.id] = count;
}
console.log(JSON.stringify(counts));
"""
