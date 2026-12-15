import sqlite3
import json
import pytest
from fastapi.testclient import TestClient
from app.main import create_app


class LocalDouble:
    def __init__(self):
        self.requests = []

    def run_turn(self, prompt, schema, thread):
        data = json.loads(prompt.split("\n")[-1])
        self.requests.append((data, thread))
        base = dict(
            content_md="现有材料缺少单项计时",
            missing_evidence_notes=["现有材料缺少单项计时"],
            citations=[],
        )
        if data["evidence"]:
            e = data["evidence"][0]
            base["citations"] = [
                dict(
                    source_id=e["source_id"],
                    locator_label=e["locator_label"],
                    quote_excerpt=e["content"].splitlines()[0],
                )
            ]
        title = schema["title"]
        if title == "Next":
            branch = (
                "GEMM 算子配置"
                if "GEMM" in data["input"].get("answer", "")
                else "数据流同步"
            )
            base.update(question=branch + "涉及哪些环节？", followup_branch=branch)
        if title == "Recap":
            base.update(
                strengths=["理解数据流"],
                gaps=["单项计时"],
                retry_questions=["如何同步？"],
                interview_short_pitch="描述符交接",
                related_practice_ids=["gemm"],
            )
        if title == "Selection":
            base = dict(
                picks=[
                    dict(
                        candidate_id=c["candidate_id"],
                        why_worth_reading="与关注方向相关",
                        where_to_start="摘要",
                    )
                    for c in data["input"]["candidates"]
                ]
            )
        if title == "CodeReview":
            base = dict(review_md="说明输入边界", followup_question="为什么减最大值？")
        return "conversation", base


@pytest.fixture
def setup(tmp_path):
    model = LocalDouble()

    def fetch(prefs):
        return [
            dict(
                candidate_id=key,
                title="Article " + key,
                abstract="Paper abstract.",
                authors="Author",
                date="2026",
                channels=["arXiv"],
                url="https://arxiv.org/abs/" + key,
            )
            for key in ["2612.00001", "2612.00002", "2612.00003", "2612.00004"]
        ]

    with TestClient(create_app(tmp_path, lambda *_: model, fetch)) as api:
        yield api, model


def test_qa_with_anchor_save_and_revoke(setup):
    api, model = setup
    src = api.post(
        "/api/sources/import",
        files={"file": ("bench.md", "只有端到端数据")},
        data={"ai_authorized": "true"},
    ).json()
    path = "/api/sources/" + src["id"]
    locator = api.get(path + "/content").json()["chunks"][0]["locator_label"]
    session = api.post(
        "/api/qa/sessions",
        json=dict(
            anchor_entry_id="thor",
            anchor_source_id=src["id"],
            anchor_locator=locator,
            anchor_quote="端到端",
        ),
    ).json()
    url = "/api/qa/sessions/" + session["id"]
    reply = api.post(url + "/messages", json={"content_md": "这一步省了多久？"}).json()
    assert reply["citations"][0]["locator_label"] == locator
    assert model.requests[-1][0]["input"]["quote"] == "端到端"
    assert reply["missing_evidence_notes"] == ["现有材料缺少单项计时"]
    api.post(url + "/messages", json={"content_md": "继续"})
    assert model.requests[-1][1] == "conversation"
    saved = api.post(
        url + "/save-to-entry",
        json=dict(entry_id="thor", message_id=reply["id"], content_md="编辑过的说明"),
    ).json()["body"]["saved_qa"][0]
    assert (
        saved["content_md"] == "编辑过的说明"
        and saved["citations"] == reply["citations"]
    )
    api.patch(path, json={"ai_authorized": False})
    api.post(url + "/messages", json={"content_md": "继续"})
    assert (
        model.requests[-1][1] is None and "quote" not in model.requests[-1][0]["input"]
    )


@pytest.mark.parametrize(
    ("answer", "branch"),
    [("主要优化图像传输", "数据流同步"), ("主要调了 GEMM 参数", "GEMM 算子配置")],
)
def test_interview(setup, answer, branch):
    api, _ = setup
    session = api.post(
        "/api/interviews", json=dict(mode="project", entry_id="thor")
    ).json()
    url = "/api/interviews/" + session["id"]

    def respond(action, answer=""):
        return api.post(
            url + "/respond", json={"action": action, "answer": answer}
        ).json()

    hints = respond("hint")["turns"]
    assert len(hints) == 1 and hints[0]["hint_used"]
    turns = respond("answer", answer)["turns"]
    assert turns[0]["user_answer"] == answer and turns[-1]["followup_branch"] == branch
    assert respond("skip")["turns"][-2]["skipped"]
    finished = respond("finish")
    assert finished["status"] == "finished" and finished["review"]["retry_questions"]
    assert (
        api.post(
            url + "/apply-pitch", json={"interview_short_pitch": "我的修订"}
        ).json()["body"]["interview_short_pitch"]
        == "我的修订"
    )


def test_discovery_and_feedback(setup):
    api, model = setup
    api.post(
        "/api/papers/import-digest",
        json={
            "title": "第二渠道",
            "content": "Article https://arxiv.org/abs/2612.00001v2",
            "ai_authorized": True,
        },
    )
    api.post(
        "/api/papers/2406.09246/feedback",
        json={"feedback": "worth_reading", "reason": "真机实验"},
    )
    api.put(
        "/api/papers/preferences",
        json={"focus_directions": ["机器人"], "target_teams": ["团队 A"]},
    )
    picks = api.post("/api/papers/discover").json()["picks"]
    assert len(picks) == 3
    assert picks[0]["body"]["channels"] == ["arXiv", "第二渠道"]
    assert picks[0]["body"]["coverage_scope"] == "abstract_only"
    inputs = model.requests[-1][0]["input"]
    assert len(inputs["candidates"]) == 4 and inputs["preferences"]["target_teams"] == [
        "团队 A"
    ]
    assert inputs["feedback"][0]["reason"] == "真机实验"
    assert [p["id"] for p in api.post("/api/papers/discover").json()["picks"]] == [
        p["id"] for p in picks
    ]


def test_practice_review_isolation(setup):
    api, _ = setup
    url = "/api/practice/problems/softmax"
    code = api.get(url).json()["reference_code"]
    review = api.post(url + "/review", json={"code": code}).json()
    assert (
        review["execution_result"] is None and review["ai_review"]["followup_question"]
    )
    actual = api.post(url + "/run", json={"code": code}).json()
    reviewed = api.post(
        url + "/review", json={"code": code, "submission_id": actual["id"]}
    ).json()
    assert (
        reviewed["execution_result"] == actual["execution_result"]
        and reviewed["ai_review"]
    )


def test_history_and_empty_week(tmp_path):
    with TestClient(create_app(tmp_path)) as api:
        url = "/api/practice/problems/substring"
        ids = [
            api.post(url + "/run", json={"code": f"def solve(s): return {n}"}).json()[
                "id"
            ]
            for n in [0, 1]
        ]
        assert [r["id"] for r in api.get(url + "/submissions").json()] == ids[::-1]
        with sqlite3.connect(tmp_path / "knowledge.db") as db:
            db.execute("DELETE FROM paper_runs")
        assert api.get("/api/papers/weekly").json()["picks"] == []


def test_evidence_drawer_resolves_original_line_range(tmp_path):
    with TestClient(create_app(tmp_path)) as api:
        text = "\n".join(f"第 {i} 行" for i in range(1, 84))
        source = api.post("/api/sources/import", files={"file": ("reading.md", text)}).json()
        url = "/api/sources/" + source["id"] + "/content"
        result = api.get(url, params={"line_start": 39, "line_end": 42}).json()
        assert result["content"] == "\n".join(text.splitlines()[38:42])
        assert [c["line_start"] for c in result["chunks"]] == [1, 41]
        assert api.get(url, params={"line_start": 42, "line_end": 39}).status_code == 422
