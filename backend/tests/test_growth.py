from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from app.catalog import STOCK_IDS
from app.db import connect, insert
from app.main import create_app
from app.services import growth
from test_skills import Runner
from test_workflows import LocalDouble


@pytest.fixture
def api(tmp_path):
    class Model(LocalDouble):
        def run_turn(self, prompt, schema, thread):
            if schema["title"] in ("ConceptDraft", "ExpansionDraft"):
                return Runner().run_turn(prompt, schema, thread)
            return super().run_turn(prompt, schema, thread)

    with TestClient(create_app(tmp_path, lambda *_: Model())) as client:
        yield client


def request(api, method, path, **fields):
    response = api.request(method, "/api/" + path, json=fields)
    assert response.is_success, response.text
    return response.json()


def points(result):
    return [event["amount"] for event in result["xp_awarded"]]


def test_progress_math_and_tree(api):
    read = lambda: api.get("/api/growth").json()
    initial = read()
    assert initial["level"] == 1 and initial["total_xp"] == 0
    assert len(STOCK_IDS) == 64
    tree = initial["skill_tree"]
    assert [b["id"] for b in tree] == [
        "architecture",
        "multimodal-vla",
        "inference",
        "distributed",
        "post-training",
        "practice",
    ]
    assert [b["total_count"] for b in tree] == [8, 8, 10, 8, 8, 6]
    assert [len(b["sections"]) for b in tree] == [4, 4, 5, 4, 4, 2]
    assert [s["id"] for s in tree[-1]["sections"]] == ["leetcode", "operator"]

    def ipc():
        return next(
            n["status"]
            for b in read()["skill_tree"]
            for s in b["sections"]
            for n in s["nodes"]
            if n["id"] == "ipc"
        )

    assert ipc() == "unstarted"
    request(api, "POST", "qa/sessions", anchor_entry_id="ipc")
    assert ipc() == "in_progress"
    for flag, expected in [(True, [25]), (False, []), (True, [])]:
        assert (
            points(request(api, "POST", "entries/ipc/mastery", mastered=flag))
            == expected
        )
        assert api.get("/api/entries/ipc").json()["mastered"] is flag
        assert ipc() == ("mastered" if flag else "in_progress")
    result = request(api, "POST", "real-interviews", company="研究组")
    assert result["xp_awarded"][0]["leveled_up"] is True
    after = read()
    assert (after["level"], after["current_level_xp"], after["next_level_xp"]) == (
        2,
        25,
        310,
    )
    assert {
        a["id"]: (a["level"], a["current_level_xp"]) for a in after["attributes"]
    } == {"theory": (1, 25), "engineering": (1, 0), "interview": (2, 40)}
    assert growth.stage_title(15) == "主线构建者"


def test_real_interview_ledger_and_ownership(api):
    created = request(
        api,
        "POST",
        "real-interviews",
        company="团队",
        interview_date="2026-12-15",
        status="rejected",
        linked_entry_ids=["ipc"],
        questions=[dict(question_text="共享内存怎么同步？")],
    )
    assert points(created) == [120] and created["xp_earned"] == 120
    path = "real-interviews/" + created["id"]
    qpath = path + "/questions/" + created["questions"][0]["id"]
    assert api.patch("/api/" + qpath, json=dict(status="reviewed")).status_code == 422
    assert points(
        request(
            api,
            "PATCH",
            qpath,
            status="reviewed",
            improvement_note="用就绪队列交接槽位。",
        )
    ) == [30]
    assert points(request(api, "PATCH", qpath, status="open")) == []
    assert points(request(api, "PATCH", qpath, status="reviewed")) == []
    for status, expected in [
        ("passed", [50]),
        ("rejected", []),
        ("passed", []),
        ("offer", [100]),
        ("offer", []),
    ]:
        data = request(api, "PATCH", path, status=status)
        assert points(data) == expected
    listed = api.get("/api/real-interviews?status=offer").json()
    assert (
        len(listed) == 1
        and listed[0]["xp_earned"] == 300
        and listed[0]["reviewed_count"] == 1
    )
    more = request(
        api,
        "POST",
        path + "/questions",
        question_text="另一个问题",
        improvement_note="补全推导",
        status="reviewed",
    )
    assert points(more) == [30]
    other = request(
        api,
        "POST",
        "real-interviews",
        company="另一场",
        status="passed",
        questions=[
            dict(question_text="首题", improvement_note="已重答", status="reviewed")
        ],
    )
    assert points(other) == [120, 50, 30]
    assert (
        api.delete(
            "/api/real-interviews/" + other["id"] + "/questions/" + more["id"]
        ).status_code
        == 404
    )
    assert (
        api.delete("/api/" + qpath).is_success
        and api.get("/api/" + path).json()["xp_earned"] == 330
    )
    total = api.get("/api/growth").json()["total_xp"]
    assert (
        api.delete("/api/" + path).is_success
        and api.get("/api/" + path).status_code == 404
    )
    assert api.get("/api/growth").json()["total_xp"] == total


def test_learning_capture_and_project_credit(api):
    capture = request(
        api, "POST", "skills/concept-monograph/run", raw_text="归约", auto_save=True
    )
    assert points(capture) == [70]
    draft = request(
        api, "POST", "skills/concept-monograph/run", raw_text="整理另一个概念"
    )["draft"]
    reviewed = request(
        api,
        "POST",
        "entries",
        skill_id="concept-monograph",
        entry_type="concept",
        **{f: draft[f] for f in ("title", "summary", "tags", "body", "citations")},
    )
    assert points(reviewed) == [70]
    expanded = request(
        api,
        "POST",
        "skills/knowledge-expand-update/run",
        target_entry_id="ipc",
        raw_text="缓存",
        auto_save=True,
    )
    assert points(expanded) == [45]
    assert (
        points(
            request(
                api, "POST", "entries/ipc/merge-expansion", append_formulas_md="新算例"
            )
        )
        == []
    )
    empty = request(api, "POST", "entries/kv-cache/merge-expansion")
    assert points(empty) == []
    for i in range(2):
        expected = [35] if i == 0 else []
        assert (
            points(
                request(
                    api,
                    "PATCH",
                    "entries/2205.14135",
                    body={"user_judgment": "先核对 HBM 访问量"},
                )
            )
            == expected
        )
    q = request(api, "POST", "qa/sessions")["id"]
    msg = request(api, "POST", f"qa/sessions/{q}/messages", content_md="如何减少拷贝？")
    for expected in [[25], []]:
        assert (
            points(
                request(
                    api,
                    "POST",
                    f"qa/sessions/{q}/save-to-entry",
                    entry_id="ipc",
                    message_id=msg["id"],
                    content_md=msg["content_md"],
                )
            )
            == expected
        )
    assert points(
        request(
            api,
            "PATCH",
            "projects/thor/contribution",
            personal_contribution="实现跨进程帧交接",
            contribution_confirmed=True,
        )
    ) == [60]
    assert (
        points(
            request(api, "PATCH", "entries/thor", body={"contribution_confirmed": True})
        )
        == []
    )
    project = request(api, "POST", "entries", entry_type="project", title="无证据")
    assert (
        points(
            request(
                api,
                "PATCH",
                "entries/" + project["id"],
                body={"contribution_confirmed": True},
            )
        )
        == []
    )


def test_practice_daily_and_mock(api, tmp_path):
    path = "practice/problems/softmax"
    code = api.get("/api/" + path).json()["reference_code"]
    assert points(request(api, "POST", path + "/run", code="raise ValueError()")) == []
    practice = lambda: api.get("/api/growth").json()["skill_tree"][-1]
    node = lambda: next(
        n for s in practice()["sections"] for n in s["nodes"] if n["id"] == "softmax"
    )
    assert node()["status"] == "in_progress"
    assert points(request(api, "POST", path + "/run", code=code)) == [80]
    assert node()["status"] == "mastered"
    assert points(request(api, "POST", path + "/run", code=code)) == []
    with closing(connect(tmp_path)) as db, db:
        db.execute(
            "UPDATE xp_events SET created_at=datetime('now','-1 day') WHERE action='practice_ac'"
        )
    assert points(request(api, "POST", path + "/run", code=code)) == [15]
    assert points(request(api, "POST", path + "/run", code=code)) == []
    for expected in [[20], []]:
        assert points(request(api, "POST", path + "/review", code=code)) == expected
    for answers, amount in [(1, 75), (7, 150)]:
        start = request(api, "POST", "interviews", mode="free", topic="如何归约？")
        respond = "interviews/" + start["id"] + "/respond"
        request(api, "POST", respond, action="skip")
        for _ in range(answers):
            request(
                api,
                "POST",
                respond,
                action="answer",
                answer="比较 warp 内与跨 warp 归约",
            )
        assert points(request(api, "POST", respond, action="finish")) == [amount]


def test_backfill_only_genuine_records(tmp_path):
    with TestClient(create_app(tmp_path)):
        pass
    with closing(connect(tmp_path)) as db, db:
        db.execute("PRAGMA user_version=0")
        insert(db, "entries", id="authored", entry_type="concept", title="手记")
        insert(
            db,
            "entries",
            id="weekly-paper",
            entry_type="paper",
            title="自动推荐",
            body_json={"candidate_id": "weekly-paper"},
        )
        insert(
            db,
            "practice_submissions",
            problem_id="softmax",
            execution_result_json={"passed": True},
        )
        insert(
            db,
            "practice_submissions",
            problem_id="gemm",
            execution_result_json={"passed": False},
        )
        insert(db, "interview_sessions", id="done", status="finished")
        insert(db, "interview_turns", session_id="done", user_answer="有效回答")
        insert(db, "interview_sessions", id="open")
        db.execute(
            """UPDATE entries SET body_json=json_set(body_json,'$.user_judgment','个人判断') WHERE id='2205.14135'"""
        )
        tables = [
            "entries",
            "sources",
            "qa_sessions",
            "paper_runs",
            "ai_usage_events",
            "practice_submissions",
        ]

        def snapshot():
            return [
                db.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall()
                for t in tables
            ]

        insert(db, "qa_sessions", id="preserved-chat", title="保留历史")
        insert(db, "ai_usage_events", feature="qa", ref_id="preserved-chat", total_tokens=42)
        db.execute("UPDATE sources SET ai_authorized=1 WHERE id=(SELECT id FROM sources LIMIT 1)")
        before = snapshot()
        for table in ("real_interview_questions","real_interviews","entry_mastery","xp_events"):
            db.execute(f"DROP TABLE {table}")
        db.commit()
        for _ in range(2):
            with TestClient(create_app(tmp_path)) as api:
                assert api.get("/api/growth").json()["total_xp"] == 260
        assert snapshot() == before
        assert dict(db.execute("SELECT dedupe_key,amount FROM xp_events")) == {
            "skill:create:authored": 70,
            "mock:finish:done": 75,
            "practice:ac:softmax": 80,
            "paper:judgment:2205.14135": 35,
        }
