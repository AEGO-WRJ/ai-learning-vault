import json
from contextlib import closing
from subprocess import CompletedProcess

from fastapi.testclient import TestClient

from app.db import connect, initialize
from app.main import create_app
from app.services.codex_client import CodexClient
from app.services import telemetry
from test_skills import Runner
from test_workflows import LocalDouble


def test_real_counters_and_rollout_enrichment(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    folder = tmp_path / "sessions/2026/12/11"
    folder.mkdir(parents=True)
    path = folder / "rollout-test-id.jsonl"
    executable = tmp_path / "codex.exe"
    executable.touch()
    stdout_usage = dict(input_tokens=80, cached_input_tokens=50, output_tokens=15)
    records = [
        ("turn_context", dict(model="executed")),
        (
            "token_usage_record",
            dict(
                model="executed",
                turn_token_usage=dict(
                    **stdout_usage, reasoning_output_tokens=6, total_tokens=95
                ),
            ),
        ),
        (
            "event_msg",
            dict(
                type="token_count",
                info={"model_context_window": 200000},
                rate_limits=dict(
                    plan_type="pro",
                    credits=dict(has_credits=True, unlimited=False, balance="8"),
                    primary=dict(
                        used_percent=28.1, window_minutes=300, resets_at=1900000000
                    ),
                    secondary=dict(
                        used_percent=40, window_minutes=10080, resets_at=None
                    ),
                ),
            ),
        ),
    ]

    def runner(*args, **kwargs):
        events = [
            dict(type="thread.started", thread_id="id"),
            dict(type="item.completed", item=dict(type="agent_message", text="ok")),
            dict(type="turn.completed", usage=stdout_usage),
        ]
        return CompletedProcess(args, 0, "\n".join(map(json.dumps, events)), "")

    cli = CodexClient(
        tmp_path, dict(codex_path=executable, default_model="configured"), runner
    )
    assert telemetry.read_latest_codex_state()["quota"] is None
    assert cli.run_turn("test") == ("id", "ok")
    assert (
        cli.last_usage["model"] == "configured" and cli.last_usage["total_tokens"] == 95
    )
    assert cli.last_usage["reasoning_tokens"] is None
    stamp = "2026-12-11T10:00:00Z"
    path.write_text(
        "malformed\n"
        + "\n".join(
            json.dumps(dict(type=k, payload=v, timestamp=stamp)) for k, v in records
        ),
        encoding="utf8",
    )
    cli.run_turn("test")
    assert (
        cli.last_usage["model"] == "executed"
        and cli.last_usage["reasoning_tokens"] == 6
    )
    log = telemetry.read_thread_telemetry("id")
    state = telemetry.read_latest_codex_state()
    assert (
        log["model_context_window"] == 200000 and state["observed_model"] == "executed"
    )
    assert state["quota"]["primary"]["remaining_percent"] == 71.9
    assert state["quota"]["secondary"]["window_minutes"] == 10080
    assert (
        state["quota"]["credits"]["balance"] == "8"
        and state["quota"]["plan_type"] == "pro"
    )
    assert state["quota"]["observed_at"] == stamp
    cli.run_turn("resume", thread_id="id")
    assert cli.last_usage["reasoning_tokens"] is None


def test_structured_calls_and_totals(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))

    class Model(LocalDouble):
        last_usage = dict(
            model="fixture",
            reasoning_effort=None,
            input_tokens=80,
            cached_input_tokens=50,
            output_tokens=15,
            reasoning_tokens=6,
            total_tokens=95,
            duration_ms=123,
        )

        def run_turn(self, prompt, schema, thread):
            if schema["title"] == "ConceptDraft":
                return Runner().run_turn(prompt, schema, thread)
            return super().run_turn(prompt, schema, thread)

    with TestClient(create_app(tmp_path, lambda *_: Model())) as api:

        def post(url, data):
            r = api.post("/api/" + url, json=data)
            r.raise_for_status()
            return r.json()

        q = post("qa/sessions", {})["id"]
        qa = "qa/sessions/" + q
        assert (
            post(qa + "/messages", {"content_md": "测试"})["usage"] == Model.last_usage
        )
        assert api.get("/api/" + qa).json()["session_tokens"] == 95
        assert (
            post("skills/concept-monograph/run", dict(session_id=q))["usage"]
            == Model.last_usage
        )
        sess = post("interviews", dict(mode="topic", topic="Attention"))
        assert sess["turns"][0]["usage"] == Model.last_usage
        respond = "interviews/" + sess["id"] + "/respond"
        assert (
            post(respond, dict(action="hint"))["turns"][0]["usage"]["hint_usage"]
            == Model.last_usage
        )
        assert (
            post(respond, dict(action="answer", answer="分块"))["turns"][-1]["usage"]
            == Model.last_usage
        )
        assert (
            post(respond, dict(action="finish"))["review"]["usage"] == Model.last_usage
        )
        submission = post(
            "practice/problems/softmax/review", dict(code="def solve(x): return x")
        )
        assert (
            submission["ai_review"]["usage"] == Model.last_usage
            and submission["execution_result"] is None
        )
        s = api.get("/api/usage").json()
        assert s["quota"] is None and s["active_model"] == "fixture"
        assert (
            s["totals"]["all_time"]
            == s["totals"]["today"]
            == dict(
                calls=7,
                input_tokens=560,
                cached_input_tokens=350,
                output_tokens=105,
                reasoning_tokens=42,
                total_tokens=665,
            )
        )
        assert [e["feature"] for e in s["recent"]] == [
            "practice_review",
            "interview_finish",
            "interview_answer",
            "interview_hint",
            "interview_start",
            "skill:concept-monograph",
            "qa",
        ]
        assert s["recent"][-1]["ref_id"] == q


def test_migrate_usage_schema(tmp_path):
    with closing(connect(tmp_path)) as db, db:
        initialize(db)
        db.execute("insert into qa_sessions(id) values ('old')")
        db.execute(
            "insert into qa_messages(id,session_id,role,content_md) values ('keep','old','user','existing')"
        )
        db.execute("alter table qa_messages drop column usage_json")
        db.execute("alter table interview_turns drop column usage_json")
        db.execute("drop table ai_usage_events")
        initialize(db)
        initialize(db)
        assert tuple(
            db.execute("select content_md,usage_json from qa_messages").fetchone()
        ) == ("existing", None)
        assert db.execute("select usage_json from interview_turns").fetchall() == []
        assert db.execute("select count(*) from ai_usage_events").fetchone()[0] == 0


def test_failed_evidence_validation_still_records_completed_call(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    model = Runner()
    model.last_usage = dict(model="fixture", total_tokens=17)
    model.citations = [dict(source_id="unknown", locator_label="x", quote_excerpt="x")]
    with TestClient(create_app(tmp_path, lambda *_: model)) as api:
        key = api.post("/api/qa/sessions", json={}).json()["id"]
        path = "/api/qa/sessions/" + key
        assert (
            api.post(path + "/messages", json={"content_md": "测试"}).status_code == 502
        )
        assert api.get(path).json()["messages"] == []
        assert api.get("/api/usage").json()["totals"]["all_time"]["total_tokens"] == 17
