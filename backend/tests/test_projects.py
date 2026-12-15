from fastapi.testclient import TestClient
from app.main import create_app


def test_project_contribution_evidence_and_questions(tmp_path):
    with TestClient(create_app(tmp_path)) as api:
        item = api.get("/api/entries/thor").json()
        evidence = item["evidence_links"][0]
        source = evidence["source_id"]
        url = "/api/projects/thor"
        edit = {
            "contribution_confirmed": True,
            "personal_contribution": "我负责槽位同步。",
        }
        assert (
            api.patch(url + "/contribution", json=edit).json()["body"][
                "personal_contribution"
            ]
            == edit["personal_contribution"]
        )
        q = api.post(
            url + "/questions",
            json=dict(
                question_text="如何同步？",
                source_id=source,
                locator_label=evidence["locator_label"],
            ),
        ).json()
        qpath = "/api/projects/questions/" + q["id"]
        assert (
            api.patch(qpath, json={"status": "resolved"}).json()["status"] == "resolved"
        )
        assert api.delete(qpath).is_success
        assert len(api.get(url + "/questions").json()) == 2
        note = api.post(
            "/api/entries",
            json=dict(title="IPC 笔记", entry_type="concept", tags=["IPC"]),
        ).json()
        path = "/api/entries/" + note["id"]
        claim = {
            k: evidence[k]
            for k in ["source_id", "locator_label", "quote_excerpt", "claim_text"]
        }
        assert (
            api.post(
                path + "/evidence", json={**claim, "quote_excerpt": "不存在的原句"}
            ).status_code
            == 422
        )
        assert api.post(path + "/evidence", json=claim).is_success
        assert api.patch(path, json={"title": "我的 IPC"}).json()["title"] == "我的 IPC"
        assert (
            api.get("/api/entries?q=我的&type=concept&tag=IPC").json()[0]["id"]
            == note["id"]
        )
        assert api.delete(path).is_success
        assert api.get(path).status_code == 404


def test_card_validates_authorized_quotes_and_preserves_confirmation(tmp_path):
    class Generator:
        def run_turn(self, prompt, schema, thread):
            import json

            ev = json.loads(prompt.split("\n")[-1])["evidence"]
            c = [
                dict(
                    source_id=e["source_id"],
                    locator_label=e["locator_label"],
                    quote_excerpt=e["content"].splitlines()[0],
                )
                for e in ev
            ]
            return "thread", dict(
                content_md="卡片",
                citations=c,
                missing_evidence_notes=[],
                overview="如何传帧",
                personal_contribution="AI 提议",
                key_decisions=[],
                experiment_conditions="教学实验",
                results=[dict(claim_text="实验条件", citations=c)],
                limitations=["缺少单项计时"],
                interview_short_pitch="读取描述符",
            )

    with TestClient(create_app(tmp_path, lambda *_: Generator())) as api:
        before = api.get("/api/entries/thor").json()
        url = "/api/projects/thor/generate-card"
        assert api.post(url).status_code == 502
        assert api.get("/api/entries/thor").json()["body"] == before["body"]
        api.patch("/api/sources/" + before["source_id"], json=dict(ai_authorized=True))
        result = api.post(url).json()
        assert (
            result["body"]["personal_contribution"]
            == before["body"]["personal_contribution"]
        )
        assert (
            result["body"]["results"][0]["citations"][0]["source_id"]
            == before["source_id"]
        )


def test_settings_and_pytorch_execution(tmp_path):
    with TestClient(create_app(tmp_path)) as api:
        payload = {
            "default_model": "chosen",
            "reasoning_effort": "low",
            "target_teams": ["机器人团队"],
        }
        assert api.put("/api/settings", json=payload).status_code == 200
        assert api.get("/api/papers/preferences").json()["target_teams"] == [
            "机器人团队"
        ]
        code = "import torch\ndef solve(x):\n print('PyTorch'); return torch.softmax(torch.tensor(x,dtype=torch.float64),dim=0)"
        run = api.post(
            "/api/practice/problems/softmax/run", json={"code": code}
        ).json()["execution_result"]
        assert run["passed"] and "PyTorch" in run["stdout"]
