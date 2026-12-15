import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def api(tmp_path):
    from app.main import create_app

    with TestClient(create_app(tmp_path)) as client:
        yield client


@pytest.mark.parametrize("query", ["共享内存", "Thor", "Softmax", "GEMM"])
def test_search(api, query):
    hits = api.get("/api/entries", params={"q": query}).json()
    assert hits
    assert any(query.lower() in str(hit).lower() for hit in hits)


def test_source_and_authorization(api, tmp_path):
    row = api.post(
        "/api/sources/import", files={"file": ("note.md", "one\ntwo\nthree")}
    ).json()
    source = f"/api/sources/{row['id']}"
    assert (
        api.get(source + "/content?line_start=2&line_end=2").json()["content"] == "two"
    )
    stage = tmp_path / "codex_stage"

    def projected():
        return any(
            p.read_bytes() == b"one\ntwo\nthree" for p in stage.glob("*") if p.is_file()
        )

    assert not projected()
    assert api.patch(source, json={"ai_authorized": True}).is_success
    assert projected()
    api.patch(source, json={"ai_authorized": False})
    assert not projected()


def test_papers(api):
    papers = api.get("/api/papers/weekly").json()["picks"]
    assert len(papers) == 3
    abstract = next(p for p in papers if p["body"]["coverage_scope"] == "abstract_only")
    assert abstract["body"]["hardware"] == "未报告"
    path = "/api/papers/" + abstract["id"] + "/feedback"
    api.post(path, json={"feedback": "less_like_this", "reason": "更关注推理实现"})
    api.post(path, json={"bookmarked": True})
    body = api.get("/api/entries/" + abstract["id"]).json()["body"]
    assert body["bookmarked"] and body["feedback"] == "less_like_this"


def test_execution(api):
    path = "/api/practice/problems/softmax/run"
    naive = "import numpy as np\ndef solve(x):\n a=np.exp(x); return a/a.sum()"
    result = api.post(path, json={"code": naive}).json()
    assert result["ai_review"] is None
    assert not result["execution_result"]["passed"]
    assert any(
        c["input"] == [[1000.0, 1001.0, 1002.0]] and not c["passed"]
        for c in result["execution_result"]["cases"]
    )
    stable = naive.replace("np.exp(x)", "np.exp(x-np.max(x))")
    assert api.post(path, json={"code": stable}).json()["execution_result"]["passed"]


def test_execution_deadline(api):
    code = "import time\ndef solve(x):\n print('started',flush=True); time.sleep(20)"
    result = api.post("/api/practice/problems/softmax/run", json={"code": code}).json()[
        "execution_result"
    ]
    assert not result["passed"] and result["timed_out"]
    assert "started" in result["stdout"] and result["elapsed_ms"] < 19000
