from fastapi.testclient import TestClient
from app.main import create_app
from app.services.papers import digest_candidates, merge


def test_dedup_markdown_and_arxiv_channels():
    local = digest_candidates(
        "周报",
        "[Robot Transformer](https://lab.example/papers/robot-transformer)",
        "digest",
    )
    online = dict(
        candidate_id="2612.00001",
        title="Robot transformer",
        channels=["arXiv"],
        url="https://arxiv.org/abs/2612.00001",
    )
    result = merge([online, *local])
    assert result["2612.00001"]["channels"] == ["arXiv", "周报"]


def test_seed_survives_restart_and_deletion(tmp_path):
    with TestClient(create_app(tmp_path)) as api:
        entry = api.get("/api/entries/thor").json()
        for link in entry["evidence_links"]:
            chunks = api.get("/api/sources/" + link["source_id"] + "/content").json()[
                "chunks"
            ]
            assert any(
                c["locator_label"] == link["locator_label"]
                and link["quote_excerpt"] in c["content"]
                for c in chunks
            )
        api.delete("/api/entries/thor")
    with TestClient(create_app(tmp_path)) as api:
        assert api.get("/api/entries/thor").status_code == 404
        assert len(api.get("/api/practice/problems").json()) == 6


def test_all_reference_implementations(tmp_path):
    with TestClient(create_app(tmp_path)) as api:
        for p in api.get("/api/practice/problems").json():
            url = "/api/practice/problems/" + p["id"]
            result = api.post(
                url + "/run", json={"code": api.get(url).json()["reference_code"]}
            ).json()["execution_result"]
            assert result["passed"], (p["id"], result)


def test_project_upload_path_and_pdf(tmp_path):
    from pypdf import PdfWriter

    pdf = tmp_path / "note.pdf"
    writer = PdfWriter()
    for _ in range(2):
        writer.add_blank_page(width=150, height=180)
    writer.write(pdf)
    with TestClient(create_app(tmp_path)) as api:
        src = api.post(
            "/api/sources/import", json={"path": str(pdf), "title": "论文阅读"}
        ).json()
        assert src["kind"] == "pdf"
        chunks = api.get("/api/sources/" + src["id"] + "/content?page_num=2").json()[
            "chunks"
        ]
        assert len(chunks) == 1 and chunks[0]["page_num"] == 2


def test_source_search_original_lines(tmp_path):
    with TestClient(create_app(tmp_path)) as api:
        result = api.get("/api/sources", params={"q": "consumer_read_zero_copy"}).json()
        assert result[0]["matching_chunks"][0]["line_start"] == 1


def test_no_browser_cross_origin_mutations(tmp_path):
    with TestClient(create_app(tmp_path)) as api:
        assert (
            api.post(
                "/api/practice/problems/softmax/run",
                headers={"origin": "https://invalid.example"},
                json={"code": "pass"},
            ).status_code
            == 403
        )
