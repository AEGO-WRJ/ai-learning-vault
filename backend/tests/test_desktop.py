import socket
from shutil import copyfile
import httpx
from fastapi.testclient import TestClient
from app import desktop


def test_inference_illustration_served_as_png(tmp_path, monkeypatch):
    from app import main

    filename = "inference-stack-roadmap.png"
    source = main.ROOT / "frontend/public/diagrams" / filename
    dist = tmp_path / "frontend/dist"
    (dist / "diagrams").mkdir(parents=True)
    (dist / "index.html").write_text("demo-shell")
    copyfile(source, dist / "diagrams" / filename)
    monkeypatch.setattr(main, "ROOT", tmp_path)
    with TestClient(main.create_app(tmp_path / "data")) as api:
        response = api.get("/diagrams/" + filename)
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.content.startswith(b"\x89PNG\r\n\x1a\n")
        assert api.get("/diagrams/missing.png").status_code == 404


def test_static_dist_and_history_routing(tmp_path, monkeypatch):
    from app import main

    dist = tmp_path / "frontend/dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text("demo-shell")
    (dist / "asset.js").write_text("demo-js")
    monkeypatch.setattr(main, "ROOT", tmp_path)
    with TestClient(main.create_app(tmp_path / "data")) as api:
        assert api.get("/entries/thor").text == "demo-shell"
        assert api.get("/entries/2205.14135").text == "demo-shell"
        assert api.get("/asset.js").text == "demo-js"
        assert api.get("/api/unknown").status_code == 404


def test_native_host_uses_free_port_and_reaches_api(tmp_path, monkeypatch):
    from app.main import create_app

    monkeypatch.setattr(desktop, "app", create_app(tmp_path))
    observed = []

    def create(title, url, **size):
        assert size == dict(width=1400, height=900, min_size=(1024, 700))
        observed.append(url)
        assert (
            httpx.get(url.rsplit("/", 1)[0] + "/api/health", trust_env=False).json()[
                "status"
            ]
            == "ok"
        )

    monkeypatch.setattr(desktop.webview, "create_window", create)
    icons = []
    monkeypatch.setattr(desktop.webview, "start", lambda *, icon: icons.append(icon))
    with socket.socket() as busy:
        try:
            busy.bind(("127.0.0.1", 18765))
        except OSError:
            pass
        desktop.main()
    assert observed and ":18765/" not in observed[0]
    assert icons == [str(desktop.ROOT / "assets/app-icon.ico")]
