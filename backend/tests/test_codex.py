from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import sqlite3
from threading import Thread
from fastapi.testclient import TestClient
from app.main import create_app
import json
from pathlib import Path
from subprocess import CompletedProcess
import pytest
import os
import urllib.request
from app.services import codex_client as cc


@pytest.mark.skipif(os.name != "nt", reason="Windows registry proxy integration")
def test_child_inherits_windows_system_proxy(tmp_path, monkeypatch):
    for k in ("HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(
        urllib.request, "getproxies", lambda: {"https": "http://proxy.example:1234"}
    )
    exe = tmp_path / "codex.exe"
    exe.touch()

    def runner(argv, **kwargs):
        assert kwargs["env"]["HTTPS_PROXY"] == "http://proxy.example:1234"
        return CompletedProcess(argv, 0, "ok", "")

    assert cc.CodexClient(tmp_path, {"codex_path": exe}, runner).check_health()[
        "available"
    ]


def test_discovery(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr(cc.shutil, "which", lambda _: None)
    base = tmp_path / "orca/agent-runtimes/codex"
    for ver in ["0.9.8", "0.10.0-rc.2", "0.10.0"]:
        exe = base / ver / "bin/codex.exe"
        exe.parent.mkdir(parents=True)
        exe.touch()
    assert Path(cc.discover()).parents[1].name == "0.10.0"
    monkeypatch.setattr(cc.shutil, "which", lambda _: "from-path")
    assert cc.discover() == "from-path"
    assert Path(cc.discover(exe)) == exe


def test_health_live(tmp_path):
    (tmp_path / "codex_stage").mkdir()
    state = cc.CodexClient(tmp_path, {}).check_health()
    if cc.discover():
        assert state["available"] and "codex" in state["version"].lower()
        assert state["login_status"]
    else:
        assert not state["available"] and state["error"]


def test_stdin_resume_and_schema(tmp_path):
    cli = tmp_path / "codex.exe"
    cli.touch()
    commands = []

    def runner(argv, **kwargs):
        commands.append(argv)
        assert kwargs["input"] == "追问\n细节"
        assert kwargs["encoding"] == "utf-8"
        assert argv[-1] == "-"
        assert json.loads(
            Path(argv[argv.index("--output-schema") + 1]).read_text()
        ) == {"type": "object"}
        return CompletedProcess(
            argv,
            0,
            'noise\n{"type":"thread.started","thread_id":"t1"}\n{"type":"item.completed","item":{"type":"agent_message","text":"{}"}}\n',
            "",
        )

    c = cc.CodexClient(tmp_path, {"codex_path": cli}, runner)
    for thread in (None, "t1"):
        assert c.run_turn("追问\n细节", {"type": "object"}, thread) == ("t1", {})
    assert commands[0][commands[0].index("--sandbox") + 1] == "read-only"
    assert commands[1][1:4] == ["exec", "resume", "t1"]


def test_codex_errors(tmp_path):
    cli = tmp_path / "fake.exe"
    cli.touch()
    client = cc.CodexClient(
        tmp_path,
        {"codex_path": cli},
        lambda *a, **k: CompletedProcess([], 1, "", "login required"),
    )
    with pytest.raises(cc.CodexExecutionError, match="login required"):
        client.run_turn("test")


def test_migration_and_proxy(tmp_path, monkeypatch):
    from app.services.network import proxy_environment

    monkeypatch.setattr(
        "urllib.request.getproxies", lambda: {"https": "http://system:7890"}
    )
    with sqlite3.connect(tmp_path / "knowledge.db") as db:
        db.execute(
            "CREATE TABLE app_settings(id TEXT PRIMARY KEY,codex_path TEXT,default_model TEXT,reasoning_effort TEXT)"
        )
    with TestClient(create_app(tmp_path)) as api:
        settings = api.get("/api/settings").json()
        assert (
            settings["proxy_mode"] == "system"
            and settings["detected_system_proxy"] == "http://system:7890"
        )
        for mode, expected in [
            ("system", "http://system:7890"),
            ("custom", "http://custom:1234"),
            ("direct", None),
        ]:
            saved = api.put(
                "/api/settings",
                json={"proxy_mode": mode, "proxy_url": "http://custom:1234"},
            ).json()
            env = proxy_environment(saved)
            assert (
                env.get("HTTPS_PROXY") == expected
                and env["NO_PROXY"] == "127.0.0.1,localhost"
            )
            assert "ALL_PROXY" not in env
        assert (
            api.put(
                "/api/settings", json={"proxy_mode": "custom", "proxy_url": "garbage"}
            ).status_code
            == 422
        )


def test_existing_vault_keeps_settings_and_entries(tmp_path):
    with TestClient(create_app(tmp_path)) as api:
        api.put("/api/settings", json={"default_model": "my-model"})
        prior = api.get("/api/entries").json()
    with sqlite3.connect(tmp_path / "knowledge.db") as db:
        db.execute("ALTER TABLE app_settings DROP COLUMN proxy_mode")
        db.execute("ALTER TABLE app_settings DROP COLUMN proxy_url")
    with TestClient(create_app(tmp_path)) as api:
        saved = api.get("/api/settings").json()
        assert saved["default_model"] == "my-model" and saved["proxy_mode"] == "system"
        assert saved["proxy_url"] is None and api.get("/api/entries").json() == prior


def test_http_client_uses_custom_proxy_and_bypasses_loopback():
    from app.services.network import http_client

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(self.path.encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        origin = f"http://127.0.0.1:{server.server_port}"
        try:
            with http_client(dict(proxy_mode="custom", proxy_url=origin)) as client:
                assert (
                    client.get("http://example.invalid/paper").text
                    == "http://example.invalid/paper"
                )
                assert client.get(origin + "/api/health").text == "/api/health"
        finally:
            server.shutdown()
            worker.join()
