from time import perf_counter
from . import telemetry
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
from .network import proxy_environment

from ..db import encode, get, many


class CodexUnavailableError(RuntimeError):
    pass


class CodexExecutionError(RuntimeError):
    pass


def discover(configured=None):
    if configured:
        candidate = Path(configured)
        if candidate.is_file():
            return str(candidate.resolve())
    found = shutil.which("codex")
    if found:
        return found
    base = Path(os.environ.get("APPDATA", "")) / "orca/agent-runtimes/codex"

    def version(p):
        name = p.parents[1].name
        match = re.search(r"(\d+\.\d+\.\d+)(?:-([\w.-]+))?", name)
        if not match:
            return ((), False, ())
        pre = tuple(
            (0, int(s)) if s.isdigit() else (1, s) for s in (match[2] or "").split(".")
        )
        return (tuple(map(int, match[1].split("."))), not match[2], pre)

    return str(max(base.glob("*/bin/codex.exe"), key=version, default="")) or None


def project(db, root):
    db.projection_changed = True
    stage = root / "codex_stage"
    stage.mkdir(exist_ok=True)
    authorized = many(
        db, "SELECT id,title,stored_path FROM sources WHERE ai_authorized=1"
    )
    names = {Path(s["stored_path"]).name for s in authorized}
    for path in stage.iterdir():
        if path.name not in names | {"MANIFEST.json"} or path.is_symlink():
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                if not path.is_symlink():
                    path.chmod(stat.S_IWRITE | stat.S_IREAD)
                path.unlink()
    manifest = []
    for s in authorized:
        original = Path(s["stored_path"])
        dest = stage / original.name
        if not dest.exists():
            with tempfile.NamedTemporaryFile(dir=stage, delete=False) as temp:
                with original.open("rb") as source:
                    shutil.copyfileobj(source, temp)
            os.replace(temp.name, dest)
        dest.chmod(stat.S_IREAD)
        manifest.append(dict(source_id=s["id"], title=s["title"], path=dest.name))
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=stage, delete=False
    ) as temp:
        temp.write(encode(manifest))
    os.replace(temp.name, stage / "MANIFEST.json")


class CodexClient:
    def __init__(self, root, settings, runner=subprocess.run):
        self.stage = root / "codex_stage"
        self.settings = settings
        self.runner = runner
        self.exe = discover(settings.get("codex_path"))

    def call(self, args, stdin=None, timeout=120):
        if not self.exe:
            raise CodexUnavailableError("找不到 Codex，请在设置中指定 codex.exe")
        env = proxy_environment(self.settings)
        try:
            return self.runner(
                [self.exe, *args],
                input=stdin,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                cwd=self.stage,
                env=env,
                timeout=timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise CodexUnavailableError(str(exc)) from exc
        except subprocess.TimeoutExpired as exc:
            raise CodexExecutionError("Codex 调用超时") from exc

    def check_health(self):
        try:
            version = self.call(["--version"], timeout=8)
            status = self.call(["login", "status"], timeout=8)
            return dict(
                available=version.returncode == 0,
                logged_in=status.returncode == 0,
                path=self.exe,
                version=(version.stdout + version.stderr).strip(),
                login_status=(status.stdout + status.stderr).strip(),
            )
        except (CodexUnavailableError, CodexExecutionError) as exc:
            return dict(available=False, logged_in=False, path=self.exe, error=str(exc))

    def run_turn(
        self, prompt, schema=None, thread_id=None, model=None, reasoning_effort=None
    ):
        started = perf_counter()
        self.last_usage = None
        enrich = self.runner is subprocess.run or bool(os.environ.get("CODEX_HOME"))
        offset = 0
        if thread_id and enrich:
            previous = telemetry.thread_file(thread_id)
            if previous:
                try:
                    offset = previous.stat().st_size
                except OSError:
                    pass
        counters = {}
        executed = None
        args = (
            ["exec", "resume", thread_id, "--json"]
            if thread_id
            else ["exec", "--json", "--sandbox", "read-only", "-C", str(self.stage)]
        )
        args += [
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--disable",
            "shell_tool",
            "--disable",
            "unified_exec",
        ]
        model = model or self.settings.get("default_model")
        effort = reasoning_effort or self.settings.get("reasoning_effort")
        if model:
            args += ["--model", model]
        if effort:
            args += ["-c", f'model_reasoning_effort="{effort}"']
        with tempfile.TemporaryDirectory() as temp:
            if schema:
                path = Path(temp) / "schema.json"
                path.write_text(encode(schema), encoding="utf-8")
                args += ["--output-schema", str(path)]
            result = self.call([*args, "-"], prompt)
        if result.returncode:
            raise CodexExecutionError(
                (result.stderr or result.stdout)[-2000:] or "Codex 调用失败"
            )
        message = None
        for line in result.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "turn.completed":
                counters = event.get("usage") or {}
            if isinstance(event.get("model"), str):
                executed = event["model"]
            if event.get("type") == "thread.started":
                thread_id = event.get("thread_id")
            if event.get("type") in ("turn.failed", "error"):
                raise CodexExecutionError(
                    str(event.get("error") or event.get("message"))
                )
            item = event.get("item") or {}
            if (
                event.get("type") == "item.completed"
                and item.get("type") == "agent_message"
            ):
                message = item.get("text")
        log = telemetry.read_thread_telemetry(thread_id, start=offset) if enrich and thread_id else {}
        self.last_usage = telemetry.normalize({**counters, **log.get("turn_token_usage", {}),
            "model":log.get("model") or executed or model, "reasoning_effort":effort,
            "duration_ms":round((perf_counter()-started)*1000)})
        if not message:
            raise CodexExecutionError("Codex 未返回最终回复")
        if schema:
            try:
                message = json.loads(message)
            except ValueError as exc:
                raise CodexExecutionError("Codex 返回了无效 JSON") from exc
        return thread_id, message


def client(req, db):
    return req.app.state.client_factory(
        req.app.state.root, get(db, "app_settings", "default")
    )
