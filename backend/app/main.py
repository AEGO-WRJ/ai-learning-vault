import asyncio
from contextlib import asynccontextmanager, closing, suppress
import logging
import os
from pathlib import Path
import sqlite3

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .db import connect, initialize
from .routers import entries, interview, projects, qa, papers, practice, settings, skills, growth
from .seed import seed, week
from .services.growth import backfill
from .services.codex_client import (
    CodexClient,
    CodexUnavailableError,
    CodexExecutionError,
    project,
)
from .services.papers import fetch

ROOT = Path(__file__).resolve().parents[2]
ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


def create_app(data_dir=None, client_factory=CodexClient, fetch_papers=fetch):
    root = Path(
        data_dir or os.environ.get("KNOWLEDGE_DATA_DIR") or ROOT / "data"
    ).resolve()
    lock = asyncio.Lock()

    def refresh_if_due(app):
        with closing(connect(root)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute(
                "SELECT 1 FROM paper_runs WHERE week=? LIMIT 1", (week(),)
            ).fetchone():
                return
            request = Request({"type": "http", "app": app})
            papers.discover(request, db)

    async def weekly_refresh(app):
        while True:
            try:
                async with lock:
                    await asyncio.to_thread(refresh_if_due, app)
            except Exception as exc:
                logging.getLogger(__name__).warning("每周论文检索失败: %s", exc)
            await asyncio.sleep(3600)

    @asynccontextmanager
    async def lifespan(app):
        (root / "sources").mkdir(parents=True, exist_ok=True)
        with closing(connect(root)) as db, db:
            initialize(db)
            db.execute("BEGIN IMMEDIATE")
            seed(db, root)
            backfill(db)
            project(db, root)
        task = asyncio.create_task(weekly_refresh(app))
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="个人学习知识库", version="0.5.0", lifespan=lifespan)
    app.state.root = root
    app.state.client_factory = client_factory
    app.state.fetch_papers = fetch_papers

    @app.middleware("http")
    async def local_write(req: Request, call_next):
        if req.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = req.headers.get("origin")
            if origin and origin not in [*ORIGINS, str(req.base_url).rstrip("/")]:
                return JSONResponse(
                    {"detail": "仅允许本机应用发起修改"}, status_code=403
                )
            async with lock:
                return await call_next(req)
        return await call_next(req)

    app.add_middleware(
        CORSMiddleware, allow_origins=ORIGINS, allow_methods=["*"], allow_headers=["*"]
    )
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )

    @app.exception_handler(CodexExecutionError)
    async def execution(req, exc):
        return JSONResponse(
            {"detail": str(exc), "error": "codex_execution"}, status_code=502
        )

    @app.exception_handler(CodexUnavailableError)
    async def unavailable(req, exc):
        return JSONResponse(
            {"detail": str(exc), "error": "codex_unavailable"}, status_code=503
        )

    @app.exception_handler(sqlite3.IntegrityError)
    async def integrity(req, exc):
        return JSONResponse(
            {"detail": "记录冲突或关联不存在：" + str(exc)}, status_code=409
        )

    for module in (entries, projects, qa, interview, papers, practice, settings, skills, growth):
        app.include_router(module.router)
    dist = ROOT / "frontend/dist"
    if (dist / "index.html").is_file():

        class SPA(StaticFiles):
            async def get_response(self, path, scope):
                from starlette.exceptions import HTTPException

                try:
                    return await super().get_response(path, scope)
                except HTTPException as exc:
                    if (
                        exc.status_code == 404
                        and Path(path).parts[:1] != ("api",)
                        and (
                            not Path(path).suffix
                            or Path(path).parts[:1] == ("entries",)
                        )
                    ):
                        return FileResponse(dist / "index.html")
                    raise

        app.mount("/", SPA(directory=dist, html=True))
    return app


app = create_app()
