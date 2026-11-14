"""FastAPI app: routers, CORS, startup (resume builds, nightly watch job)."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from backend.api import health
from backend.config import get_settings
from backend.jobs import runner
from backend.store.mongo import get_db, save_snapshot

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("researchlens")

# Routers are optional while the backend is being assembled; each module exposes `router`.
_ROUTERS = ["projects", "gaps", "assistant", "conversation", "refine"]


async def _snapshot_loop() -> None:
    while True:
        await asyncio.sleep(30)
        try:
            save_snapshot()
        except Exception:  # one failed save must not end snapshots for the rest of the process
            logging.getLogger(__name__).exception("saving the snapshot failed")


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    get_db()
    runner.resume_unfinished()
    tasks = [asyncio.create_task(_snapshot_loop())]
    scheduler = None
    if get_settings().scheduler_enabled:
        with contextlib.suppress(ImportError):
            from backend.jobs.scheduler import create_scheduler

            scheduler = create_scheduler()
            scheduler.start()
    yield
    if scheduler:
        scheduler.shutdown(wait=False)
    for t in tasks:
        t.cancel()
    await runner.cancel_all()
    save_snapshot()


def create_app() -> FastAPI:
    app = FastAPI(title="ResearchLens", lifespan=lifespan)
    origins = [o.strip() for o in get_settings().web_origin.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        # The web shows `detail` as is, so it must be one plain sentence.
        first = exc.errors()[0] if exc.errors() else {}
        field = ".".join(str(p) for p in first.get("loc", [])[1:]) or "request"
        return JSONResponse({"detail": f"Check the {field} field: {first.get('msg', 'it is not valid')}."}, 422)

    app.include_router(health.router)
    for name in _ROUTERS:
        try:
            module = importlib.import_module(f"backend.api.{name}")
        except ModuleNotFoundError as e:
            if e.name != f"backend.api.{name}":
                raise
            log.warning("router backend.api.%s not present yet", name)
            continue
        app.include_router(module.router)
    return app


app = create_app()
