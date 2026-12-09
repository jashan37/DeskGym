"""HTTP API for the environment.

    uv run uvicorn deskgym.env.server:app --port 8000

Endpoints are plain `def`, so FastAPI runs them in its thread pool. Each one
does blocking database work, and one episode's slow step never blocks another.
The grading spec never leaves this process: /tasks only shows Task.public().
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from deskgym import config
from deskgym.env.episodes import (
    EpisodeManager,
    EpisodeOver,
    UnknownEpisode,
    UnknownTask,
    cleanup_orphans,
)
from deskgym.env.tools import tool_schemas
from deskgym.tasks import Task, load_tasks


class StartRequest(BaseModel):
    task_id: str


class StepRequest(BaseModel):
    tool: str
    # Any JSON, not just objects: malformed args must reach the tool layer, which
    # answers with invalid_args and counts the step, as for any other mistake.
    args: Any = Field(default_factory=dict)


class FinishRequest(BaseModel):
    summary: str = ""


def create_app(
    tasks: dict[str, Task] | None = None,
    template_db: str = config.TEMPLATE_DB,
    max_steps: int = config.MAX_STEPS,
    cleanup_on_start: bool = True,
) -> FastAPI:
    manager = EpisodeManager(tasks if tasks is not None else load_tasks(), template_db, max_steps)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if cleanup_on_start:
            cleanup_orphans()  # leftovers from a previous crashed server
        yield
        manager.close_all()

    app = FastAPI(title="DeskGym", lifespan=lifespan)
    app.state.manager = manager

    @app.exception_handler(UnknownTask)
    @app.exception_handler(UnknownEpisode)
    async def not_found(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(EpisodeOver)
    async def conflict(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/tasks")
    def list_tasks() -> list[dict[str, Any]]:
        return [task.public() for task in manager.tasks.values()]

    @app.get("/tasks/{task_id}")
    def get_task(task_id: str) -> dict[str, Any]:
        if task_id not in manager.tasks:
            raise UnknownTask(f"no task {task_id!r}")
        return manager.tasks[task_id].public()

    @app.post("/episodes")
    def start_episode(body: StartRequest) -> dict[str, Any]:
        episode = manager.start(body.task_id)
        return {
            "episode_id": episode.id,
            "instruction": episode.task.instruction,
            "tools": tool_schemas(),
            "max_steps": manager.max_steps,
        }

    @app.post("/episodes/{episode_id}/step")
    def step(episode_id: str, body: StepRequest) -> dict[str, Any]:
        return manager.step(episode_id, body.tool, body.args)

    @app.post("/episodes/{episode_id}/finish")
    def finish(episode_id: str, body: FinishRequest) -> dict[str, Any]:
        return manager.finish(episode_id, body.summary)

    @app.get("/episodes/{episode_id}/trajectory")
    def trajectory(episode_id: str) -> dict[str, Any]:
        return manager.trajectory(episode_id)

    return app


app = create_app()
