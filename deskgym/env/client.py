"""Gym-style client for the DeskGym HTTP API.

    with DeskGymEnv("http://127.0.0.1:8000") as env:
        start = env.reset("easy-001")           # instruction, tool schemas, max_steps
        out = env.step("get_ticket", {"ticket_id": 274})
        result = env.finish("Replied and resolved.")

Agent mistakes (bad arguments, broken hard rules) come back inside
out["observation"]. HTTP errors (unknown task, stepping a finished episode)
are client bugs, so they raise.
"""

from typing import Any

import httpx


class DeskGymEnv:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        http: httpx.Client | None = None,
        timeout: float = 30.0,
    ) -> None:
        # `http` lets tests pass FastAPI's TestClient (an httpx.Client) instead of a server.
        self._http = http or httpx.Client(base_url=base_url, timeout=timeout)
        self.episode_id: str | None = None

    def tasks(self) -> list[dict[str, Any]]:
        return self._request("GET", "/tasks")

    def reset(self, task_id: str) -> dict[str, Any]:
        """Start a new episode on `task_id`."""
        start = self._request("POST", "/episodes", json={"task_id": task_id})
        self.episode_id = start["episode_id"]
        return start

    def step(self, tool: str, args: Any = None) -> dict[str, Any]:
        """Call one tool. Returns {"observation", "step", "done"}."""
        return self._request(
            "POST", f"/episodes/{self._episode()}/step", json={"tool": tool, "args": args or {}}
        )

    def finish(self, summary: str = "") -> dict[str, Any]:
        """End the episode (if not over already) and return the grading result."""
        return self._request(
            "POST", f"/episodes/{self._episode()}/finish", json={"summary": summary}
        )

    def trajectory(self) -> dict[str, Any]:
        return self._request("GET", f"/episodes/{self._episode()}/trajectory")

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "DeskGymEnv":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _episode(self) -> str:
        if self.episode_id is None:
            raise RuntimeError("call reset(task_id) first")
        return self.episode_id

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._http.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json()
