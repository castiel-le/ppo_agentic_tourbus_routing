"""Local FastAPI web server and isolated solver processes for PPO and Dijkstra routing."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import multiprocessing as mp
import queue
import threading
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from multiprocessing.process import BaseProcess
from multiprocessing.queues import Queue as ProcessQueue
from multiprocessing.synchronize import Event as ProcessEvent
from pathlib import Path
from typing import cast

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.core.config.paths import (
    BACKEND_DIR,
    BASE_EDGES_FILE,
    BASE_NODES_FILE,
    FRONTEND_DIR,
    MODEL_REDUCED,
    WIDTHS_FILE,
)
from backend.core.config.restrictions import load_ring_geojson
from backend.core.graph.loader import configured_points
from backend.api.schemas import (
    AlgorithmName,
    BootstrapPayload,
    GraphStatus,
    GraphStatusPayload,
    JSONObject,
    PointMetadata,
    RouteSnapshot,
    RunCreatedPayload,
    RunStatus,
    RunStatusPayload,
    RunStoppedPayload,
    SearchParameters,
)

ASSETS = FRONTEND_DIR
TERMINAL = {"result", "error", "stopped"}
logger = logging.getLogger(__name__)


class RunRequest(BaseModel):
    """Time-budgeted street-level PPO or Dijkstra routing request."""

    model_config = ConfigDict(extra="forbid")
    algorithm: AlgorithmName = "ppo"
    start: str
    end: str
    budget_min: float = Field(default=240, gt=0, allow_inf_nan=False)
    departure: str = Field(default="08:00", pattern=r"^\d{2}:\d{2}$")
    seed: int = Field(default=0, strict=True)
    checkpoint: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_route(self) -> RunRequest:
        if self.start == self.end:
            raise ValueError("Choose different start and destination points")
        hour, minute = map(int, self.departure.split(":"))
        if hour >= 24 or minute >= 60:
            raise ValueError("Departure must be a valid HH:MM time")
        return self


def search_worker(road_files, points, params, output, cancelled) -> None:
    """Compute a final road-graph route in an isolated worker process."""
    try:
        from backend.core.ppo.solver import find_route

        result = find_route(
            *road_files,
            points,
            params["start"],
            params["end"],
            cancelled.is_set,
            algorithm=params["algorithm"],
            budget_min=params["budget_min"],
            departure=params["departure"],
            seed=params.get("seed", 0),
            checkpoint=params.get("checkpoint") or str(MODEL_REDUCED),
        )
        if not cancelled.is_set():
            output.put({"status": "result", "result": result, "message": None})
    except InterruptedError:
        pass
    except Exception as exc:
        if not cancelled.is_set():
            output.put({"status": "error", "result": None, "message": str(exc)})


class SearchRun:
    """Own one isolated solver process and retain only its terminal outcome."""

    def __init__(
        self,
        road_files: tuple[Path, Path, Path],
        points: list[PointMetadata],
        params: SearchParameters,
    ) -> None:
        self.id = uuid.uuid4().hex
        self.params = params
        self.status: RunStatus = "running"
        self.result: RouteSnapshot | None = None
        self.message: str | None = None
        self.lock = threading.Lock()
        ctx = mp.get_context("spawn")
        self.output: ProcessQueue[RunStatusPayload] = ctx.Queue(maxsize=1)
        self.cancelled: ProcessEvent = ctx.Event()
        self.process: BaseProcess = ctx.Process(
            target=search_worker,
            args=(
                tuple(map(str, road_files)),
                points,
                params,
                self.output,
                self.cancelled,
            ),
            daemon=True,
        )
        self.process.start()
        self.collector = threading.Thread(target=self._collect, daemon=True)
        self.collector.start()

    def _finish(self, outcome: RunStatusPayload) -> None:
        with self.lock:
            if self.status in TERMINAL:
                return
            self.status = outcome["status"]
            self.result = outcome["result"]
            self.message = outcome["message"]

    def _collect(self) -> None:
        try:
            while True:
                try:
                    outcome = self.output.get(timeout=0.2)
                except queue.Empty:
                    if self.process.is_alive():
                        continue
                    outcome = {
                        "status": "stopped" if self.cancelled.is_set() else "error",
                        "result": None,
                        "message": None
                        if self.cancelled.is_set()
                        else "Solver process exited unexpectedly",
                    }
                self._finish(outcome)
                break
        finally:
            self.process.join(timeout=1)
            self.output.close()

    def snapshot(self) -> RunStatusPayload:
        with self.lock:
            return {
                "status": self.status,
                "result": self.result,
                "message": self.message,
            }

    def stop(self) -> None:
        self.cancelled.set()
        self.process.join(timeout=0.4)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1)
        self._finish({"status": "stopped", "result": None, "message": None})
        self.collector.join(timeout=1)


class AppState:
    """Own location metadata, road-dataset readiness, and one active run."""

    def __init__(
        self,
        road_files: tuple[Path, Path, Path],
        points: list[PointMetadata] | None = None,
    ) -> None:
        self.points: list[PointMetadata] = (
            list(points)
            if points is not None
            else cast(list[PointMetadata], configured_points())
        )
        self.road_files = tuple(Path(path).resolve() for path in road_files)
        self.ids: set[str] = {p["id"] for p in self.points}
        self.graph_status: GraphStatus = "loading"
        self.graph_error: str | None = None
        self.run_lock = threading.Lock()
        self.run: SearchRun | None = None
        self.graph_loads = 0
        self.graph_seconds: float | None = None
        self.closed = False

    def start(self, params: SearchParameters) -> SearchRun:
        with self.run_lock:
            if self.closed:
                raise HTTPException(503, "Server is shutting down")
            if self.graph_status != "ready":
                raise HTTPException(503, self.graph_error or "Road data unavailable")
            if self.run is not None and self.run.status not in TERMINAL:
                raise HTTPException(
                    409, "Stop the active search before starting another"
                )
            self.run = SearchRun(
                cast(tuple[Path, Path, Path], self.road_files), self.points, params
            )
            return self.run

    def get_run(self, run_id: str) -> SearchRun:
        if self.run is None or self.run.id != run_id:
            raise HTTPException(404, "Run is no longer available")
        return self.run


def create_app(
    *,
    nodes_path: str | Path = BASE_NODES_FILE,
    edges_path: str | Path = BASE_EDGES_FILE,
    widths_path: str | Path = WIDTHS_FILE,
    points: list[PointMetadata] | None = None,
) -> FastAPI:
    """Build the local FastAPI app serving MapLibre assets and PPO/Dijkstra routing."""
    state = AppState(
        (Path(nodes_path), Path(edges_path), Path(widths_path)), points
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        started = time.perf_counter()
        try:
            import pandas as pd

            from backend.core.graph.loader import snap_points

            missing = [path.name for path in state.road_files if not path.is_file()]
            if missing:
                raise ValueError(f"Missing road files: {', '.join(missing)}")
            snapped, distances, _ = snap_points(
                pd.read_parquet(state.road_files[0]), state.points
            )
            for point in state.points:
                point["routing_available"] = point["id"] in snapped
                point["snap_distance_m"] = distances[point["id"]]
            state.graph_status = "ready"
            state.graph_loads = 1
        except Exception as exc:
            state.graph_status, state.graph_error = "error", str(exc)
        state.graph_seconds = round(time.perf_counter() - started, 3)
        yield
        state.closed = True
        if state.run is not None:
            await asyncio.to_thread(state.run.stop)

    app = FastAPI(title="Da Nang PPO Route Lab", lifespan=lifespan)
    app.state.lab = state

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html = (ASSETS / "index.html").read_text(encoding="utf-8")
        for rel_path in ("js/app.js", "css/app.css"):
            asset_file = ASSETS / rel_path
            if asset_file.is_file():
                version = hashlib.sha256(asset_file.read_bytes()).hexdigest()[:12]
                html = html.replace(
                    f'"/assets/{rel_path}"', f'"/assets/{rel_path}?v={version}"'
                )
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @app.get("/api/status")
    def status() -> GraphStatusPayload:
        return {
            "graph": state.graph_status,
            "message": state.graph_error,
            "graph_loads": state.graph_loads,
            "graph_seconds": state.graph_seconds,
        }

    @app.get("/api/bootstrap")
    def bootstrap() -> BootstrapPayload:
        ids = sorted(p["id"] for p in state.points if p.get("routing_available", True))
        if len(ids) < 2:
            raise HTTPException(
                422, "At least two available road endpoints are required"
            )
        start = "H01" if "H01" in ids else ids[0]
        end = (
            "H02"
            if "H02" in ids and start != "H02"
            else next(p for p in ids if p != start)
        )
        default_algo: AlgorithmName = (
            "ppo" if MODEL_REDUCED.is_file() else "dijkstra"
        )
        return {
            "points": state.points,
            "matrix": "Reduced road graph + road widths",
            "ring": cast(JSONObject, load_ring_geojson()),
            "defaults": {
                "algorithm": default_algo,
                "start": start,
                "end": end,
                "budget_min": 240,
                "departure": "08:00",
                "seed": 0,
            },
            "status": status(),
        }

    @app.post("/api/runs", status_code=201)
    def start_run(body: RunRequest) -> RunCreatedPayload:
        if body.start not in state.ids or body.end not in state.ids:
            raise HTTPException(
                422, "Start and destination must be configured road points"
            )
        unavailable = {
            p["id"] for p in state.points if not p.get("routing_available", True)
        }
        if body.start in unavailable or body.end in unavailable:
            raise HTTPException(
                422, "An endpoint is more than 300 m from the road graph"
            )
        run = state.start(cast(SearchParameters, body.model_dump()))
        return {"id": run.id}

    @app.get("/api/runs/{run_id}")
    def run_status(run_id: str) -> RunStatusPayload:
        return state.get_run(run_id).snapshot()

    @app.post("/api/runs/{run_id}/stop")
    def stop_run(run_id: str) -> RunStoppedPayload:
        run = state.get_run(run_id)
        run.stop()
        return {"status": run.status}

    @app.get("/api/runs/{run_id}/result")
    def result(run_id: str) -> JSONResponse:
        run = state.get_run(run_id)
        if run.status != "result":
            raise HTTPException(409, "A completed result is not available")
        return JSONResponse(
            run.result,
            headers={"Content-Disposition": 'attachment; filename="route.json"'},
        )

    app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")
    return app
