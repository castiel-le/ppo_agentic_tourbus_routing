"""Street-level PPO & Dijkstra route solvers and standardized input/output contracts."""

from __future__ import annotations

import heapq
import json
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar, cast

import numpy as np

from backend.core.config.paths import PARAMS_FILE, REDUCED_GRAPH_DIR, RING_FILE
from backend.core.config.restrictions import load_ring_polygon
from backend.core.config.road_classes import BAN_SLOTS, NARROW_WIDTH_M
from backend.core.graph.loader import (
    NoRoadRouteError,
    resolve_road_tables,
    road_instructions,
    road_widths,
)
from backend.core.ppo.env import BusRouteEnv, GraphData, infer_edge_features
from backend.core.utils.geo import decode_polyline
from backend.core.utils.timeslots import slot_of, to_minutes

if TYPE_CHECKING:
    from backend.core.ppo.policy import StreetPPOModel
    from backend.api.schemas import AlgorithmName, PointMetadata, RouteSnapshot

TContext = TypeVar("TContext")
TRawResult = TypeVar("TRawResult")

HHMM_RE = re.compile(r"[0-2][0-9]:[0-5][0-9]")

# Default BusRouteEnv reward weights used for PPO rollout ranking & cycle pruning.
PPO_TIME_PENALTY = 0.01
PPO_PROGRESS_COEF = 0.02
PPO_REVISIT_PENALTY = 0.02
PPO_NARROW_PENALTY = 1.0
PPO_UNKNOWN_WIDTH_PENALTY = 0.05
PPO_BAN_PENALTY = 10.0
PPO_SUCCESS_BONUS = 1.0


def _never_cancelled() -> bool:
    return False


def parse_departure_minute(departure: str) -> int:
    """Validate an ``HH:MM`` local departure string and return minutes after midnight."""
    if (
        not isinstance(departure, str)
        or not HHMM_RE.fullmatch(departure)
        or int(departure[:2]) >= 24
    ):
        raise ValueError("Departure must be a valid HH:MM time")
    return to_minutes(departure)


def format_minute_hhmm(start_minute: int) -> str:
    """Format a validated minute-of-day ``[0, 1440)`` as ``HH:MM``."""
    if (
        isinstance(start_minute, bool)
        or not isinstance(start_minute, int)
        or not 0 <= start_minute < 1440
    ):
        raise ValueError("Departure must be a minute within the day")
    return f"{start_minute // 60:02d}:{start_minute % 60:02d}"


@dataclass(frozen=True)
class RoadDatasetSpec:
    """Standardized input dataset descriptor for graph-based route solvers."""

    nodes_path: Path
    edges_path: Path
    widths_path: Path
    points: tuple[dict[str, Any], ...]
    reduced_dir: Path
    use_reduced: bool = True

    @classmethod
    def from_raw(
        cls,
        nodes_path: str | Path,
        edges_path: str | Path,
        widths_path: str | Path,
        points: Sequence[dict[str, Any]],
        *,
        reduced_dir: str | Path = REDUCED_GRAPH_DIR,
        use_reduced: bool = True,
    ) -> RoadDatasetSpec:
        return cls(
            nodes_path=Path(nodes_path),
            edges_path=Path(edges_path),
            widths_path=Path(widths_path),
            points=tuple(points),
            reduced_dir=Path(reduced_dir),
            use_reduced=use_reduced,
        )


@dataclass(frozen=True)
class RouteRequest:
    """Standardized routing request shared by StreetPPOSolver and StreetDijkstraSolver."""

    start: str
    end: str
    budget_min: float
    start_minute: int = 480
    seed: int = 0
    safety_margin: float = 1.05
    cancelled: Callable[[], bool] = _never_cancelled

    def __post_init__(self) -> None:
        if self.start == self.end:
            raise ValueError("Start and end must be distinct")
        if not math.isfinite(self.budget_min) or self.budget_min <= 0:
            raise ValueError("Time budget must be positive and finite")
        format_minute_hhmm(self.start_minute)
        if not math.isfinite(self.safety_margin) or self.safety_margin < 1.0:
            raise ValueError("safety_margin must be finite and >= 1.0")

    @property
    def budget_s(self) -> float:
        return float(self.budget_min) * 60.0

    @property
    def departure(self) -> str:
        return format_minute_hhmm(self.start_minute)

    def check_cancelled(self) -> None:
        if self.cancelled():
            raise InterruptedError("Search cancelled")

    @classmethod
    def from_departure(
        cls,
        start: str,
        end: str,
        budget_min: float,
        *,
        departure: str = "08:00",
        seed: int = 0,
        safety_margin: float = 1.05,
        cancelled: Callable[[], bool] = _never_cancelled,
    ) -> RouteRequest:
        return cls(
            start=start,
            end=end,
            budget_min=budget_min,
            start_minute=parse_departure_minute(departure),
            seed=seed,
            safety_margin=safety_margin,
            cancelled=cancelled,
        )


@dataclass(frozen=True)
class RouteOutput:
    """Standardized solver output convertible to the shared ``RouteSnapshot`` JSON contract."""

    route: tuple[str, ...]
    score: float
    distance_km: float
    duration_min: float
    collected: tuple[str, ...]
    geometry: dict[str, Any]
    narrow_m: float
    unknown_width_m: float
    instructions: tuple[dict[str, Any], ...]
    banned_m: float = 0.0
    u_turns: int = 0

    def to_snapshot(self) -> dict[str, Any]:
        return {
            "route": list(self.route),
            "score": float(self.score),
            "distance_km": float(self.distance_km),
            "duration_min": float(self.duration_min),
            "collected": list(self.collected),
            "geometry": self.geometry,
            "narrow_m": float(self.narrow_m),
            "unknown_width_m": float(self.unknown_width_m),
            "banned_m": float(self.banned_m),
            "u_turns": int(self.u_turns),
            "instructions": list(self.instructions),
        }

    @classmethod
    def from_snapshot(cls, snapshot: dict[str, Any]) -> RouteOutput:
        return cls(
            route=tuple(snapshot["route"]),
            score=float(snapshot["score"]),
            distance_km=float(snapshot["distance_km"]),
            duration_min=float(snapshot["duration_min"]),
            collected=tuple(snapshot.get("collected", ())),
            geometry=dict(snapshot["geometry"]),
            narrow_m=float(snapshot.get("narrow_m", 0.0)),
            unknown_width_m=float(snapshot.get("unknown_width_m", 0.0)),
            banned_m=float(snapshot.get("banned_m", 0.0)),
            u_turns=int(snapshot.get("u_turns", 0)),
            instructions=tuple(snapshot.get("instructions", ())),
        )


class BaseRouteSolver(ABC, Generic[TContext, TRawResult]):
    """Abstract base class defining ``parse_data -> solve -> format_output``."""

    name: ClassVar[str] = "base"
    mode: ClassVar[str] = "street"

    def run(
        self,
        request: RouteRequest,
        *,
        data: RoadDatasetSpec | None = None,
        context: TContext | None = None,
    ) -> RouteOutput:
        request.check_cancelled()
        if context is None:
            if data is None:
                raise ValueError("Either data or context must be provided")
            context = self.parse_data(data, request)
        raw = self.solve(context, request)
        return self.format_output(context, raw, request)

    def solve_snapshot(
        self,
        request: RouteRequest,
        *,
        data: RoadDatasetSpec | None = None,
        context: TContext | None = None,
    ) -> dict[str, Any]:
        return self.run(request, data=data, context=context).to_snapshot()

    @abstractmethod
    def parse_data(self, data: RoadDatasetSpec, request: RouteRequest) -> TContext:
        """Load and parse raw road/POI files into the solver's execution context."""

    @abstractmethod
    def solve(self, context: TContext, request: RouteRequest) -> TRawResult:
        """Execute the routing algorithm on the prepared context."""

    @abstractmethod
    def format_output(
        self, context: TContext, result: TRawResult, request: RouteRequest
    ) -> RouteOutput:
        """Convert the native result into a standardized ``RouteOutput``."""


@dataclass(frozen=True)
class EdgeWalk:
    """A valid directed edge walk from origin node to destination node."""

    edges: tuple[int, ...]
    nodes: tuple[int, ...]
    duration_s: float
    distance_m: float
    weighted_m: float
    narrow_m: float
    unknown_width_m: float
    collected_mask: int
    score: float
    banned_m: float = 0.0
    u_turns: int = 0

    @property
    def quality(self) -> tuple[float, float, int, float, float, float]:
        return (
            -round(self.banned_m, 6),
            self.score,
            -int(self.u_turns),
            -round(self.weighted_m, 6),
            -round(self.duration_s, 6),
            -round(self.distance_m, 6),
        )


@dataclass(frozen=True)
class StreetContext:
    """Loaded graph context shared by street-level solvers."""

    graph: GraphData
    orig_coords: np.ndarray | None = None


class StreetBaseSolver(BaseRouteSolver[StreetContext, EdgeWalk]):
    """Base solver operating edge-by-edge on ``GraphData``."""

    mode: ClassVar[str] = "street"

    def __init__(self, *, max_steps: int = 1000) -> None:
        self.max_steps = max_steps

    def parse_data(self, data: RoadDatasetSpec, request: RouteRequest) -> StreetContext:
        request.check_cancelled()
        nodes_df, edges_df, orig_coords = resolve_road_tables(
            data.nodes_path,
            data.edges_path,
            reduced_dir=data.reduced_dir,
            use_reduced=data.use_reduced,
        )
        widths = road_widths(data.widths_path)
        params = json.loads(Path(PARAMS_FILE).read_text(encoding="utf-8"))
        ring_poly = load_ring_polygon(RING_FILE)[0] if RING_FILE.is_file() else None
        graph = GraphData(
            nodes_df,
            edges_df,
            list(data.points),
            params,
            widths=widths,
            ring_polygon=ring_poly,
            orig_coords=orig_coords,
        )
        return StreetContext(graph=graph, orig_coords=orig_coords)

    def format_output(
        self, context: StreetContext, result: EdgeWalk, request: RouteRequest
    ) -> RouteOutput:
        snap = self._walk_to_snapshot(
            context.graph,
            result,
            request.start,
            request.end,
            orig_coords=context.orig_coords,
        )
        return RouteOutput.from_snapshot(snap)

    @staticmethod
    def _node_poi_mask(graph: GraphData, node: int) -> int:
        mask = 0
        for idx in graph.pois_at.get(node, ()):
            mask |= 1 << idx
        return mask

    @staticmethod
    def _mask_score(graph: GraphData, mask: int) -> float:
        return sum(
            float(graph.poi_score[idx])
            for idx in range(len(graph.poi_score))
            if mask & (1 << idx)
        )

    @classmethod
    def _evaluate_walk(
        cls,
        graph: GraphData,
        start_node: int,
        end_node: int,
        edges: Sequence[int],
        start_minute: int,
        budget_s: float,
    ) -> EdgeWalk | None:
        cur = start_node
        elapsed = 0.0
        distance_m = 0.0
        weighted_m = 0.0
        narrow_m = 0.0
        unknown_width_m = 0.0
        banned_m = 0.0
        u_turns = 0
        prev_edge: int | None = None
        collected_mask = cls._node_poi_mask(graph, start_node)
        nodes = [start_node]

        for raw_edge in edges:
            edge = int(raw_edge)
            if edge < 0 or edge >= len(graph.dst) or int(graph.src[edge]) != cur:
                return None
            if prev_edge is not None and graph.is_u_turn(prev_edge, edge):
                u_turns += 1
            prev_edge = edge
            slot = slot_of((start_minute + int(elapsed // 60)) % 1440)
            elapsed += float(graph.time[slot][edge])
            if elapsed > budget_s + 1e-6:
                return None
            length = float(graph.length[edge])
            if slot in BAN_SLOTS and graph.edge_banned[edge]:
                banned_m += length
            width = float(graph.width[edge])
            is_narrow = bool(graph.narrow[edge])
            distance_m += length
            weighted_m += length * (2.0 if is_narrow else 1.0)
            if math.isfinite(width):
                if is_narrow:
                    narrow_m += length
            else:
                unknown_width_m += length
            cur = int(graph.dst[edge])
            nodes.append(cur)
            collected_mask |= cls._node_poi_mask(graph, cur)

        if cur != end_node or elapsed > budget_s + 1e-6:
            return None
        return EdgeWalk(
            edges=tuple(int(e) for e in edges),
            nodes=tuple(nodes),
            duration_s=elapsed,
            distance_m=distance_m,
            weighted_m=weighted_m,
            narrow_m=narrow_m,
            unknown_width_m=unknown_width_m,
            collected_mask=collected_mask,
            score=cls._mask_score(graph, collected_mask),
            banned_m=banned_m,
            u_turns=u_turns,
        )

    @classmethod
    def _walk_ppo_return(
        cls, graph: GraphData, walk: EdgeWalk, start_minute: int
    ) -> float:
        """Compute exact ``BusRouteEnv`` cumulative episode return for an ``EdgeWalk``."""
        slot0 = slot_of(start_minute)
        walk_dists = graph.poi_distance_table(slot0)[
            np.asarray(walk.nodes, dtype=np.int64)
        ]
        cur = walk.nodes[0]
        end_node = walk.nodes[-1]
        elapsed = 0.0
        visited: set[int] = {cur}
        collected_mask = cls._node_poi_mask(graph, cur)
        active_rows = graph.active_poi_rows(collected_mask, end_node)
        here_poi = (
            float(walk_dists[0, active_rows].min())
            if len(active_rows)
            else float("inf")
        )
        total = 0.0
        for step, edge in enumerate(walk.edges):
            slot = slot_of((start_minute + int(elapsed // 60)) % 1440)
            dt = float(graph.time[slot][edge])
            nxt = int(graph.dst[edge])
            nxt_poi = (
                float(walk_dists[step + 1, active_rows].min())
                if len(active_rows)
                else float("inf")
            )
            shaping = 0.0
            if math.isfinite(here_poi) and math.isfinite(nxt_poi):
                shaping = PPO_PROGRESS_COEF * (here_poi - nxt_poi) / 60.0

            length_km = float(graph.length[edge]) / 1000.0
            w = float(graph.width[edge])
            if math.isfinite(w):
                width_reward = (
                    -PPO_NARROW_PENALTY
                    * length_km
                    * (1.0 + (NARROW_WIDTH_M - w) / NARROW_WIDTH_M)
                    if w < NARROW_WIDTH_M
                    else 0.0
                )
            else:
                width_reward = -PPO_UNKNOWN_WIDTH_PENALTY * length_km

            reward = (
                -PPO_TIME_PENALTY * (dt / 60.0)
                + shaping
                + width_reward
                - (PPO_BAN_PENALTY if (slot in BAN_SLOTS and graph.edge_banned[edge]) else 0.0)
                - (PPO_REVISIT_PENALTY if nxt in visited else 0.0)
            )
            visited.add(nxt)
            elapsed += dt
            cur = nxt
            new_mask = collected_mask | cls._node_poi_mask(graph, cur)
            if new_mask != collected_mask:
                reward += cls._mask_score(graph, new_mask & ~collected_mask)
                collected_mask = new_mask
                active_rows = graph.active_poi_rows(collected_mask, end_node)
                here_poi = (
                    float(walk_dists[step + 1, active_rows].min())
                    if len(active_rows)
                    else float("inf")
                )
            else:
                here_poi = nxt_poi
            if cur == end_node:
                reward += PPO_SUCCESS_BONUS
            total += reward
        return total

    @classmethod
    def _walk_rank_key(
        cls, graph: GraphData, walk: EdgeWalk, start_minute: int
    ) -> tuple[float, tuple[float, float, float, float]]:
        return (round(cls._walk_ppo_return(graph, walk, start_minute), 9), walk.quality)

    @classmethod
    def _prune_zero_poi_cycles(
        cls,
        graph: GraphData,
        walk: EdgeWalk,
        start_minute: int,
        budget_s: float,
        *,
        rank_fn: Callable[[EdgeWalk], Any] | None = None,
    ) -> tuple[EdgeWalk, Any]:
        rank = rank_fn if rank_fn is not None else (lambda w: w.quality)
        current = walk
        current_rank = rank(current)
        for _ in range(16):
            first_seen: dict[int, int] = {}
            removed_span: tuple[int, int] | None = None
            for idx, node in enumerate(current.nodes):
                if node not in first_seen:
                    first_seen[node] = idx
                    continue
                prev_idx = first_seen[node]
                span_mask = 0
                for k in range(prev_idx, idx + 1):
                    span_mask |= cls._node_poi_mask(graph, current.nodes[k])
                outside_mask = cls._node_poi_mask(graph, current.nodes[0])
                for k in range(1, len(current.nodes)):
                    if not (prev_idx < k <= idx):
                        outside_mask |= cls._node_poi_mask(graph, current.nodes[k])
                if (outside_mask | span_mask) == outside_mask:
                    # Never collapse a block-turnaround loop into a 180 deg U-turn.
                    if (
                        prev_idx > 0
                        and idx < len(current.edges)
                        and graph.is_u_turn(
                            current.edges[prev_idx - 1], current.edges[idx]
                        )
                    ):
                        first_seen[node] = idx
                        continue
                    removed_span = (prev_idx, idx)
                    break
            if removed_span is None:
                break
            i, j = removed_span
            pruned_edges = current.edges[:i] + current.edges[j:]
            candidate = cls._evaluate_walk(
                graph,
                current.nodes[0],
                current.nodes[-1],
                pruned_edges,
                start_minute,
                budget_s,
            )
            if candidate is None or candidate.u_turns > current.u_turns:
                break
            cand_rank = rank(candidate)
            if cand_rank < current_rank:
                break
            current, current_rank = candidate, cand_rank
        return current, current_rank

    @staticmethod
    def _walk_to_snapshot(
        graph: GraphData,
        walk: EdgeWalk,
        start: str,
        end: str,
        *,
        orig_coords: np.ndarray | None = None,
    ) -> dict[str, Any]:
        start_node = walk.nodes[0]
        start_lonlat = [
            float(graph.coords[start_node, 0]),
            float(graph.coords[start_node, 1]),
        ]
        step_coords: list[list[float]] = [start_lonlat]
        geom_coords: list[list[float]] = [start_lonlat]
        edge_geoms: list[list[list[float]]] = []
        details: list[tuple[float, float | None, str]] = []
        route_ids: list[str] = [start]

        prev_lonlat = start_lonlat
        for edge in walk.edges:
            to_node = int(graph.dst[edge])
            end_lonlat = [
                float(graph.coords[to_node, 0]),
                float(graph.coords[to_node, 1]),
            ]
            step_coords.append(end_lonlat)
            geom_raw = (
                graph.edge_geom[edge]
                if hasattr(graph, "edge_geom") and edge < len(graph.edge_geom)
                else ""
            )
            if geom_raw:
                decoded = decode_polyline(geom_raw)
                if len(decoded) >= 2:
                    seg_pts = [prev_lonlat, *decoded[1:-1], end_lonlat]
                    geom_coords.extend(seg_pts[1:])
                else:
                    seg_pts = [prev_lonlat, end_lonlat]
                    geom_coords.append(end_lonlat)
            else:
                seg_pts = [prev_lonlat]
                via_raw = graph.via_nodes[edge] if hasattr(graph, "via_nodes") else ""
                if orig_coords is not None and via_raw:
                    for token in via_raw.split(";"):
                        if not token:
                            continue
                        vid = int(token)
                        if 0 <= vid < len(orig_coords) and np.all(
                            np.isfinite(orig_coords[vid])
                        ):
                            pt = [
                                float(orig_coords[vid, 0]),
                                float(orig_coords[vid, 1]),
                            ]
                            geom_coords.append(pt)
                            seg_pts.append(pt)
                geom_coords.append(end_lonlat)
                seg_pts.append(end_lonlat)
            edge_geoms.append(seg_pts)
            prev_lonlat = end_lonlat
            w = float(graph.width[edge])
            details.append(
                (
                    float(graph.length[edge]),
                    w if math.isfinite(w) else None,
                    str(graph.road_label[edge]),
                )
            )
            for poi_idx in graph.pois_at.get(to_node, ()):
                pid = graph.poi_ids[poi_idx]
                if pid not in route_ids and pid != end:
                    route_ids.append(pid)

        route_ids.append(end)
        if len(step_coords) == 1:
            step_coords.append(step_coords[0][:])
            geom_coords.append(geom_coords[0][:])

        scale = np.array(
            [
                111320.0 * math.cos(math.radians(float(graph.coords[:, 1].mean()))),
                111320.0,
            ]
        )
        collected = sorted(
            graph.poi_ids[i]
            for i in range(len(graph.poi_ids))
            if walk.collected_mask & (1 << i)
        )
        return {
            "route": route_ids,
            "score": float(walk.score),
            "distance_km": walk.distance_m / 1000.0,
            "duration_min": walk.duration_s / 60.0,
            "collected": collected,
            "geometry": {"type": "LineString", "coordinates": geom_coords},
            "narrow_m": float(walk.narrow_m),
            "unknown_width_m": float(walk.unknown_width_m),
            "banned_m": float(walk.banned_m),
            "u_turns": int(walk.u_turns),
            "instructions": road_instructions(
                step_coords, details, scale, edge_geoms=edge_geoms
            ),
        }


class StreetDijkstraSolver(StreetBaseSolver):
    """Fastest-estimated-time baseline using time-dependent Dijkstra on ``GraphData``."""

    name: ClassVar[str] = "dijkstra"

    def solve(self, context: StreetContext, request: RouteRequest) -> EdgeWalk:
        graph = context.graph
        if (
            request.start not in graph.point_by_id
            or request.end not in graph.point_by_id
        ):
            raise ValueError(
                "Start and end must be distinct available road points within 300 m"
            )

        start_node, _ = graph.point_by_id[request.start]
        end_node, _ = graph.point_by_id[request.end]
        budget_s = request.budget_s

        best_time = np.full(graph.n, np.inf, dtype=np.float64)
        best_weight = np.full(graph.n, np.inf, dtype=np.float64)
        prev_node = np.full(graph.n, -1, dtype=np.int64)
        prev_edge = np.full(graph.n, -1, dtype=np.int64)

        best_time[start_node] = 0.0
        best_weight[start_node] = 0.0
        heap: list[tuple[float, float, int]] = [(0.0, 0.0, start_node)]

        while heap:
            request.check_cancelled()
            elapsed, w_m, u = heapq.heappop(heap)
            if elapsed > best_time[u] + 1e-9:
                continue
            if elapsed == best_time[u] and w_m > best_weight[u] + 1e-9:
                continue
            if u == end_node:
                break
            slot = slot_of((request.start_minute + int(elapsed // 60)) % 1440)
            is_ban = slot in BAN_SLOTS
            lo, hi = int(graph.indptr[u]), int(graph.indptr[u + 1])
            times = graph.time[slot]
            for edge in range(lo, hi):
                if is_ban and graph.edge_banned[edge]:
                    continue
                new_t = elapsed + float(times[edge])
                if new_t > budget_s + 1e-6:
                    continue
                v = int(graph.dst[edge])
                new_w = w_m + float(graph.length[edge]) * (
                    2.0 if graph.narrow[edge] else 1.0
                )
                if new_t < best_time[v] - 1e-9 or (
                    abs(new_t - best_time[v]) <= 1e-9
                    and new_w < best_weight[v] - 1e-9
                ):
                    best_time[v] = new_t
                    best_weight[v] = new_w
                    prev_node[v] = u
                    prev_edge[v] = edge
                    heapq.heappush(heap, (new_t, new_w, v))

        if not math.isfinite(best_time[end_node]) or best_time[end_node] > budget_s + 1e-6:
            raise NoRoadRouteError("No directed route found within the time budget")

        edges: list[int] = []
        cur = end_node
        while cur != start_node:
            edges.append(int(prev_edge[cur]))
            cur = int(prev_node[cur])
        edges.reverse()
        walk = self._evaluate_walk(
            graph, start_node, end_node, edges, request.start_minute, budget_s
        )
        if walk is None:
            raise NoRoadRouteError("No directed route found within the time budget")
        return walk


class StreetPPOSolver(StreetBaseSolver):
    """Street-level PPO solver running saved ``.safetensors`` checkpoints on CPU with Best-of-N and cycle pruning."""

    name: ClassVar[str] = "ppo"

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        model: StreetPPOModel | None = None,
        max_steps: int = 1000,
        num_rollouts: int = 1,
        prune_cycles: bool = True,
        anti_loop: bool = True,
        temperature: float = 1.35,
    ) -> None:
        super().__init__(max_steps=max_steps)
        if (
            isinstance(num_rollouts, bool)
            or not isinstance(num_rollouts, int)
            or num_rollouts < 1
        ):
            raise ValueError("num_rollouts must be a positive integer")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self.checkpoint = Path(checkpoint)
        self.model = model
        self.num_rollouts = num_rollouts
        self.prune_cycles = prune_cycles
        self.anti_loop = anti_loop
        self.temperature = float(temperature)

    @staticmethod
    def _refine_anti_loop_mask(
        env: BusRouteEnv,
        mask: np.ndarray,
        prev_node: int | None,
        since_poi_edges: set[int],
        *,
        block_u_turn: bool = True,
        prev_edge: int | None = None,
    ) -> np.ndarray:
        from backend.core.ppo.train import refine_anti_loop_mask

        return refine_anti_loop_mask(
            env,
            mask,
            prev_node,
            since_poi_edges,
            block_u_turn=block_u_turn,
            prev_edge=prev_edge,
        )

    def _rollout_once(
        self,
        env: BusRouteEnv,
        model: StreetPPOModel,
        request: RouteRequest,
        start_node: int,
        end_node: int,
        *,
        deterministic: bool,
        rng: np.random.Generator | None,
        temperature: float = 1.0,
        block_u_turn: bool = True,
    ) -> EdgeWalk | None:
        from backend.core.ppo.policy import sample_masked_action

        obs, _ = env.reset(
            seed=0,
            options={
                "start": request.start,
                "end": request.end,
                "start_minute": request.start_minute,
                "budget_s": request.budget_s,
            },
        )
        edges_taken: list[int] = []
        prev_node: int | None = None
        prev_edge: int | None = None
        since_poi_edges: set[int] = set()
        done = False
        info: dict[str, Any] = {}
        while not done:
            request.check_cancelled()
            mask = env.action_masks()
            if self.anti_loop:
                mask = self._refine_anti_loop_mask(
                    env,
                    mask,
                    prev_node,
                    since_poi_edges,
                    block_u_turn=block_u_turn,
                    prev_edge=prev_edge,
                )
            if deterministic:
                action_arr, _ = model.predict(obs, action_masks=mask, deterministic=True)
                action = int(action_arr)
            else:
                assert rng is not None
                action = sample_masked_action(
                    model, obs, mask, rng, temperature=temperature
                )
            old_cur = env.cur
            obs, _, terminated, truncated, info = env.step(action)
            edge_idx = int(info["edge_idx"])
            edges_taken.append(edge_idx)
            if self.anti_loop:
                prev_node = old_cur
                prev_edge = edge_idx
                if info["gained_score"] > 0.0:
                    since_poi_edges.clear()
                else:
                    since_poi_edges.add(edge_idx)
            done = terminated or truncated

        if not info.get("success"):
            return None
        return self._evaluate_walk(
            env.g,
            start_node,
            end_node,
            edges_taken,
            request.start_minute,
            request.budget_s,
        )

    def solve(self, context: StreetContext, request: RouteRequest) -> EdgeWalk:
        graph = context.graph
        if (
            request.start not in graph.point_by_id
            or request.end not in graph.point_by_id
        ):
            raise ValueError("Start and end must be available road points within 300 m")

        start_node, _ = graph.point_by_id[request.start]
        end_node, _ = graph.point_by_id[request.end]
        direct = float(graph.to_target(slot_of(request.start_minute), end_node)[start_node])
        if not math.isfinite(direct) or direct > request.budget_s + 1e-6:
            raise NoRoadRouteError("No directed route found within the time budget")

        model = self.model
        if model is None:
            from backend.core.ppo.policy import StreetPPOModel

            model = StreetPPOModel.load(self.checkpoint, device="cpu")
        ckpt_edge_features = infer_edge_features(model, graph.max_degree)

        env = BusRouteEnv(
            graph, max_episode_steps=self.max_steps, edge_features=ckpt_edge_features
        )
        rank = lambda w: self._walk_rank_key(graph, w, request.start_minute)
        best_walk: EdgeWalk | None = None
        best_key: Any = None

        for rollout_idx in range(self.num_rollouts):
            deterministic = rollout_idx == 0
            rng = (
                None
                if deterministic
                else np.random.default_rng(request.seed + rollout_idx)
            )
            temp = (
                1.0
                if (deterministic or self.num_rollouts <= 2)
                else 1.0
                + (self.temperature - 1.0) * (rollout_idx - 1) / (self.num_rollouts - 2)
            )
            walk = self._rollout_once(
                env,
                model,
                request,
                start_node,
                end_node,
                deterministic=deterministic,
                rng=rng,
                temperature=temp,
                block_u_turn=True,
            )
            if walk is None:
                continue
            if self.prune_cycles:
                walk, cand_key = self._prune_zero_poi_cycles(
                    graph,
                    walk,
                    request.start_minute,
                    request.budget_s,
                    rank_fn=rank,
                )
            else:
                cand_key = rank(walk)
            if best_walk is None or cand_key > best_key:
                best_walk, best_key = walk, cand_key

        if best_walk is None:
            raise ValueError(
                "PPO route did not reach the destination within the time budget"
            )
        return best_walk


def infer_route(
    nodes_path: str | Path,
    edges_path: str | Path,
    widths_path: str | Path,
    points: Sequence[dict[str, Any]],
    start: str,
    end: str,
    checkpoint: str | Path,
    *,
    budget_min: float = 240.0,
    start_minute: int = 480,
    seed: int = 0,
    num_rollouts: int = 1,
    prune_cycles: bool = True,
    anti_loop: bool = True,
    temperature: float = 1.35,
    cancelled: Callable[[], bool] = _never_cancelled,
    reduced_dir: Path = REDUCED_GRAPH_DIR,
    use_reduced: bool = True,
    graph: GraphData | None = None,
    model: StreetPPOModel | None = None,
    orig_coords: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run street-level PPO inference and return a ``RouteSnapshot`` dictionary."""
    request = RouteRequest(
        start=start,
        end=end,
        budget_min=budget_min,
        start_minute=start_minute,
        seed=seed,
        cancelled=cancelled,
    )
    solver = StreetPPOSolver(
        checkpoint,
        model=model,
        num_rollouts=num_rollouts,
        prune_cycles=prune_cycles,
        anti_loop=anti_loop,
        temperature=temperature,
    )
    context = (
        StreetContext(graph=graph, orig_coords=orig_coords)
        if graph is not None
        else None
    )
    data = (
        None
        if context is not None
        else RoadDatasetSpec.from_raw(
            nodes_path,
            edges_path,
            widths_path,
            points,
            reduced_dir=reduced_dir,
            use_reduced=use_reduced,
        )
    )
    return solver.solve_snapshot(request, data=data, context=context)


def find_route(
    nodes_path: str | Path,
    edges_path: str | Path,
    widths_path: str | Path,
    points: Sequence[PointMetadata],
    start: str,
    end: str,
    cancelled: Callable[[], bool] = _never_cancelled,
    *,
    algorithm: AlgorithmName = "ppo",
    budget_min: float = 240.0,
    departure: str = "08:00",
    seed: int = 0,
    checkpoint: str | Path | None = None,
) -> RouteSnapshot:
    """Solve a time-budgeted route using street-level PPO or the Dijkstra fastest-path baseline."""
    request = RouteRequest.from_departure(
        start,
        end,
        budget_min,
        departure=departure,
        seed=seed,
        cancelled=cancelled,
    )
    data = RoadDatasetSpec.from_raw(
        nodes_path,
        edges_path,
        widths_path,
        points,
        reduced_dir=REDUCED_GRAPH_DIR,
        use_reduced=True,
    )
    if algorithm == "ppo":
        if not checkpoint:
            raise ValueError("Choose a trained checkpoint for the PPO solver")
        return cast(
            "RouteSnapshot",
            StreetPPOSolver(checkpoint).solve_snapshot(request, data=data),
        )
    if algorithm == "dijkstra":
        return cast(
            "RouteSnapshot",
            StreetDijkstraSolver().solve_snapshot(request, data=data),
        )
    raise ValueError(f"Unsupported algorithm: {algorithm}")
