"""Gymnasium MDP environment for street-level PPO tour-bus routing on the Da Nang road graph."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from backend.core.config.paths import (
    BASE_GRAPH_DIR,
    PARAMS_FILE,
    REDUCED_GRAPH_DIR,
    RING_FILE,
    WIDTHS_FILE,
)
from backend.core.config.restrictions import compute_banned_edges, load_ring_polygon
from backend.core.config.road_classes import (
    BAN_SLOTS,
    DEFAULT_WIDTH_M,
    GROUP_OF,
    MAX_WIDTH_NORM_M,
    NARROW_WIDTH_M,
    SLOTS,
)
from backend.core.graph.loader import (
    configured_points,
    load_orig_coords,
    road_widths,
    snap_points,
)
from backend.core.utils.geo import decode_polyline, normalize_road_name
from backend.core.utils.timeslots import slot_of

# Per-edge and global observation dimensions.
LEGACY_EDGE_FEATURES = 13
EDGE_FEATURES = 15
GLOBAL_FEATURES = 8


def infer_edge_features(model: Any, max_degree: int) -> int:
    """Infer per-edge feature count (13 or 15) from a loaded checkpoint's observation space."""
    obs_shape = tuple(model.observation_space.shape or ())
    if len(obs_shape) != 1 or max_degree < 1:
        raise ValueError(
            f"Unsupported PPO observation shape {obs_shape} for max_degree={max_degree}"
        )
    rem = obs_shape[0] - GLOBAL_FEATURES
    if rem <= 0 or rem % max_degree != 0:
        raise ValueError(
            f"Observation shape {obs_shape} does not align with max_degree={max_degree} "
            f"and GLOBAL_FEATURES={GLOBAL_FEATURES}"
        )
    ef = rem // max_degree
    if ef not in (LEGACY_EDGE_FEATURES, EDGE_FEATURES):
        raise ValueError(
            f"Unsupported per-edge feature count {ef} "
            f"(expected {LEGACY_EDGE_FEATURES} or {EDGE_FEATURES})"
        )
    return ef


class GraphData:
    """Immutable CSR road-graph container shared read-only across environments and solvers."""

    def __init__(
        self,
        nodes: pd.DataFrame,
        edges: pd.DataFrame,
        points: list[dict[str, Any]],
        params: dict[str, Any],
        widths: dict[str, float] | None = None,
        *,
        ring_polygon: list[tuple[float, float]] | np.ndarray | None = None,
        orig_coords: np.ndarray | None = None,
    ) -> None:
        self.n = len(nodes)
        edges = edges.sort_values(["from_idx", "to_idx"], kind="stable").reset_index(
            drop=True
        )
        self.src = edges.from_idx.to_numpy(np.int64)
        self.dst = edges.to_idx.to_numpy(np.int64)
        self.length = edges.length_m.to_numpy(np.float64)
        self.via_nodes: list[str] = (
            edges["via_nodes"].fillna("").astype(str).tolist()
            if "via_nodes" in edges.columns
            else [""] * len(edges)
        )
        self.edge_geom: list[str] = (
            edges["geometry"].fillna("").astype(str).tolist()
            if "geometry" in edges.columns
            else [""] * len(edges)
        )
        self.indptr = np.r_[0, np.cumsum(np.bincount(self.src, minlength=self.n))]
        self.max_degree = int(np.diff(self.indptr).max()) if self.n > 0 else 0
        self.coords = nodes[["lon", "lat"]].to_numpy()
        self.edge_start_dir, self.edge_end_dir = self._compute_edge_tangents()

        def width_of(name: object) -> float:
            if not widths:
                return float("nan")
            values = [
                widths[n]
                for part in str(name or "").split(" | ")
                if (n := normalize_road_name(part)) in widths
            ]
            return min(values) if values else float("nan")

        if "road_name" in edges.columns:
            self.width = edges.road_name.fillna("").map(width_of).to_numpy(np.float64)
        else:
            self.width = np.full(len(edges), np.nan, dtype=np.float64)
        self.narrow = np.isfinite(self.width) & (self.width < NARROW_WIDTH_M)

        self.road_label: list[str] = []
        for row in edges.to_dict("records"):
            label = next(
                (
                    row.get(key)
                    for key in ("road_name_raw", "road_ref", "road_name")
                    if isinstance(row.get(key), str) and row[key].strip()
                ),
                "Unnamed road",
            )
            self.road_label.append(label.strip().replace(" | ", " / "))

        # Edges deep inside the central ring are banned for >30-seat buses in BAN_SLOTS.
        self.edge_banned = compute_banned_edges(
            self.coords,
            self.src,
            self.dst,
            self.road_label,
            ring_polygon,
            via_nodes=self.via_nodes,
            orig_coords_lonlat=orig_coords,
        )

        classes = (
            edges["road_class"]
            if "road_class" in edges.columns
            else pd.Series("residential", index=edges.index)
        )
        group = classes.map(lambda c: GROUP_OF.get(c, "local"))
        self.time = {
            s: self.length * group.map(params["s_per_m"][s]).to_numpy() for s in SLOTS
        }

        self._rev: dict[str, csr_matrix] = {}
        for s in SLOTS:
            if s in BAN_SLOTS and self.edge_banned.any():
                keep = ~self.edge_banned
                df_s = pd.DataFrame(
                    {"u": self.src[keep], "v": self.dst[keep], "t": self.time[s][keep]}
                )
            else:
                df_s = pd.DataFrame({"u": self.src, "v": self.dst, "t": self.time[s]})
            best = df_s.groupby(["u", "v"], as_index=False).t.min()
            self._rev[s] = csr_matrix((best.t, (best.v, best.u)), shape=(self.n, self.n))
        self._to_target: dict[tuple[str, int], np.ndarray] = {}

        snapped, _, _ = snap_points(nodes.reset_index(drop=True), points)
        self.point_by_id: dict[str, tuple[int, str]] = {
            p["id"]: (int(snapped[p["id"]]), str(p["name"]))
            for p in points
            if p["id"] in snapped
        }
        self.hubs = [
            snapped[p["id"]]
            for p in points
            if p["kind"] == "hub" and p["id"] in snapped
        ]
        self.hub_names: dict[int, str] = {
            snapped[p["id"]]: p["name"]
            for p in points
            if p["kind"] == "hub" and p["id"] in snapped
        }
        poi = [p for p in points if p["kind"] == "poi" and p["id"] in snapped]
        self.poi_ids = [p["id"] for p in poi]
        self.poi_names = [p["name"] for p in poi]
        self.poi_by_id = {p["id"]: i for i, p in enumerate(poi)}
        self.poi_node = np.array([snapped[p["id"]] for p in poi], dtype=np.int64)
        self.poi_score = np.array([float(p["score"]) for p in poi])
        self.pois_at: dict[int, list[int]] = {}
        for i, node in enumerate(self.poi_node):
            self.pois_at.setdefault(int(node), []).append(i)

        unique_nodes, inv = np.unique(self.poi_node, return_inverse=True)
        self._unique_poi_nodes: np.ndarray = unique_nodes.astype(np.int64, copy=False)
        unique_masks = [0] * len(self._unique_poi_nodes)
        for poi_idx, u_idx in enumerate(inv):
            unique_masks[int(u_idx)] |= 1 << poi_idx
        self._unique_poi_masks: tuple[int, ...] = tuple(unique_masks)
        self._poi_dist_table: dict[str, np.ndarray] = {}

    @classmethod
    def load(
        cls,
        directory: Path = REDUCED_GRAPH_DIR,
        widths_path: Path | None = WIDTHS_FILE,
        *,
        full_graph: bool = False,
        enforce_ring_ban: bool = True,
    ) -> GraphData:
        """Load the reduced (44.6k-node) or full (93.8k-node) road graph with speed params, widths, and ring ban."""
        if full_graph:
            nodes = pd.read_parquet(BASE_GRAPH_DIR / "nodes_base.parquet")
            edges = pd.read_parquet(BASE_GRAPH_DIR / "edges_base.parquet")
            orig_coords = None
        else:
            nodes = pd.read_parquet(directory / "nodes_reduced.parquet")
            edges = pd.read_parquet(directory / "edges_reduced.parquet")
            orig_coords = load_orig_coords()
        params = json.loads(Path(PARAMS_FILE).read_text(encoding="utf-8"))
        widths = (
            road_widths(widths_path)
            if widths_path is not None and Path(widths_path).exists()
            else None
        )
        ring_poly = (
            load_ring_polygon(RING_FILE)[0]
            if enforce_ring_ban and RING_FILE.is_file()
            else None
        )
        return cls(
            nodes,
            edges,
            configured_points(),
            params,
            widths=widths,
            ring_polygon=ring_poly,
            orig_coords=orig_coords,
        )

    def node_label(self, node: int) -> str:
        """Return a readable display name for ``node`` (POI name, hub name, or Node #id)."""
        if node in self.pois_at:
            return " / ".join(self.poi_names[i] for i in self.pois_at[node])
        if node in self.hub_names:
            return self.hub_names[node]
        return f"Node #{node}"

    def to_target(self, slot: str, target: int) -> np.ndarray:
        """Shortest travel time (seconds) from every node to ``target`` in ``slot`` (memoized)."""
        key = (slot, target)
        if key not in self._to_target:
            self._to_target[key] = dijkstra(
                self._rev[slot], directed=True, indices=target
            )
        return self._to_target[key]

    def to_nearest(self, slot: str, nodes: np.ndarray) -> np.ndarray:
        """Shortest travel time (seconds) from every node to the nearest node in ``nodes``."""
        if len(nodes) == 0:
            return np.full(self.n, np.inf)
        return dijkstra(self._rev[slot], directed=True, indices=nodes, min_only=True)

    def _compute_edge_tangents(self) -> tuple[np.ndarray, np.ndarray]:
        """Precompute unit start/end tangent vectors ``(E, 2)`` in metres for U-turn checks."""
        m = len(self.src)
        start_dir = np.zeros((m, 2), dtype=np.float64)
        end_dir = np.zeros((m, 2), dtype=np.float64)
        if m == 0:
            return start_dir, end_dir
        cos_lat = math.cos(math.radians(float(self.coords[:, 1].mean())))
        sx = 111320.0 * cos_lat
        sy = 111320.0
        u_xy = self.coords[self.src]
        v_xy = self.coords[self.dst]
        dx = (v_xy[:, 0] - u_xy[:, 0]) * sx
        dy = (v_xy[:, 1] - u_xy[:, 1]) * sy
        norm = np.hypot(dx, dy)
        ok = norm > 1e-6
        start_dir[ok, 0] = dx[ok] / norm[ok]
        start_dir[ok, 1] = dy[ok] / norm[ok]
        end_dir[ok] = start_dir[ok]
        for e, graw in enumerate(self.edge_geom):
            if not graw:
                continue
            pts = decode_polyline(graw)
            if len(pts) < 2:
                continue
            p0 = pts[0]
            for p1 in pts[1:]:
                vx, vy = (p1[0] - p0[0]) * sx, (p1[1] - p0[1]) * sy
                vn = math.hypot(vx, vy)
                if vn > 0.5:
                    start_dir[e, 0], start_dir[e, 1] = vx / vn, vy / vn
                    break
            q1 = pts[-1]
            for q0 in reversed(pts[:-1]):
                vx, vy = (q1[0] - q0[0]) * sx, (q1[1] - q0[1]) * sy
                vn = math.hypot(vx, vy)
                if vn > 0.5:
                    end_dir[e, 0], end_dir[e, 1] = vx / vn, vy / vn
                    break
        return start_dir, end_dir

    def is_u_turn(
        self, prev_edge: int | None, next_edge: int, prev_node: int | None = None
    ) -> bool:
        """Return True if taking ``next_edge`` immediately reverses direction (>= 150 deg or backtrack)."""
        if prev_node is not None and int(self.dst[next_edge]) == prev_node:
            return True
        if prev_edge is not None:
            if int(self.dst[next_edge]) == int(self.src[prev_edge]):
                return True
            dot = float(
                self.edge_end_dir[prev_edge, 0] * self.edge_start_dir[next_edge, 0]
                + self.edge_end_dir[prev_edge, 1] * self.edge_start_dir[next_edge, 1]
            )
            if dot <= -0.8660254:  # cos(150 deg)
                return True
        return False

    def poi_distance_table(self, slot: str) -> np.ndarray:
        """C-contiguous ``(n, U)`` reverse-Dijkstra distance matrix to all unique POI nodes."""
        table = self._poi_dist_table.get(slot)
        if table is None:
            if len(self._unique_poi_nodes) == 0:
                table = np.empty((self.n, 0), dtype=np.float64)
            else:
                raw = dijkstra(
                    self._rev[slot], directed=True, indices=self._unique_poi_nodes
                )
                if raw.ndim == 1:
                    raw = raw[np.newaxis, :]
                table = np.ascontiguousarray(raw.T)
            self._poi_dist_table[slot] = table
        return table

    def active_poi_rows(self, collected_mask: int, end_node: int) -> np.ndarray:
        """Column indices in ``poi_distance_table`` for uncollected intermediate POI nodes."""
        rows = [
            idx
            for idx, mask in enumerate(self._unique_poi_masks)
            if (mask & ~collected_mask) and int(self._unique_poi_nodes[idx]) != end_node
        ]
        return np.asarray(rows, dtype=np.int64)

    def active_poi_rows_and_scores(
        self, collected_mask: int, end_node: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(active_rows, scores)`` for uncollected intermediate POI nodes."""
        rows: list[int] = []
        scores: list[float] = []
        for idx, mask in enumerate(self._unique_poi_masks):
            node = int(self._unique_poi_nodes[idx])
            remaining = mask & ~collected_mask
            if remaining and node != end_node:
                rows.append(idx)
                scores.append(
                    sum(
                        float(self.poi_score[p_idx])
                        for p_idx in self.pois_at.get(node, ())
                        if remaining & (1 << p_idx)
                    )
                )
        return np.asarray(rows, dtype=np.int64), np.asarray(scores, dtype=np.float64)

    def nearest_poi_at(
        self,
        slot: str,
        nodes: int | np.ndarray,
        active_rows: np.ndarray,
    ) -> float | np.ndarray:
        """Fast point-wise lookup of travel time to the nearest active intermediate POI."""
        table = self.poi_distance_table(slot)
        if np.ndim(nodes) == 0:
            if len(active_rows) == 0:
                return float("inf")
            return float(table[int(nodes), active_rows].min())
        node_arr = np.asarray(nodes, dtype=np.int64)
        if len(active_rows) == 0:
            return np.full(len(node_arr), np.inf, dtype=np.float64)
        return table[node_arr][:, active_rows].min(axis=1)


class BusRouteEnv(gym.Env):
    """Edge-by-edge time-budgeted tour-bus orienteering environment with action masking."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        graph: GraphData,
        *,
        edge_features: int = EDGE_FEATURES,
        max_episode_steps: int = 1000,
        budget_factor: tuple[float, float] = (1.2, 6.0),
        min_extra_min: float = 10.0,
        max_extra_min: float = 60.0,
        max_budget_min: float = 240.0,
        include_hubs: bool = True,
        time_penalty: float = 0.01,
        progress_coef: float = 0.02,
        revisit_penalty: float = 0.02,
        u_turn_penalty: float = 0.0,
        narrow_penalty: float = 1.0,
        unknown_width_penalty: float = 0.05,
        ban_penalty: float = 10.0,
        success_bonus: float = 1.0,
        fail_penalty: float = 5.0,
        safety_margin: float = 1.05,
    ) -> None:
        super().__init__()
        if edge_features not in (LEGACY_EDGE_FEATURES, EDGE_FEATURES):
            raise ValueError(
                f"edge_features must be {LEGACY_EDGE_FEATURES} or {EDGE_FEATURES}, got {edge_features}"
            )
        self.g = graph
        self.edge_features = int(edge_features)
        self.K = graph.max_degree
        self.max_steps = max_episode_steps
        self.budget_factor = budget_factor
        self.min_extra_s = min_extra_min * 60.0
        self.max_extra_s = max(max_extra_min, min_extra_min) * 60.0
        self.max_budget_s = max_budget_min * 60.0
        self.include_hubs = include_hubs
        self.time_penalty, self.progress_coef = time_penalty, progress_coef
        self.revisit_penalty = revisit_penalty
        self.u_turn_penalty = u_turn_penalty
        self.narrow_penalty = narrow_penalty
        self.unknown_width_penalty = unknown_width_penalty
        self.ban_penalty = ban_penalty
        self.success_bonus = success_bonus
        self.fail_penalty, self.margin = fail_penalty, safety_margin

        size = self.K * self.edge_features + GLOBAL_FEATURES
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(size,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.K)

    def _resolve_endpoint(self, value: int | str) -> tuple[int, str]:
        if isinstance(value, str):
            return self.g.point_by_id[value]
        node = int(value)
        return node, self.g.node_label(node)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        rng, g = self.np_random, self.g
        opt = options or {}
        self.start_minute = int(opt.get("start_minute", rng.integers(6 * 60, 20 * 60)))
        self.slot0 = slot_of(self.start_minute)

        if opt.get("start") is not None and opt.get("end") is not None:
            a, self.start_name = self._resolve_endpoint(opt["start"])
            b, self.end_name = self._resolve_endpoint(opt["end"])
        else:
            candidates = (
                list(g.point_by_id.values())
                if self.include_hubs and len(g.point_by_id) >= 2
                else [
                    (int(g.poi_node[i]), g.poi_names[i])
                    for i in range(len(g.poi_node))
                ]
            )
            distinct_nodes = {node for node, _ in candidates}
            chosen: tuple[int, str, int, str] | None = None
            if len(distinct_nodes) >= 2:
                for _ in range(48):
                    si, ei = (
                        int(x) for x in rng.choice(len(candidates), size=2, replace=False)
                    )
                    an, aname = candidates[si]
                    bn, bname = candidates[ei]
                    if an != bn and math.isfinite(float(g.to_target(self.slot0, bn)[an])):
                        chosen = (an, aname, bn, bname)
                        break
            if chosen is None:
                pts = list(g.point_by_id.values())
                pairs = [
                    (an, aname, bn, bname)
                    for an, aname in pts
                    for bn, bname in pts
                    if an != bn and math.isfinite(float(g.to_target(self.slot0, bn)[an]))
                ]
                if not pairs:
                    raise ValueError(
                        "No connected start/destination point pairs found on the road graph"
                    )
                chosen = pairs[int(rng.integers(len(pairs)))]
            a, self.start_name, b, self.end_name = chosen

        direct = float(g.to_target(self.slot0, b)[a])
        if not math.isfinite(direct):
            direct = float(g.to_target("morning", b)[a])
        if "budget_s" in opt and opt["budget_s"] is not None:
            self.budget = float(opt["budget_s"])
        else:
            factor = float(rng.uniform(*self.budget_factor))
            extra_s = float(rng.uniform(self.min_extra_s, self.max_extra_s))
            sampled = direct * factor + extra_s
            min_budget = max(direct * 1.15, 15.0 * 60.0)
            hi_budget = max(self.max_budget_s, min_budget)
            self.budget = float(np.clip(sampled, min_budget, hi_budget))

        self.cur, self.target, self.origin = a, b, a
        self.elapsed, self.steps, self.score = 0.0, 0, 0.0
        self.narrow_m, self.unknown_width_m, self.banned_m = 0.0, 0.0, 0.0
        self.visited = {a}
        self._prev_node: int | None = None
        self._just_collected_poi: bool = False
        self._edge_visits: dict[int, int] = {}
        self.collected = np.zeros(len(g.poi_node), dtype=bool)
        self._collected_mask = 0
        self._collect_here(a)
        self._refresh_poi_field()
        return self._observe(), {
            "start": a,
            "end": b,
            "start_name": self.start_name,
            "end_name": self.end_name,
            "budget_min": self.budget / 60.0,
        }

    def _slot(self) -> str:
        return slot_of((self.start_minute + int(self.elapsed // 60)) % 1440)

    def _collect_here(self, node: int) -> float:
        gained = 0.0
        for i in self.g.pois_at.get(node, ()):
            if not self.collected[i]:
                self.collected[i] = True
                self._collected_mask |= 1 << i
                gained += float(self.g.poi_score[i])
        self.score += gained
        return gained

    def _refresh_poi_field(self) -> None:
        self._active_rows, self._active_scores = self.g.active_poi_rows_and_scores(
            self._collected_mask, self.target
        )

    def _candidates(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        g = self.g
        lo, hi = g.indptr[self.cur], g.indptr[self.cur + 1]
        edges = np.arange(lo, hi)
        slot = self._slot()
        t = g.time[slot][edges]
        to = g.dst[edges]
        back = g.to_target(slot, self.target)[to]
        is_ban = slot in BAN_SLOTS
        allowed = (~g.edge_banned[edges]) if is_ban else np.ones(len(edges), dtype=bool)
        slack = self.budget - self.elapsed - t - back * self.margin
        valid = allowed & np.isfinite(back) & (slack >= 0)
        if len(edges) > 0 and not valid.any():
            valid = np.zeros(len(edges), dtype=bool)
            legal_fin = allowed & np.isfinite(back)
            if legal_fin.any():
                cand_cost = np.where(legal_fin, t + back, np.inf)
                valid[int(np.argmin(cand_cost))] = True
            else:
                # Only reached if the bus is already trapped inside the ring when a ban slot starts.
                fallback_back = g.to_target("morning", self.target)[to]
                valid[int(np.argmin(t + fallback_back))] = True
        return edges, t, to, back, valid

    def _observe(self) -> np.ndarray:
        g, K = self.g, self.K
        edges, t, to, back, valid = self._candidates()
        slot = self._slot()
        here_back = float(g.to_target(slot, self.target)[self.cur])
        if not math.isfinite(here_back):
            here_back = float(g.to_target("morning", self.target)[self.cur])
        safe_back = np.where(np.isfinite(back), back, here_back)
        n = len(edges)
        remain = max(self.budget - self.elapsed, 0.0)

        poi_table = g.poi_distance_table(slot)
        if len(self._active_rows) > 0 and n > 0:
            here_dists = poi_table[self.cur, self._active_rows]
            to_dists = poi_table[to][:, self._active_rows]
            here_poi = float(here_dists.min())
            nearest_to_idx = np.argmin(to_dists, axis=1)
            poi_to = to_dists[np.arange(n), nearest_to_idx]
            nearest_poi_score_to = np.where(
                np.isfinite(poi_to), self._active_scores[nearest_to_idx], 0.0
            )
            score_scale = np.maximum(self._active_scores / 5.0, 0.25)
            here_cluster_pot = float((here_dists / score_scale).min())
            cluster_pot_to = (to_dists / score_scale[None, :]).min(axis=1)
        elif len(self._active_rows) > 0:
            here_dists = poi_table[self.cur, self._active_rows]
            here_poi = float(here_dists.min())
            poi_to = np.empty(0, dtype=np.float64)
            nearest_poi_score_to = np.empty(0, dtype=np.float64)
            score_scale = np.maximum(self._active_scores / 5.0, 0.25)
            here_cluster_pot = float((here_dists / score_scale).min())
            cluster_pot_to = np.empty(0, dtype=np.float64)
        else:
            here_poi = float("inf")
            poi_to = np.full(n, np.inf, dtype=np.float64)
            nearest_poi_score_to = np.zeros(n, dtype=np.float64)
            here_cluster_pot = float("inf")
            cluster_pot_to = np.full(n, np.inf, dtype=np.float64)

        denom_t = np.maximum(t, 1e-6)
        both_poi = np.isfinite(here_poi) & np.isfinite(poi_to)
        safe_here_poi = here_poi if math.isfinite(here_poi) else 0.0
        safe_poi_to = np.where(both_poi, poi_to, 0.0)
        gain = np.where(both_poi, (safe_here_poi - safe_poi_to) / denom_t, 0.0)

        both_cluster = np.isfinite(here_cluster_pot) & np.isfinite(cluster_pot_to)
        safe_here_cluster = (
            here_cluster_pot if math.isfinite(here_cluster_pot) else 0.0
        )
        safe_cluster_to = np.where(both_cluster, cluster_pot_to, 0.0)
        cluster_gain = np.where(
            both_cluster, (safe_here_cluster - safe_cluster_to) / denom_t, 0.0
        )

        feat = np.zeros((K, self.edge_features), dtype=np.float32)
        feat[:n, 0] = valid
        feat[:n, 1] = np.minimum(g.length[edges] / 1000.0, 5.0)
        feat[:n, 2] = np.minimum(t / 600.0, 5.0)
        feat[:n, 3] = np.clip((here_back - safe_back) / denom_t, -1, 1)
        feat[:n, 4] = np.clip(gain, -1, 1)
        for j in range(n):
            feat[j, 5] = (
                sum(
                    g.poi_score[i]
                    for i in g.pois_at.get(int(to[j]), ())
                    if not self.collected[i]
                )
                / 5.0
            )
        feat[:n, 6] = [int(v) in self.visited for v in to]
        feat[:n, 7] = g.narrow[edges].astype(np.float32)
        w = g.width[edges]
        feat[:n, 8] = np.where(
            np.isfinite(w),
            np.clip(w / MAX_WIDTH_NORM_M, 0.0, 1.0),
            DEFAULT_WIDTH_M / MAX_WIDTH_NORM_M,
        ).astype(np.float32)
        feat[:n, 9] = (~np.isfinite(w)).astype(np.float32)
        feat[:n, 10] = np.clip(
            (remain - t - safe_back * self.margin) / max(self.budget, 1e-6), -1.0, 1.0
        )
        feat[:n, 11] = np.clip(nearest_poi_score_to / 5.0, 0.0, 2.0)
        feat[:n, 12] = np.clip(cluster_gain, -1.0, 1.0)
        if self.edge_features >= 15 and n > 0:
            prev_node = self._prev_node
            feat[:n, 13] = [
                1.0 if (prev_node is not None and int(to[j]) == prev_node) else 0.0
                for j in range(n)
            ]
            feat[:n, 14] = [
                min(self._edge_visits.get(int(edges[j]), 0) / 3.0, 1.0)
                for j in range(n)
            ]

        tod = 2 * math.pi * ((self.start_minute + self.elapsed / 60) % 1440) / 1440
        glob = np.array(
            [
                remain / self.budget,
                np.clip((remain - here_back) / self.budget, 0, 1),
                np.clip(here_back / self.budget, 0, 1),
                math.sin(tod),
                math.cos(tod),
                np.clip(here_poi / self.budget, 0, 1)
                if math.isfinite(here_poi)
                else 1.0,
                self.collected.mean() if len(self.collected) > 0 else 0.0,
                self.steps / self.max_steps,
            ],
            dtype=np.float32,
        )
        mask = np.zeros(K, dtype=bool)
        mask[:n] = valid
        self._mask, self._cand = mask, (edges, t, to)
        return np.concatenate([feat.ravel(), glob])

    def action_masks(self) -> np.ndarray:
        """Return boolean action mask of length ``K`` for ``MaskablePPO``."""
        return self._mask

    def _width_reward(self, edge_idx: int) -> float:
        """Non-positive road-width shaping reward (penalizes narrow < 5.5 m and unknown widths)."""
        length_km = float(self.g.length[edge_idx]) / 1000.0
        w = float(self.g.width[edge_idx])
        if math.isfinite(w):
            if w < NARROW_WIDTH_M:
                return (
                    -self.narrow_penalty
                    * length_km
                    * (1.0 + (NARROW_WIDTH_M - w) / NARROW_WIDTH_M)
                )
            return 0.0
        return -self.unknown_width_penalty * length_km

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = int(action)
        if action >= len(self._cand[0]) or not self._mask[action]:
            raise ValueError(f"Invalid masked action: {action}")
        edges, t, to = self._cand
        valid_count = int(self._mask.sum())
        degree = len(edges)
        prev = self.cur
        edge_idx = int(edges[action])
        dt, nxt = float(t[action]), int(to[action])

        cur_slot = self._slot()
        old_here = float(self.g.nearest_poi_at(cur_slot, prev, self._active_rows))
        old_nxt = float(self.g.nearest_poi_at(cur_slot, nxt, self._active_rows))
        shaping = 0.0
        if math.isfinite(old_here) and math.isfinite(old_nxt):
            shaping = self.progress_coef * (old_here - old_nxt) / 60.0

        width_reward = self._width_reward(edge_idx)
        edge_len = float(self.g.length[edge_idx])
        edge_w = float(self.g.width[edge_idx])
        if math.isfinite(edge_w):
            if edge_w < NARROW_WIDTH_M:
                self.narrow_m += edge_len
        else:
            self.unknown_width_m += edge_len

        banned_now = bool(cur_slot in BAN_SLOTS and self.g.edge_banned[edge_idx])
        if banned_now:
            self.banned_m += edge_len

        reward = -self.time_penalty * dt / 60.0 + shaping + width_reward
        if banned_now:
            reward -= self.ban_penalty
        if nxt in self.visited:
            reward -= self.revisit_penalty
        if self._prev_node is not None and nxt == self._prev_node:
            reward -= self.u_turn_penalty
        self._edge_visits[edge_idx] = self._edge_visits.get(edge_idx, 0) + 1
        self.visited.add(nxt)
        self.elapsed += dt
        self.steps += 1
        self.cur = nxt

        new_pois = [
            self.g.poi_names[i]
            for i in self.g.pois_at.get(nxt, ())
            if not self.collected[i]
        ]
        gained = self._collect_here(nxt)
        self._prev_node = prev
        self._just_collected_poi = gained > 0.0
        reward += gained
        if gained > 0:
            self._refresh_poi_field()

        arrived = nxt == self.target
        late = self.elapsed > self.budget + 1e-6
        terminated = arrived or late
        truncated = (not terminated) and self.steps >= self.max_steps
        success = arrived and not late
        if success:
            reward += self.success_bonus
        elif terminated or truncated:
            reward -= self.fail_penalty

        info: dict[str, Any] = {
            "step": self.steps,
            "edge_idx": edge_idx,
            "from_node": prev,
            "to_node": nxt,
            "from_label": self.g.node_label(prev),
            "to_label": self.g.node_label(nxt),
            "road_name": self.g.road_label[edge_idx],
            "length_m": edge_len,
            "width_m": None if not math.isfinite(edge_w) else edge_w,
            "narrow": bool(self.g.narrow[edge_idx]),
            "banned": banned_now,
            "dt_s": dt,
            "gained_score": gained,
            "new_pois": new_pois,
            "width_reward": width_reward,
            "reward": float(reward),
            "elapsed_min": self.elapsed / 60.0,
            "budget_min": self.budget / 60.0,
            "valid_actions": valid_count,
            "degree": degree,
            "action": action,
        }
        if terminated or truncated:
            info.update(
                {
                    "score": self.score,
                    "success": float(success),
                    "pois": int(self.collected.sum()),
                    "start": self.origin,
                    "end": self.target,
                    "start_name": self.start_name,
                    "end_name": self.end_name,
                    "narrow_m": self.narrow_m,
                    "unknown_width_m": self.unknown_width_m,
                    "banned_m": self.banned_m,
                }
            )
        return self._observe(), float(reward), terminated, truncated, info
