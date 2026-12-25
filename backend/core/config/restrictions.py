"""Da Nang rush-hour central-ring ban rules (CV 4883/2019 & CV 1710/2022) and geometry helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.core.config.paths import RING_FILE

# Regulation CV 4883/UBND-SGTVT (19/07/2019): passenger vehicles > 30 seats banned in central ring.
BAN_WINDOWS: tuple[tuple[str, str], ...] = (("10:30", "12:00"), ("16:30", "19:00"))

# Boundary roads on the polygon perimeter (<= 25 m) remain allowed.
RING_EDGE_BAND_M: float = 25.0

# Regulation CV 1710/UBND-SGTVT (04/2022): allowed tourist-bus corridor through the ring.
ALLOWED_CORRIDORS: tuple[str, ...] = (
    "duy tân",
    "nguyễn văn trỗi",
    "trần thị lý",
)
CORRIDOR_BAND_M: float = 30.0


def load_ring_polygon(
    path: str | Path = RING_FILE,
) -> tuple[list[tuple[float, float]], dict[str, Any]]:
    """Read the central-ring GeoJSON polygon as ``(lat, lon)`` vertices and metadata."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))["features"][0]
    polygon = data["geometry"]["coordinates"][0]
    return [(float(lat), float(lon)) for lon, lat in polygon], dict(
        data.get("properties", {})
    )


def load_ring_geojson(path: str | Path = RING_FILE) -> dict[str, Any]:
    """Read the raw central-ring GeoJSON FeatureCollection for map display."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def points_in_polygon(pts: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting inclusion test for ``(N, 2)`` ``(lat, lon)`` points."""
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    if len(pts) == 0 or len(ring) < 3:
        return np.zeros(len(pts), dtype=bool)
    lat, lon = pts[:, 0:1], pts[:, 1:2]
    a, b = ring, np.roll(ring, -1, axis=0)
    cond = (a[:, 0] > lat) != (b[:, 0] > lat)
    with np.errstate(divide="ignore", invalid="ignore"):
        xc = a[:, 1] + (lat - a[:, 0]) * (b[:, 1] - a[:, 1]) / (b[:, 0] - a[:, 0])
    return ((cond & (lon < xc)).sum(axis=1) % 2) == 1


def dist_to_segments_m(
    pts: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray, *, chunk: int = 20000
) -> np.ndarray:
    """Vectorized point-to-segment distance in metres for ``(N, 2)`` ``(lat, lon)`` points."""
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    if len(pts) == 0:
        return np.empty(0, dtype=np.float64)
    if len(seg_a) == 0:
        return np.full(len(pts), np.inf, dtype=np.float64)
    out = np.empty(len(pts), dtype=np.float64)
    for start in range(0, len(pts), chunk):
        p = pts[start : start + chunk]
        kx = (111320.0 * np.cos(np.radians(p[:, 0])))[:, None]
        ax, ay = (seg_a[:, 1] - p[:, 1:2]) * kx, (seg_a[:, 0] - p[:, 0:1]) * 110540.0
        bx, by = (seg_b[:, 1] - p[:, 1:2]) * kx, (seg_b[:, 0] - p[:, 0:1]) * 110540.0
        dx, dy = bx - ax, by - ay
        length_sq = dx * dx + dy * dy
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.clip(
                np.where(length_sq > 0.0, -(ax * dx + ay * dy) / length_sq, 0.0),
                0.0,
                1.0,
            )
        out[start : start + chunk] = np.hypot(ax + t * dx, ay + t * dy).min(axis=1)
    return out


def points_deep_in_ring(
    pts: np.ndarray,
    ring: np.ndarray,
    corridors: np.ndarray | None = None,
    *,
    edge_band_m: float = RING_EDGE_BAND_M,
    corridor_band_m: float = CORRIDOR_BAND_M,
) -> np.ndarray:
    """Return boolean mask of points strictly inside ``ring`` and outside allowed bands/corridors."""
    pts_arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    inside = points_in_polygon(pts_arr, ring)
    idx = np.flatnonzero(inside)
    if len(idx) == 0:
        return inside
    sub = pts_arr[idx]
    far_from_edge = (
        dist_to_segments_m(sub, ring, np.roll(ring, -1, axis=0)) > edge_band_m
    )
    if corridors is not None and len(corridors) > 0:
        far_from_corr = (
            dist_to_segments_m(sub, corridors[:, 0], corridors[:, 1]) > corridor_band_m
        )
        inside[idx] = far_from_edge & far_from_corr
    else:
        inside[idx] = far_from_edge
    return inside


def corridor_segments_from_graph(
    coords_lonlat: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    road_labels: list[str],
    ring: np.ndarray,
    *,
    allowed_corridors: tuple[str, ...] = ALLOWED_CORRIDORS,
) -> np.ndarray:
    """Extract ``(M, 2, 2)`` ``(lat, lon)`` segments of allowed corridor roads near ``ring``."""
    if len(src) == 0 or len(ring) < 3 or not allowed_corridors:
        return np.zeros((0, 2, 2), dtype=np.float64)
    min_lat, max_lat = float(ring[:, 0].min()) - 0.01, float(ring[:, 0].max()) + 0.01
    min_lon, max_lon = float(ring[:, 1].min()) - 0.01, float(ring[:, 1].max()) + 0.01
    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for u, v, name in zip(src, dst, road_labels):
        low = name.lower()
        if not any(c in low for c in allowed_corridors):
            continue
        a_lat, a_lon = float(coords_lonlat[u, 1]), float(coords_lonlat[u, 0])
        if min_lat <= a_lat <= max_lat and min_lon <= a_lon <= max_lon:
            b_lat, b_lon = float(coords_lonlat[v, 1]), float(coords_lonlat[v, 0])
            segs.append(((a_lat, a_lon), (b_lat, b_lon)))
    return np.asarray(segs, dtype=np.float64) if segs else np.zeros((0, 2, 2), dtype=np.float64)


def compute_banned_edges(
    coords_lonlat: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    road_labels: list[str],
    ring_polygon: list[tuple[float, float]] | np.ndarray | None,
    *,
    via_nodes: list[str] | None = None,
    orig_coords_lonlat: np.ndarray | None = None,
    edge_band_m: float = RING_EDGE_BAND_M,
    corridor_band_m: float = CORRIDOR_BAND_M,
) -> np.ndarray:
    """Flag edges deep inside the central ring (banned for >30-seat buses in rush hours).

    Checks each edge's midpoint and—when ``via_nodes`` + ``orig_coords_lonlat`` are
    provided—any contracted intermediate road nodes so a reduced-graph chain crossing
    the central ring is never missed.
    """
    n_edges = len(src)
    if n_edges == 0 or ring_polygon is None:
        return np.zeros(n_edges, dtype=bool)
    ring = np.asarray(ring_polygon, dtype=np.float64)
    if len(ring) < 3:
        return np.zeros(n_edges, dtype=bool)

    corridors = corridor_segments_from_graph(coords_lonlat, src, dst, road_labels, ring)
    mid_lat = 0.5 * (coords_lonlat[src, 1] + coords_lonlat[dst, 1])
    mid_lon = 0.5 * (coords_lonlat[src, 0] + coords_lonlat[dst, 0])
    banned = points_deep_in_ring(
        np.column_stack([mid_lat, mid_lon]),
        ring,
        corridors,
        edge_band_m=edge_band_m,
        corridor_band_m=corridor_band_m,
    )

    # Also inspect contracted intermediate nodes near the ring bounding box.
    if via_nodes is not None and orig_coords_lonlat is not None:
        min_lat, max_lat = float(ring[:, 0].min()), float(ring[:, 0].max())
        min_lon, max_lon = float(ring[:, 1].min()), float(ring[:, 1].max())
        via_edge_ids: list[int] = []
        via_pts: list[tuple[float, float]] = []
        for e_idx, raw in enumerate(via_nodes):
            if banned[e_idx] or not raw:
                continue
            for tok in raw.split(";"):
                if not tok:
                    continue
                vid = int(tok)
                if 0 <= vid < len(orig_coords_lonlat):
                    vlon, vlat = float(orig_coords_lonlat[vid, 0]), float(
                        orig_coords_lonlat[vid, 1]
                    )
                    if min_lat <= vlat <= max_lat and min_lon <= vlon <= max_lon:
                        via_edge_ids.append(e_idx)
                        via_pts.append((vlat, vlon))
        if via_pts:
            via_deep = points_deep_in_ring(
                np.asarray(via_pts, dtype=np.float64),
                ring,
                corridors,
                edge_band_m=edge_band_m,
                corridor_band_m=corridor_band_m,
            )
            for e_idx, is_deep in zip(via_edge_ids, via_deep):
                if is_deep:
                    banned[e_idx] = True

    return banned


__all__ = [
    "ALLOWED_CORRIDORS",
    "BAN_WINDOWS",
    "CORRIDOR_BAND_M",
    "RING_EDGE_BAND_M",
    "RING_FILE",
    "compute_banned_edges",
    "corridor_segments_from_graph",
    "dist_to_segments_m",
    "load_ring_geojson",
    "load_ring_polygon",
    "points_deep_in_ring",
    "points_in_polygon",
]
