"""Road-graph table loading, POI/hub snapping, road widths, and turn instructions."""

from __future__ import annotations

import csv
import math
import re
import runpy
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from backend.core.config.paths import (
    BASE_NODES_FILE,
    CONFIGS_DIR,
    REDUCED_GRAPH_DIR,
)
from backend.core.utils.geo import normalize_road_name


class NoRoadRouteError(ValueError):
    """The supplied routing query has no feasible directed path within budget."""


def configured_points(configs_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Load configured hubs (H01-H05) and POIs (P001-P050) from ``backend/configs/``."""
    cfg_dir = Path(configs_dir) if configs_dir is not None else CONFIGS_DIR
    points: list[dict[str, Any]] = []
    for filename, variable, key in (
        ("hubs.py", "HUBS", "hub_id"),
        ("pois.py", "POIS", "poi_id"),
    ):
        for p in runpy.run_path(str(cfg_dir / filename))[variable]:
            is_poi = key == "poi_id"
            points.append(
                {
                    "id": f"P{int(p[key]):03d}" if is_poi else p[key],
                    "name": p["name"],
                    "lat": float(p["coordinates"][0]),
                    "lon": float(p["coordinates"][1]),
                    "kind": "poi" if is_poi else "hub",
                    "score": float(p.get("score", 0.0)),
                }
            )
    return points


def snap_points(
    nodes: pd.DataFrame,
    points: Sequence[dict[str, Any]],
    *,
    max_distance_m: float = 300.0,
) -> tuple[dict[str, int], dict[str, float], NDArray[np.float64]]:
    """Snap configured points to nearest road nodes within ``max_distance_m``."""
    scale = np.array(
        [111320.0 * math.cos(math.radians(float(nodes.lat.mean()))), 111320.0],
        dtype=np.float64,
    )
    xy = nodes[["lon", "lat"]].to_numpy(dtype=np.float64) * scale
    snapped: dict[str, int] = {}
    distances: dict[str, float] = {}
    for point in points:
        delta = xy - np.array([point["lon"], point["lat"]], dtype=np.float64) * scale
        squared = np.einsum("ij,ij->i", delta, delta)
        index = int(np.argmin(squared))
        dist_m = float(np.sqrt(squared[index]))
        distances[point["id"]] = dist_m
        if dist_m <= max_distance_m:
            snapped[point["id"]] = index
    return snapped, distances, scale


def parse_width_m(raw: str) -> float | None:
    """Conservatively parse a carriageway-width string in metres for a 45-seat tour bus.

    Handles single values (``"7,5"`` -> ``7.5``), dual carriageways (``"2 x 10,5"`` -> ``21.0``),
    multi-section widths (``"7,5 & 5,5"`` -> ``5.5``), and ranges (``"3,0-5,0"`` -> ``3.0``).
    Taking the minimum across sections ensures a 45-seat bus avoids narrow choke points.
    """
    text = (raw or "").strip().replace("×", "x")
    if not text:
        return None
    text = re.sub(r"(\d),(\d)", r"\1.\2", text)
    text = re.sub(r"\(.*?\)", "", text)
    vals: list[float] = []
    for part in re.split(r"&|;|,|\+|\bvà\b", text):
        part = part.strip()
        if not part:
            continue
        mul = re.match(r"^(\d+)\s*x\s*(\d+(?:\.\d+)?)$", part, flags=re.IGNORECASE) or re.match(
            r"^(\d+(?:\.\d+)?)\s*x\s*(\d+)$", part, flags=re.IGNORECASE
        )
        if mul:
            vals.append(float(mul.group(1)) * float(mul.group(2)))
            continue
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", part)]
        if len(nums) >= 2 and "-" in part:
            vals.append(min(nums))
        elif len(nums) == 1:
            vals.append(nums[0])
    valid = [v for v in vals if 0.5 <= v <= 60.0]
    return min(valid) if valid else None


def road_widths(path: str | Path) -> dict[str, float]:
    """Load conservative minimum road widths (metres) from the Da Nang road-width CSV.

    When a road has multiple width segments or multiple rows in the survey, the
    smallest positive width is kept so a 45-seat bus avoids narrow choke points.
    """
    values: defaultdict[str, list[float]] = defaultdict(list)
    with open(path, encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            name = normalize_road_name(row["Tên đường"])
            if not name:
                continue
            width = parse_width_m(row["Chiều rộng mặt (m)"])
            if width is not None:
                values[name].append(width)
    return {name: min(widths) for name, widths in values.items() if widths}


def load_orig_coords(nodes_path: str | Path = BASE_NODES_FILE) -> np.ndarray | None:
    """Load ``(lon, lat)`` coordinates of all base nodes for ``via_nodes`` geometry expansion."""
    path = Path(nodes_path)
    if not path.is_file():
        return None
    df = pd.read_parquet(path, columns=["node_idx", "lon", "lat"])
    max_idx = int(df["node_idx"].max())
    coords = np.full((max_idx + 1, 2), np.nan, dtype=np.float64)
    idx = df["node_idx"].to_numpy(dtype=np.int64)
    coords[idx, 0] = df["lon"].to_numpy(dtype=np.float64)
    coords[idx, 1] = df["lat"].to_numpy(dtype=np.float64)
    return coords


def resolve_road_tables(
    nodes_path: str | Path,
    edges_path: str | Path,
    *,
    reduced_dir: str | Path | None = None,
    use_reduced: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None]:
    """Load node/edge Parquet tables, automatically switching to the reduced graph when available."""
    nodes_p = Path(nodes_path).resolve()
    red_dir = Path(reduced_dir) if reduced_dir is not None else REDUCED_GRAPH_DIR
    base_nodes = BASE_NODES_FILE.resolve()

    if (
        use_reduced
        and nodes_p == base_nodes
        and (red_dir / "nodes_reduced.parquet").is_file()
        and (red_dir / "edges_reduced.parquet").is_file()
    ):
        return (
            pd.read_parquet(red_dir / "nodes_reduced.parquet"),
            pd.read_parquet(red_dir / "edges_reduced.parquet"),
            load_orig_coords(nodes_p),
        )

    nodes_df = pd.read_parquet(nodes_path)
    edges_df = pd.read_parquet(edges_path)
    orig_coords = None
    if (
        use_reduced
        and "via_nodes" in edges_df.columns
        and nodes_p == (red_dir / "nodes_reduced.parquet").resolve()
        and BASE_NODES_FILE.is_file()
    ):
        orig_coords = load_orig_coords(BASE_NODES_FILE)
    return nodes_df, edges_df, orig_coords


def road_instructions(
    coords: Sequence[Sequence[float]],
    details: Iterable[tuple[float, float | None, str]],
    scale: NDArray[np.float64],
    *,
    edge_geoms: Sequence[Sequence[Sequence[float]]] | None = None,
) -> list[dict[str, Any]]:
    """Group consecutive same-name road edges and estimate turn directions from node chords.

    When ``edge_geoms`` is provided (one polyline ``[[lon, lat], ...]`` per edge,
    including expanded ``via_nodes``), each instruction's ``coordinates`` preserves
    the full curved road geometry instead of straight reduced-graph chords.
    """
    steps: list[dict[str, Any]] = []
    prev_seg_coords: list[list[float]] | None = None
    for index, (length, _width, name) in enumerate(details):
        seg_coords = (
            [list(pt) for pt in edge_geoms[index]]
            if edge_geoms is not None
            else [list(coords[index]), list(coords[index + 1])]
        )
        angle = 0.0
        if index and prev_seg_coords is not None:
            incoming = (
                np.asarray(prev_seg_coords[-1]) - np.asarray(prev_seg_coords[-2])
            ) * scale
            outgoing = (np.asarray(seg_coords[1]) - np.asarray(seg_coords[0])) * scale
            if np.linalg.norm(incoming) > 1 and np.linalg.norm(outgoing) > 1:
                cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0]
                angle = math.degrees(
                    math.atan2(cross, float(np.dot(incoming, outgoing)))
                )
        is_u_turn = index > 0 and abs(angle) >= 150
        if steps and steps[-1]["road"] == name and not is_u_turn:
            steps[-1]["distance_m"] += length
            steps[-1]["coordinates"].extend(seg_coords[1:])
            prev_seg_coords = seg_coords
            continue
        action = "Start on" if index == 0 else "Continue onto"
        if index:
            if is_u_turn:
                action = "Make a U-turn onto"
            elif angle >= 30:
                action = "Turn left onto"
            elif angle <= -30:
                action = "Turn right onto"
        steps.append(
            {
                "action": action,
                "road": name,
                "distance_m": length,
                "coordinate": coords[index],
                "coordinates": seg_coords,
            }
        )
        prev_seg_coords = seg_coords
    return steps
