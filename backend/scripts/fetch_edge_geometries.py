"""Fetch real-world OSM road curvature polylines into ``edges_base.parquet``.

When ``edges_base.parquet`` was originally simplified from OSMnx, intermediate
degree-2 curve nodes along curved bridges, coastal avenues, and mountain roads
were omitted, leaving straight endpoint-to-endpoint chords.

This script downloads OSM highway geometry for the Da Nang – Hội An operating
area via the Overpass API, matches each edge's ``(from_osm_node_id, to_osm_node_id)``
along its ``osm_way_ids``, encodes the exact ``[(lon, lat), ...]`` polyline6
string into ``edges_base.parquet['geometry']``, and keeps all node/edge IDs,
lengths, and graph topology 100% unchanged.

Usage:
    python backend/scripts/fetch_edge_geometries.py
    python backend/scripts/reduce_graph.py
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.core.config.paths import BASE_EDGES_FILE, BASE_NODES_FILE  # noqa: E402
from backend.core.utils.geo import encode_polyline  # noqa: E402

OVERPASS_URLS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)

# Operating bounding box covering all 50 POIs & 5 hubs (Da Nang, Sơn Trà, Bà Nà, Núi Thần Tài, Hội An).
DEFAULT_BBOX = (15.82, 107.96, 16.19, 108.43)  # (south, west, north, east)


def _dist_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    cos_lat = math.cos(math.radians((lat1 + lat2) * 0.5))
    return math.hypot((lon2 - lon1) * 111320.0 * cos_lat, (lat2 - lat1) * 111320.0)


def fetch_overpass(bbox: tuple[float, float, float, float], cache_path: Path | None) -> dict:
    """Download OSM highway ways + node coordinates for ``bbox`` (or read from cache)."""
    if cache_path is not None and cache_path.is_file():
        print(f"Loading cached Overpass JSON: {cache_path}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    south, west, north, east = bbox
    query = (
        f"[out:json][timeout:180];"
        f'way["highway"]({south},{west},{north},{east});'
        f"(._;>;);"
        f"out skel;"
    )
    last_err: Exception | None = None
    for url in OVERPASS_URLS:
        try:
            print(f"Querying Overpass API: {url} ...", flush=True)
            headers = {"User-Agent": "DaNangTourBusRouting/1.0 (local research geometry sync)"}
            with httpx.Client(timeout=200.0, follow_redirects=True, headers=headers) as client:
                resp = client.post(url, data={"data": query})
                resp.raise_for_status()
                data = resp.json()
            if "elements" not in data or not data["elements"]:
                raise RuntimeError(f"Empty Overpass response from {url}")
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(data), encoding="utf-8")
                print(f"Saved cache: {cache_path}", flush=True)
            return data
        except Exception as exc:
            print(f"  Mirror failed ({url}): {exc}", flush=True)
            last_err = exc
    raise RuntimeError(f"All Overpass mirrors failed: {last_err}")


def _dijkstra_path(
    u_osm: int,
    v_osm: int,
    target_len_m: float,
    adj: dict[int, list[tuple[int, float]]],
    osm_nodes: dict[int, tuple[float, float]],
    *,
    tol_ratio: float = 0.25,
    tol_abs: float = 120.0,
) -> list[tuple[float, float]] | None:
    if u_osm not in adj or v_osm not in adj:
        return None
    dist: dict[int, float] = {u_osm: 0.0}
    prev: dict[int, int] = {}
    heap: list[tuple[float, int]] = [(0.0, u_osm)]
    max_allowed = target_len_m * (1.0 + tol_ratio) + tol_abs
    while heap:
        d, cur = heapq.heappop(heap)
        if d > dist.get(cur, float("inf")) + 1e-9 or d > max_allowed:
            continue
        if cur == v_osm:
            break
        for nxt, w in adj[cur]:
            nd = d + w
            if nd < dist.get(nxt, float("inf")) - 1e-9 and nd <= max_allowed:
                dist[nxt] = nd
                prev[nxt] = cur
                heapq.heappush(heap, (nd, nxt))
    if v_osm not in dist:
        return None
    if abs(dist[v_osm] - target_len_m) > max(tol_abs, target_len_m * tol_ratio):
        return None
    chain = [v_osm]
    cur = v_osm
    while cur != u_osm:
        cur = prev[cur]
        chain.append(cur)
    chain.reverse()
    if len(chain) < 3:
        return None
    return [osm_nodes[n] for n in chain]


def reconstruct_polyline(
    u_osm: int,
    v_osm: int,
    way_ids: list[int],
    target_len_m: float,
    ways: dict[int, list[int]],
    osm_nodes: dict[int, tuple[float, float]],
) -> list[tuple[float, float]] | None:
    """Find the ordered ``[(lon, lat), ...]`` node chain from ``u_osm`` to ``v_osm`` along ``way_ids``."""
    # Fast path: single way containing both u_osm and v_osm directly.
    if len(way_ids) == 1:
        nds = ways.get(way_ids[0])
        if not nds:
            return None
        u_pos = [i for i, n in enumerate(nds) if n == u_osm]
        v_pos = [i for i, n in enumerate(nds) if n == v_osm]
        if u_pos and v_pos:
            best_chain: list[int] | None = None
            best_err = float("inf")
            for iu in u_pos:
                for iv in v_pos:
                    if iu == iv:
                        continue
                    chain = nds[iu : iv + 1] if iu < iv else list(reversed(nds[iv : iu + 1]))
                    if not all(n in osm_nodes for n in chain):
                        continue
                    length = sum(
                        _dist_m(*osm_nodes[chain[k]], *osm_nodes[chain[k + 1]])
                        for k in range(len(chain) - 1)
                    )
                    err = abs(length - target_len_m)
                    if err < best_err:
                        best_err = err
                        best_chain = chain
            if best_chain and len(best_chain) >= 3 and best_err <= max(80.0, target_len_m * 0.25):
                return [osm_nodes[n] for n in best_chain]
            return None

    # General path: build tiny undirected adjacency graph over the edge's way_ids.
    adj: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for wid in way_ids:
        nds = ways.get(wid)
        if not nds or len(nds) < 2:
            continue
        for k in range(len(nds) - 1):
            a, b = nds[k], nds[k + 1]
            if a in osm_nodes and b in osm_nodes:
                d = _dist_m(*osm_nodes[a], *osm_nodes[b])
                adj[a].append((b, d))
                adj[b].append((a, d))

    return _dijkstra_path(u_osm, v_osm, target_len_m, adj, osm_nodes)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Populate OSM curved edge geometries in edges_base.parquet.")
    ap.add_argument("--cache", default=None, help="Optional path to cache Overpass JSON response.")
    ap.add_argument("--download-only", action="store_true", help="Only download Overpass JSON into --cache and exit.")
    args = ap.parse_args(argv)

    cache_path = Path(args.cache) if args.cache else None
    data = fetch_overpass(DEFAULT_BBOX, cache_path)
    if args.download_only:
        print(f"Download complete ({len(data.get('elements', [])):,} elements).", flush=True)
        return

    osm_nodes: dict[int, tuple[float, float]] = {}
    ways: dict[int, list[int]] = {}
    for el in data["elements"]:
        t = el.get("type")
        if t == "node":
            osm_nodes[int(el["id"])] = (float(el["lon"]), float(el["lat"]))
        elif t == "way":
            nds = el.get("nodes")
            if nds:
                ways[int(el["id"])] = [int(x) for x in nds]

    print(f"Parsed Overpass response: {len(osm_nodes)} OSM nodes, {len(ways)} OSM ways", flush=True)

    # Build global adjacency for fallback on edges whose OSM way_ids were split/edited.
    global_adj: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for nds in ways.values():
        for k in range(len(nds) - 1):
            a, b = nds[k], nds[k + 1]
            if a in osm_nodes and b in osm_nodes:
                d = _dist_m(*osm_nodes[a], *osm_nodes[b])
                global_adj[a].append((b, d))
                global_adj[b].append((a, d))

    nodes_df = pd.read_parquet(BASE_NODES_FILE)
    edges_df = pd.read_parquet(BASE_EDGES_FILE)

    osm_of_idx = nodes_df.set_index("node_idx")["osm_node_id"].to_dict()
    lat_of_idx = nodes_df.set_index("node_idx")["lat"].to_dict()
    lon_of_idx = nodes_df.set_index("node_idx")["lon"].to_dict()

    south, west, north, east = DEFAULT_BBOX
    geometries: list[str] = []
    matched = 0
    fallback_matched = 0
    checked_in_bbox = 0
    total_pts = 0

    for row in edges_df[["from_idx", "to_idx", "osm_way_id", "osm_way_ids", "length_m"]].itertuples(index=False):
        u_idx, v_idx = int(row.from_idx), int(row.to_idx)
        ulat, ulon = float(lat_of_idx[u_idx]), float(lon_of_idx[u_idx])
        vlat, vlon = float(lat_of_idx[v_idx]), float(lon_of_idx[v_idx])
        if not (south <= ulat <= north and west <= ulon <= east):
            geometries.append("")
            continue
        checked_in_bbox += 1
        u_osm = int(osm_of_idx[u_idx])
        v_osm = int(osm_of_idx[v_idx])
        raw_wids = str(row.osm_way_ids or "")
        way_ids = [int(tok) for tok in raw_wids.split(";") if tok.isdigit()]
        if not way_ids and pd.notna(row.osm_way_id):
            way_ids = [int(row.osm_way_id)]

        target_len = float(row.length_m)
        pts = reconstruct_polyline(u_osm, v_osm, way_ids, target_len, ways, osm_nodes)
        if pts is None and (target_len - _dist_m(ulon, ulat, vlon, vlat)) > 3.0:
            pts = _dijkstra_path(
                u_osm,
                v_osm,
                target_len,
                global_adj,
                osm_nodes,
                tol_ratio=0.12,
                tol_abs=60.0,
            )
            if pts is not None:
                fallback_matched += 1
        if pts is not None:
            # Ensure exact endpoints match base node coordinates cleanly.
            pts[0] = (ulon, ulat)
            pts[-1] = (vlon, vlat)
            geometries.append(encode_polyline(pts))
            matched += 1
            total_pts += len(pts)
        else:
            geometries.append("")

    edges_df["geometry"] = geometries
    edges_df.to_parquet(BASE_EDGES_FILE, index=False)
    print(
        f"Updated {BASE_EDGES_FILE}: {matched}/{checked_in_bbox} bbox edges populated "
        f"(+{fallback_matched} via global OSM fallback, {total_pts:,} total vertices).",
        flush=True,
    )


if __name__ == "__main__":
    main()
