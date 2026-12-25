"""Build and verify the lossless reduced road graph from the base Da Nang road graph.

Examples:
    python scripts/reduce_graph.py
    python scripts/reduce_graph.py --relaxed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.core.config.paths import (  # noqa: E402
    BASE_EDGES_FILE,
    BASE_NODES_FILE,
    REDUCED_GRAPH_DIR,
)
from backend.core.graph.loader import configured_points, snap_points  # noqa: E402
from backend.core.graph.reduce import reduce_graph  # noqa: E402


def to_matrix(n_nodes: int, edges: pd.DataFrame) -> csr_matrix:
    """Convert an edge DataFrame into a sparse minimum-length adjacency matrix."""
    best = edges.groupby(["from_idx", "to_idx"], as_index=False).length_m.min()
    return csr_matrix((best.length_m, (best.from_idx, best.to_idx)), shape=(n_nodes,) * 2)


def check_distances(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    nodes_r: pd.DataFrame,
    edges_r: pd.DataFrame,
    pairs: int = 150,
    seed: int = 0,
) -> tuple[float, bool]:
    """Verify shortest-path distance preservation on a random sample of source nodes."""
    rng = np.random.default_rng(seed)
    orig = to_matrix(len(nodes), edges)
    red = to_matrix(len(nodes_r), edges_r)
    src = rng.choice(len(nodes_r), size=min(pairs, len(nodes_r)), replace=False)
    d_red = dijkstra(red, directed=True, indices=src)
    d_org = dijkstra(orig, directed=True, indices=nodes_r.orig_node_idx.to_numpy()[src])
    d_org = d_org[:, nodes_r.orig_node_idx.to_numpy()]
    finite = np.isfinite(d_org)
    diff = np.abs(d_org[finite] - d_red[finite])
    return float(diff.max()), bool((finite == np.isfinite(d_red)).all())


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Reduce the base Da Nang road graph losslessly and verify shortest paths."
    )
    ap.add_argument(
        "--relaxed",
        action="store_true",
        help="Contract degree-2 nodes even when road_class or road_name changes.",
    )
    ap.add_argument(
        "--out",
        default=str(REDUCED_GRAPH_DIR),
        help="Output directory for nodes_reduced.parquet and edges_reduced.parquet.",
    )
    args = ap.parse_args()

    nodes = pd.read_parquet(BASE_NODES_FILE)
    edges = pd.read_parquet(BASE_EDGES_FILE)

    snapped, _, _ = snap_points(nodes, configured_points())
    protected = {int(nodes.node_idx.iloc[i]) for i in snapped.values()}

    nodes_r, edges_r, rep = reduce_graph(nodes, edges, protected, strict=not args.relaxed)
    for k, v in rep.items():
        print(f"{k:>20}: {v:.3f}" if isinstance(v, float) else f"{k:>20}: {v}")

    n_comp, _ = connected_components(to_matrix(len(nodes_r), edges_r), connection="strong")
    max_err, same_reach = check_distances(nodes, edges, nodes_r, edges_r)
    print(f"{'strong components':>20}: {n_comp}")
    print(f"{'max distance error':>20}: {max_err:.6f} m  (reachability identical: {same_reach})")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    nodes_r.to_parquet(out / "nodes_reduced.parquet", index=False)
    edges_r.to_parquet(out / "edges_reduced.parquet", index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
