# Dataset Inventory

Only the files required for street-level PPO training/inference, lossless graph reduction, and the Web interface are kept in `backend/data/`:

| Path | Description | Used by |
|---|---|---|
| `backend/data/graph/reduced/nodes_reduced.parquet` | Lossless reduced road-graph nodes (44,607 nodes, `orig_node_idx` preserved) | `GraphData`, `StreetPPOSolver`, `StreetDijkstraSolver` |
| `backend/data/graph/reduced/edges_reduced.parquet` | Reduced directed road edges (132,103 edges, `via_nodes` preserved) | `GraphData`, `StreetPPOSolver`, `StreetDijkstraSolver` |
| `backend/data/graph/base/nodes_base.parquet` | Full base road-graph nodes (93,751 nodes) | `via_nodes` curve geometry expansion, `--graph full`, `backend/scripts/reduce_graph.py` |
| `backend/data/graph/base/edges_base.parquet` | Full base road-graph edges (230,749 edges) | `--graph full`, `backend/scripts/reduce_graph.py` |
| `backend/data/road_widths/duong_pho_clean.csv` | Cleaned Da Nang carriageway widths (2,441 rows) for `< 5.5 m` narrow-road penalty | `road_widths()`, `GraphData` |
| `backend/data/references/central_ring.geojson` | Da Nang central-ring rush-hour ban polygon (CV 4883/2019) | `restrictions.py`, `backend/api/app.py`, `ppo_viz.py` |
