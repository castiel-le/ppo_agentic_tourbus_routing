# Street-Level PPO Routing

This document describes the street-level **PPO** solver in `backend/core/ppo/`: the lossless road graph, Gymnasium MDP and action masking, GPU-vectorized `VecBusRouteEnv`, permutation-equivariant `StreetEdgePolicy`, `.safetensors` checkpoints, and visualization.

## 1. Architecture Overview

The agent solves a time-budgeted tourist-bus orienteering problem **edge by edge** on Da Nang & Hội An's directed road network: starting at a configured hub or POI `A` at a local departure time and given a travel-time budget, the bus selects outgoing road edges one intersection at a time to maximize unique POI score while avoiding narrow roads (`< 5.5 m` for a 45-seat tour bus) and Da Nang's rush-hour central-ring banned polygon, reaching destination `B` within budget.

```mermaid
flowchart LR
  BASE["backend/data/graph/base/*_base.parquet<br/>(93,751 nodes)"] --> RED["backend/scripts/reduce_graph.py"]
  RED --> RPARQ["backend/data/graph/reduced/*_reduced.parquet<br/>(44,607 nodes, 132,103 edges)"]
  RPARQ --> GD["GraphData<br/>(CSR + 5-slot times + reverse Dijkstra + ring ban)"]
  WIDTH["backend/data/road_widths/duong_pho_clean.csv"] --> GD
  PARAMS["backend/configs/estimator_params.json"] --> GD
  GD --> ENV["BusRouteEnv / VecBusRouteEnv<br/>(83-float obs, 5-action mask)"]
  ENV <--> PPO["StreetEdgePolicy / StreetPPOModel<br/>(Pure PyTorch GPU/CPU via --device auto)"]
  PPO --> CKPT["backend/models/ppo_reduced.safetensors"]
  CKPT --> VIZ["backend/scripts/ppo_visualize.py"]
  CKPT --> WEB["backend/api/ + frontend/ (FastAPI + MapLibre)"]
```

### Module Map

| Module | Responsibility |
|---|---|
| `backend/core/config/paths.py` | Single source of truth for backend configs, data, models, results, and frontend paths |
| `backend/core/config/road_classes.py` | Time slots (`SLOTS`), OSM speed groups (`GROUP_OF`), and 45-seat bus width thresholds |
| `backend/core/config/restrictions.py` | Vectorized Da Nang central-ring rush-hour ban geometry & Duy Tân–Trần Thị Lý corridor |
| `backend/core/config/poi_scoring.py` | Bayesian POI rating/review weighting utility |
| `backend/core/graph/loader.py` | POI/hub loading, 300 m snapping, conservative road widths, `via_nodes` coords, turn instructions |
| `backend/core/graph/reduce.py` | Lossless dead-end pruning and degree-2 chain contraction |
| `backend/core/ppo/device.py` | `resolve_device("auto"\|"cuda"\|"cpu")` and device summary |
| `backend/core/ppo/env.py` | `GraphData` and single-episode `BusRouteEnv` |
| `backend/core/ppo/vec_env.py` | GPU-native `VecBusRouteEnv` stepping up to 512+ parallel environments on CUDA |
| `backend/core/ppo/policy.py` | Pure PyTorch `StreetEdgePolicy`, `StreetPPOModel` (`.safetensors` save/load), and `sample_masked_action` |
| `backend/core/ppo/train.py` | GPU-vectorized & sequential training, GAE, PPO-clip updates, best-checkpoint saving, ETA, evaluation |
| `backend/core/ppo/solver.py` | `StreetPPOSolver`, `StreetDijkstraSolver`, `infer_route`, and `find_route` |
| `backend/core/viz/ppo_viz.py` | MapLibre GL JS HTML replay and 3-panel PNG summary |

## 2. MDP Formulation, POI Weighting, Narrow Roads & Rush-Hour Ban

- **POI Weighting (`backend/configs/pois.py`)**: All 50 Da Nang & Hội An POIs carry Bayesian Google Maps scores (`3.973–4.541`) and snap within 300 m (`50/50` snapped).
- **Rush-Hour Central-Ring Ban (`backend/data/references/central_ring.geojson`)**:
  - Enforces Da Nang CV 4883/UBND-SGTVT (2019) during `ban_noon` (`10:30–12:00`) and `ban_evening` (`16:30–19:00`), keeping perimeter boundary roads (`<= 25 m`) and the CV 1710/2022 allowed corridor (`Duy Tân`, `Nguyễn Văn Trỗi`, `Trần Thị Lý`, `<= 30 m`) open.
  - Banned edges (3,322 reduced edges including contracted `via_nodes`) are excluded from `GraphData._rev[slot]` during `BAN_SLOTS`, hard-masked out in `BusRouteEnv` / `VecBusRouteEnv`, and skipped in `StreetDijkstraSolver`.
- **Narrow-Road Avoidance (`backend/data/road_widths/duong_pho_clean.csv`)**:
  - `road_widths()` conservatively parses all 2,441 Da Nang street width entries (`27,003` edges matched; `1,713` flagged narrow `< 5.5 m`).
- **Action Space**: `Discrete(5)` with budget-feasibility and rush-hour ban action masking.
- **Observation Space (`Box(83,)`, `float32`)**: `5 × 15` per-edge features + `8` global features (backward-compatible with 13-feature checkpoints via `infer_edge_features()`).

## 3. CLI Examples

```bash
python backend/scripts/ppo_train.py --epochs 1024 --envs 512 --device cuda
python backend/scripts/ppo_train.py --epochs 100 --envs 128 --graph full --device auto
python backend/scripts/ppo_visualize.py --checkpoint backend/models/ppo_reduced.safetensors --start H01 --end H05 --departure 08:00 --budget-min 120
```
