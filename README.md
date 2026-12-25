# Da Nang 45-Seat Tour-Bus Street-Level PPO Routing

Time-budgeted street-level **PPO** routing for **45-seat tour buses** across Da Nang and Hội An's directed road network, with GPU-vectorized PyTorch training (`.safetensors`), Da Nang rush-hour central-ring enforcement (`10:30–12:00` & `16:30–19:00`), `< 5.5 m` narrow-road avoidance, and a local **MapLibre GL JS** web app (`frontend/` + `backend/api/`).

## Project Structure

```text
ppo_agentic_tourbus_routing/
├── frontend/                          # Interactive MapLibre GL JS browser UI
│   ├── index.html                     # Main map & route planner page
│   ├── css/app.css                    # Layout & map styling
│   ├── js/
│   │   ├── app.js                     # Client logic (PPO + Dijkstra)
│   │   └── contracts.js               # Typed JSDoc API contracts
│   └── vendor/maplibre/               # Bundled MapLibre GL JS 5.24.0
│
├── backend/                           # Python backend, PPO engine, API, data & scripts
│   ├── __main__.py                    # Entrypoint: `python -m backend`
│   ├── api/                           # FastAPI server (`app.py`, `schemas.py`, `server.py`)
│   ├── core/                          # Core Python library (`backend.core.*`)
│   │   ├── config/                    # Paths, road-class constants, central-ring ban, POI scoring
│   │   ├── graph/                     # Graph loader, 300 m snapping, widths, turn directions, reduction
│   │   ├── ppo/                       # Device, BusRouteEnv, VecBusRouteEnv (GPU), policy, train, solver
│   │   ├── utils/                     # Geographic helpers & 5-slot time-of-day lookup
│   │   └── viz/                       # Standalone HTML replay & 3-panel PNG summary
│   ├── configs/                       # Domain configs (`pois.py`, `hubs.py`, `estimator_params.json`)
│   ├── data/                          # Datasets (`graph/reduced/`, `graph/base/`, `road_widths/`, `references/`)
│   ├── models/                        # Saved `.safetensors` PPO checkpoints
│   ├── results/                       # Evaluation JSON reports & generated visualizations
│   ├── scripts/                       # CLIs (`ppo_train.py`, `ppo_visualize.py`, `reduce_graph.py`)
│   └── tests/                         # Pytest suite (50 tests)
│
├── docs/                              # PPO & Web documentation
├── pyproject.toml                     # Package & pytest config
└── requirements.txt                   # CUDA 13.0 PyTorch + FastAPI + safetensors dependencies
```

## Setup

Use Python 3.10+ from the repository root. Both `requirements.txt` and `pyproject.toml` are configured to pull **CUDA-enabled PyTorch (`cu130`)** automatically instead of PyPI's CPU-only Windows build:

```bash
# With pip (requirements.txt pins torch==2.14.1+cu130 from PyTorch's CUDA index)
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pip install --no-deps -e .

# OR with uv (pyproject.toml routes torch to pytorch-cu130 automatically on Windows/Linux)
uv sync --extra all
```

*(For CPU-only environments, run `pip install -e ".[all]"`.)*

## Usage

### 1. Train Street-Level PPO (GPU Vectorized / CPU)

`backend/scripts/ppo_train.py` supports GPU-native vectorized parallel rollouts (`--envs 512`), automatic CUDA selection (`--device auto` / `cuda` / `cpu`), crash-safe best-checkpoint saving (`.safetensors`), live ETA logging, and `--resume`:

```bash
# Quick smoke test
python backend/scripts/ppo_train.py --epochs 3 --envs 16 --eval-count 5 --device auto

# High-throughput GPU training (saves backend/models/ppo_reduced.safetensors)
python backend/scripts/ppo_train.py --epochs 1024 --envs 512 --device cuda

# Train on full 93.8k-node graph (-> backend/models/ppo_full.safetensors)
python backend/scripts/ppo_train.py --epochs 256 --envs 256 --graph full --device cuda
```

### 2. Launch the Interactive Web App (PPO + Dijkstra)

```bash
python -m backend
# Custom port without opening a browser:
python -m backend --port 8001 --no-browser
```

Open `http://127.0.0.1:8000` to select Start/Destination hubs or POIs, choose **PPO** (`backend/models/ppo_reduced.safetensors`) or **Dijkstra** (fastest-path baseline), inspect turn-by-turn directions, and download `route.json`.

### 3. Generate Standalone PPO Replay Visualizations

```bash
python backend/scripts/ppo_visualize.py --checkpoint backend/models/ppo_reduced.safetensors
python backend/scripts/ppo_visualize.py --start H01 --end H05 --departure 08:00 --budget-min 120
```

### 4. Rebuild / Verify the Reduced Road Graph

```bash
python backend/scripts/reduce_graph.py
```

### 5. Run Tests

```bash
pytest -q
```

## Documentation

- Street-level PPO architecture, MDP formulation, GPU training, and CLI flags: [`docs/ppo.md`](docs/ppo.md)
- Web application API contracts and browser usage: [`docs/web.md`](docs/web.md)
- Dataset inventory: [`backend/data/README.md`](backend/data/README.md)
