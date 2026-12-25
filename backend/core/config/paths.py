"""Centralized filesystem paths for backend configs, datasets, models, results, and frontend assets."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = ROOT / "backend"
FRONTEND_DIR = ROOT / "frontend"

# Domain configuration files
CONFIGS_DIR = BACKEND_DIR / "configs"
PARAMS_FILE = CONFIGS_DIR / "estimator_params.json"
HUBS_FILE = CONFIGS_DIR / "hubs.py"
POIS_FILE = CONFIGS_DIR / "pois.py"

# Dataset directories & files
DATA_DIR = BACKEND_DIR / "data"
GRAPH_DIR = DATA_DIR / "graph"
BASE_GRAPH_DIR = GRAPH_DIR / "base"
REDUCED_GRAPH_DIR = GRAPH_DIR / "reduced"
BASE_NODES_FILE = BASE_GRAPH_DIR / "nodes_base.parquet"
BASE_EDGES_FILE = BASE_GRAPH_DIR / "edges_base.parquet"
REDUCED_NODES_FILE = REDUCED_GRAPH_DIR / "nodes_reduced.parquet"
REDUCED_EDGES_FILE = REDUCED_GRAPH_DIR / "edges_reduced.parquet"
WIDTHS_FILE = DATA_DIR / "road_widths" / "duong_pho_clean.csv"
RING_FILE = DATA_DIR / "references" / "central_ring.geojson"

# Trained models & evaluation outputs
MODELS_DIR = BACKEND_DIR / "models"
MODEL_REDUCED = MODELS_DIR / "ppo_reduced.safetensors"
MODEL_FULL = MODELS_DIR / "ppo_full.safetensors"
# Backward-friendly aliases
CHECKPOINTS_DIR = MODELS_DIR
CHECKPOINT_REDUCED = MODEL_REDUCED
CHECKPOINT_FULL = MODEL_FULL

RESULTS_DIR = BACKEND_DIR / "results"
DEFAULT_BENCHMARK = RESULTS_DIR / "ppo_reduced.json"

# Frontend vendored static assets (MapLibre GL JS)
WEB_VENDOR_DIR = FRONTEND_DIR / "vendor" / "maplibre"
