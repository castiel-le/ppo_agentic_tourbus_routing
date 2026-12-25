# Web Application (`frontend/` + `backend/api/`)

The local browser interface splits cleanly into:
- **`frontend/`**: Static MapLibre GL JS 5.24.0 SPA (`index.html`, `css/app.css`, `js/app.js`, `js/contracts.js`, `vendor/maplibre/`). No Node.js build step required.
- **`backend/api/`**: FastAPI server (`app.py`, `schemas.py`, `server.py`) serving `frontend/` and running isolated solver processes.

## Launch

```bash
python -m backend
python -m backend --port 8001 --no-browser
```

OpenFreeMap vector tiles require internet access; all road-graph, central-ring, and PPO inference files are local.

## Supported Solvers

- **`ppo`** (`StreetPPOSolver`): Street-level PPO policy running edge-by-edge on `backend/data/graph/reduced/` with curved OSM road geometry, Da Nang rush-hour central-ring polygon enforcement (`10:30–12:00` & `16:30–19:00`), `< 5.5 m` narrow-road avoidance, 45-seat bus U-turn avoidance (blocks immediate backtracks and ≥ 150° reversals even after collecting a POI), anti-loop masking, and U-turn-safe zero-POI cycle pruning. Loads the trained model server-side on CPU (hidden from the browser UI).
- **`dijkstra`** (`StreetDijkstraSolver`): Time-dependent fastest-estimated-time baseline across the 5 daily traffic slots, enforcing the same rush-hour central-ring ban and 2× narrow-road tie-breaking.

## HTTP API Contracts

| Endpoint | Description |
|---|---|
| `GET /` | Serves `frontend/index.html` with content-hashed `/assets/js/app.js` and `/assets/css/app.css` URLs |
| `GET /api/bootstrap` | Configured hub/POI markers, snapping availability, central-ring overlay, defaults, and readiness |
| `GET /api/status` | Road-dataset readiness (`loading`, `ready`, `error`) and load time |
| `POST /api/runs` | Starts an isolated solver process (`algorithm`: `"ppo" \| "dijkstra"`, `start`, `end`, `budget_min`, `departure`, `seed`) |
| `GET /api/runs/{id}` | Polls run status (`running`, `result`, `error`, `stopped`) and final `RouteSnapshot` |
| `POST /api/runs/{id}/stop` | Cancels the active solver process |
| `GET /api/runs/{id}/result` | Downloads the completed route as `route.json` |
