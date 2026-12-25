"""CLI to generate interactive MapLibre HTML replays and 3-panel PNG summaries for PPO routes.

Examples:
    python backend/scripts/ppo_visualize.py
    python backend/scripts/ppo_visualize.py --start P001 --end P010 --seed 0
    python backend/scripts/ppo_visualize.py --policies greedy,shortest --no-png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.core.config.paths import (  # noqa: E402
    CHECKPOINT_REDUCED,
    DEFAULT_BENCHMARK,
    RESULTS_DIR,
    RING_FILE,
)
from backend.core.graph.loader import load_orig_coords  # noqa: E402
from backend.core.ppo.env import GraphData, infer_edge_features  # noqa: E402
from backend.core.ppo.policy import StreetPPOModel  # noqa: E402
from backend.core.utils.timeslots import to_minutes  # noqa: E402
from backend.core.viz.ppo_viz import (  # noqa: E402
    build_html_visualization,
    rollout_trace,
    save_static_figure,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Export interactive MapLibre HTML replay and PNG summary for street-level PPO."
    )
    ap.add_argument(
        "--checkpoint",
        default=str(CHECKPOINT_REDUCED),
        help="Path to trained .safetensors PPO checkpoint.",
    )
    ap.add_argument("--start", default=None, help="Optional start point ID (e.g. H01 or P001).")
    ap.add_argument("--end", default=None, help="Optional end point ID (e.g. H05 or P010).")
    ap.add_argument("--seed", type=int, default=0, help="Scenario RNG seed.")
    ap.add_argument("--departure", default=None, help="Optional departure time (HH:MM).")
    ap.add_argument("--budget-min", type=float, default=None, help="Optional budget (minutes).")
    ap.add_argument(
        "--policies",
        default="ppo,greedy,shortest",
        help="Comma-separated policies to replay and compare.",
    )
    ap.add_argument(
        "--benchmark",
        default=str(DEFAULT_BENCHMARK),
        help="Optional evaluation JSON for benchmark comparison.",
    )
    ap.add_argument(
        "--out",
        default=str(RESULTS_DIR / "ppo_visualization.html"),
        help="Output interactive HTML path.",
    )
    ap.add_argument(
        "--png",
        default=str(RESULTS_DIR / "ppo_visualization.png"),
        help="Output 3-panel PNG summary path.",
    )
    ap.add_argument("--no-png", action="store_true", help="Skip PNG export.")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    if not policies:
        raise SystemExit("Provide at least one policy in --policies.")

    graph = GraphData.load()
    model = None
    if "ppo" in policies:
        ckpt = Path(args.checkpoint)
        if not ckpt.is_file():
            raise SystemExit(
                f"Checkpoint not found: '{ckpt}'. Train a model first with backend/scripts/ppo_train.py."
            )
        model = StreetPPOModel.load(ckpt, device="cpu")
        infer_edge_features(model, graph.max_degree)

    orig_coords = load_orig_coords()
    start_minute = to_minutes(args.departure) if args.departure else None
    budget_s = args.budget_min * 60.0 if args.budget_min is not None else None

    traces = {}
    for pname in policies:
        trace = rollout_trace(
            graph,
            pname,
            model=model,
            seed=args.seed,
            start=args.start,
            end=args.end,
            start_minute=start_minute,
            budget_s=budget_s,
            orig_coords=orig_coords,
        )
        traces[pname] = trace
        s = trace["summary"]
        print(
            f"[{pname}] {trace['start_name']} -> {trace['end_name']} | "
            f"steps={s['steps']} score={s['score']:.2f} ({s['pois']} POIs) "
            f"narrow={s['narrow_m']:.0f}m time={s['elapsed_min']:.1f}/{s['budget_min']:.1f}m "
            f"{'reached B' if s['success'] else 'FAILED'}",
            flush=True,
        )

    bench_path = Path(args.benchmark)
    benchmark = (
        json.loads(bench_path.read_text(encoding="utf-8"))
        if bench_path.is_file()
        else None
    )
    ring = json.loads(RING_FILE.read_text(encoding="utf-8")) if RING_FILE.is_file() else None

    out_html = build_html_visualization(
        traces, graph, Path(args.out), benchmark=benchmark, ring_geojson=ring
    )
    print(f"HTML saved: {out_html}", flush=True)
    if not args.no_png:
        out_png = save_static_figure(
            traces, graph, Path(args.png), benchmark=benchmark, ring_geojson=ring
        )
        print(f"PNG saved:  {out_png}", flush=True)


if __name__ == "__main__":
    main()
