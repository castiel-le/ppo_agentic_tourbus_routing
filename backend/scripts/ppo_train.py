"""CLI to train and evaluate street-level PPO on GPU (vectorized --envs) or CPU.

Examples:
    python scripts/ppo_train.py --epochs 1024 --envs 512 --device cuda
    python scripts/ppo_train.py --epochs 100 --envs 128 --device auto
    python scripts/ppo_train.py --epochs 3 --envs 16 --eval-count 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.core.config.paths import (  # noqa: E402
    CHECKPOINT_FULL,
    CHECKPOINT_REDUCED,
    RESULTS_DIR,
)
from backend.core.ppo.env import GraphData  # noqa: E402
from backend.core.ppo.train import evaluate, train  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Train and evaluate street-level PPO on the Da Nang road graph (GPU vectorized)."
    )
    ap.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs (collect episode batch, then update policy).",
    )
    ap.add_argument(
        "--envs",
        type=int,
        default=None,
        help="Number of GPU/CPU vectorized parallel environments per epoch (e.g. 512). "
        "Set to 1 to run sequential episodes via --episodes-per-epoch.",
    )
    ap.add_argument(
        "--episodes-per-epoch",
        type=int,
        default=16,
        help="Sequential episodes per epoch when --envs is not set or equals 1.",
    )
    ap.add_argument(
        "--update-passes",
        type=int,
        default=6,
        help="PPO-clip optimization passes over each epoch's batch.",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Minibatch size for PPO-clip updates (auto-scales up to 4096 when --envs is used).",
    )
    ap.add_argument(
        "--device",
        default="auto",
        help="Torch execution device: 'auto' (CUDA GPU if available, else CPU), 'cuda', 'cuda:N', or 'cpu'.",
    )
    ap.add_argument(
        "--graph",
        choices=("reduced", "full"),
        default="reduced",
        help="Road graph: 'reduced' (44.6k nodes, default) or 'full' (93.8k nodes).",
    )
    ap.add_argument(
        "--hidden",
        type=int,
        default=128,
        help="Hidden dimension of the permutation-equivariant StreetEdgePolicy (default: 128).",
    )
    ap.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Initial Adam learning rate before linear decay (default: 3e-4).",
    )
    ap.add_argument(
        "--ent-coef",
        type=float,
        default=0.02,
        help="Initial entropy bonus coefficient (default: 0.02).",
    )
    ap.add_argument(
        "--min-ent-coef",
        type=float,
        default=0.008,
        help="Final entropy bonus floor (default: 0.008).",
    )
    ap.add_argument(
        "--target-kl",
        type=float,
        default=0.03,
        help="Approximate KL threshold for early minibatch stopping (<=0 disables).",
    )
    ap.add_argument("--seed", type=int, default=0, help="Random seed.")
    ap.add_argument(
        "--eval-count",
        type=int,
        default=30,
        help="Fixed evaluation episodes per policy after training (0 skips evaluation).",
    )
    ap.add_argument(
        "--checkpoint",
        default=None,
        help="Output .safetensors path for the trained PPO model.",
    )
    ap.add_argument(
        "--resume",
        default=None,
        help="Optional existing .safetensors checkpoint to resume training from.",
    )
    ap.add_argument(
        "--no-save-best",
        action="store_true",
        help="Save only the final epoch weights instead of tracking the best epoch mean score.",
    )
    ap.add_argument(
        "--report",
        default=None,
        help="Output JSON path for post-training evaluation metrics.",
    )
    ap.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Log every step (sequential mode only).",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    use_full = args.graph == "full"
    checkpoint = (
        Path(args.checkpoint)
        if args.checkpoint is not None
        else (CHECKPOINT_FULL if use_full else CHECKPOINT_REDUCED)
    )
    report_path = (
        Path(args.report)
        if args.report is not None
        else RESULTS_DIR / ("ppo_full.json" if use_full else "ppo_reduced.json")
    )

    graph = GraphData.load(full_graph=use_full)
    known_widths = int(np.isfinite(graph.width).sum())
    banned_edges = int(graph.edge_banned.sum())
    print(
        f"graph ({args.graph}): {graph.n} nodes, {len(graph.dst)} edges, "
        f"{len(graph.poi_node)} POIs, max out-degree {graph.max_degree}, "
        f"known-width edges {known_widths}, rush-hour banned edges {banned_edges}",
        flush=True,
    )
    model = train(
        graph,
        args.epochs,
        args.episodes_per_epoch,
        args.update_passes,
        args.batch_size,
        learning_rate=args.lr,
        ent_coef=args.ent_coef,
        min_ent_coef=args.min_ent_coef,
        target_kl=args.target_kl if args.target_kl > 0 else None,
        hidden=args.hidden,
        seed=args.seed,
        device=args.device,
        num_envs=args.envs,
        resume=Path(args.resume) if args.resume else None,
        save_best=not args.no_save_best,
        checkpoint=checkpoint,
        verbose=args.verbose,
    )
    if args.eval_count:
        report = []
        for name in ("random", "shortest", "greedy", "ppo"):
            row = evaluate(graph, name, model, args.eval_count)
            print(row, flush=True)
            report.append(row)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
