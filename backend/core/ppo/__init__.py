"""Street-level PPO package for Da Nang 45-seat tour-bus routing (lazy torch imports)."""

from __future__ import annotations

from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "device_summary": ("backend.core.ppo.device", "device_summary"),
    "resolve_device": ("backend.core.ppo.device", "resolve_device"),
    "EDGE_FEATURES": ("backend.core.ppo.env", "EDGE_FEATURES"),
    "GLOBAL_FEATURES": ("backend.core.ppo.env", "GLOBAL_FEATURES"),
    "LEGACY_EDGE_FEATURES": ("backend.core.ppo.env", "LEGACY_EDGE_FEATURES"),
    "BusRouteEnv": ("backend.core.ppo.env", "BusRouteEnv"),
    "GraphData": ("backend.core.ppo.env", "GraphData"),
    "infer_edge_features": ("backend.core.ppo.env", "infer_edge_features"),
    "StreetEdgePolicy": ("backend.core.ppo.policy", "StreetEdgePolicy"),
    "StreetPPOModel": ("backend.core.ppo.policy", "StreetPPOModel"),
    "policy_device": ("backend.core.ppo.policy", "policy_device"),
    "sample_masked_action": ("backend.core.ppo.policy", "sample_masked_action"),
    "BaseRouteSolver": ("backend.core.ppo.solver", "BaseRouteSolver"),
    "EdgeWalk": ("backend.core.ppo.solver", "EdgeWalk"),
    "RoadDatasetSpec": ("backend.core.ppo.solver", "RoadDatasetSpec"),
    "RouteOutput": ("backend.core.ppo.solver", "RouteOutput"),
    "RouteRequest": ("backend.core.ppo.solver", "RouteRequest"),
    "StreetBaseSolver": ("backend.core.ppo.solver", "StreetBaseSolver"),
    "StreetContext": ("backend.core.ppo.solver", "StreetContext"),
    "StreetDijkstraSolver": ("backend.core.ppo.solver", "StreetDijkstraSolver"),
    "StreetPPOSolver": ("backend.core.ppo.solver", "StreetPPOSolver"),
    "find_route": ("backend.core.ppo.solver", "find_route"),
    "infer_route": ("backend.core.ppo.solver", "infer_route"),
    "CHECKPOINT": ("backend.core.ppo.train", "CHECKPOINT"),
    "CHECKPOINT_FULL": ("backend.core.ppo.train", "CHECKPOINT_FULL"),
    "POLICIES": ("backend.core.ppo.train", "POLICIES"),
    "VecBusRouteEnv": ("backend.core.ppo.vec_env", "VecBusRouteEnv"),
    "collect_vectorized_epoch": ("backend.core.ppo.train", "collect_vectorized_epoch"),
    "compute_gae": ("backend.core.ppo.train", "compute_gae"),
    "evaluate": ("backend.core.ppo.train", "evaluate"),
    "refine_anti_loop_mask": ("backend.core.ppo.train", "refine_anti_loop_mask"),
    "run_episode": ("backend.core.ppo.train", "run_episode"),
    "train": ("backend.core.ppo.train", "train"),
    "update_policy": ("backend.core.ppo.train", "update_policy"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'backend.core.ppo' has no attribute {name!r}")
    module_name, attr_name = target
    module = __import__(module_name, fromlist=[attr_name])
    return getattr(module, attr_name)
