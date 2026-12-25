"""Episode-batch street-level PPO training, GAE, policy updates, and evaluation (GPU & CPU)."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from backend.core.config.paths import CHECKPOINT_FULL, CHECKPOINT_REDUCED
from backend.core.config.road_classes import SLOTS
from backend.core.ppo.device import device_summary, resolve_device
from backend.core.ppo.env import (
    GLOBAL_FEATURES,
    BusRouteEnv,
    GraphData,
    infer_edge_features,
)
from backend.core.ppo.policy import (
    StreetEdgePolicy,
    StreetPPOModel,
    policy_device,
    sample_masked_action,
)
from backend.core.ppo.vec_env import VecBusRouteEnv

CHECKPOINT = CHECKPOINT_REDUCED


def refine_anti_loop_mask(
    env: BusRouteEnv,
    mask: np.ndarray,
    prev_node: int | None,
    since_poi_edges: set[int],
    *,
    block_u_turn: bool = True,
    prev_edge: int | None = None,
) -> np.ndarray:
    """Filter U-turns (backtracks and >= 150 deg reversals) and repeated edges since last POI.

    Priority order (never strands the bus if all non-U-turn moves are infeasible):
      1. Avoid both U-turns and edges already traversed since the last new POI.
      2. Avoid U-turns (even if repeating an edge around a block).
      3. Avoid edges already traversed since the last new POI.
      4. Original feasible mask (only reached at genuine dead-end nodes).
    """
    valid = np.flatnonzero(mask)
    if len(valid) <= 1:
        return mask
    edges, _, to = env._cand

    def _is_u_turn(a: int) -> bool:
        edge_a = int(edges[a])
        if hasattr(env.g, "is_u_turn"):
            return env.g.is_u_turn(prev_edge, edge_a, prev_node=prev_node)
        return prev_node is not None and int(to[a]) == prev_node

    if block_u_turn and (prev_node is not None or prev_edge is not None):
        no_u_turn_no_repeat = mask.copy()
        for a in valid:
            if int(edges[a]) in since_poi_edges or _is_u_turn(int(a)):
                no_u_turn_no_repeat[a] = False
        if no_u_turn_no_repeat.any():
            return no_u_turn_no_repeat

        no_u_turn = mask.copy()
        for a in valid:
            if _is_u_turn(int(a)):
                no_u_turn[a] = False
        if no_u_turn.any():
            return no_u_turn

    no_repeat = mask.copy()
    for a in valid:
        if int(edges[a]) in since_poi_edges:
            no_repeat[a] = False
    return no_repeat if no_repeat.any() else mask


def run_episode(
    env: BusRouteEnv,
    policy: Any,
    seed: int | None = None,
    verbose: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Collect one complete episode trajectory with the policy frozen on its active device."""
    dev = policy_device(policy)
    obs, reset_info = env.reset(seed=seed)
    if verbose:
        log(
            f"  [start] {reset_info['start_name']} -> {reset_info['end_name']} "
            f"(budget={reset_info['budget_min']:.1f} min)"
        )
    traj: dict[str, Any] = {
        k: [] for k in ("obs", "act", "mask", "logp", "value", "reward")
    }
    done = truncated = False
    info: dict[str, Any] = {}
    while not done:
        mask = env.action_masks()
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0)
            mask_t = torch.as_tensor(mask, dtype=torch.bool, device=dev).unsqueeze(0)
            action, value, logp = policy(obs_t, action_masks=mask_t)
        a = int(action.item())
        next_obs, reward, terminated, truncated, info = env.step(a)
        if verbose:
            w_str = (
                f"{info['width_m']:.1f}m{' [NARROW]' if info['narrow'] else ''}"
                if info["width_m"] is not None
                else "unknown"
            )
            log(
                f"    step {info['step']:4d}: {info['from_label']} -> {info['to_label']} | "
                f"road={info['road_name']} ({info['length_m']:.0f}m, w={w_str}) | "
                f"dt={info['dt_s']:.1f}s | r={reward:+.3f} "
                f"(poi={info['gained_score']:+.2f}, width={info['width_reward']:+.3f}) | "
                f"{info['elapsed_min']:.1f}/{info['budget_min']:.1f}m | "
                f"act={a} ({info['valid_actions']}/{info['degree']} valid)"
            )
        for k, v in zip(traj, (obs, a, mask, logp.item(), value.item(), reward)):
            traj[k].append(v)
        obs, done = next_obs, terminated or truncated

    last_value = 0.0
    if truncated:
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0)
            last_value = float(policy.predict_values(obs_t).item())
    traj["last_value"] = last_value
    traj["info"] = {
        **info,
        "steps": len(traj["reward"]),
        "return": float(sum(traj["reward"])),
    }
    return traj


def compute_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    last_value: float,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-episode Generalized Advantage Estimation (GAE) and target returns."""
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float32)
    next_value, next_adv = last_value, 0.0
    for t in reversed(range(n)):
        delta = rewards[t] + gamma * next_value - values[t]
        next_adv = delta + gamma * lam * next_adv
        adv[t] = next_adv
        next_value = values[t]
    return adv, adv + np.asarray(values, dtype=np.float32)


def _format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def collect_vectorized_epoch(
    vec_env: VecBusRouteEnv,
    policy: StreetEdgePolicy,
    gamma: float,
    gae_lambda: float,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Collect one complete batch of ``vec_env.num_envs`` episodes on GPU/CPU and compute GAE."""
    dev = vec_env.device
    b = vec_env.num_envs
    policy.eval()

    obs, mask = vec_env.reset()
    active = torch.ones(b, dtype=torch.bool, device=dev)
    was_truncated = torch.zeros(b, dtype=torch.bool, device=dev)
    ep_success = torch.zeros(b, dtype=torch.bool, device=dev)
    trunc_final_obs = torch.zeros_like(obs)

    obs_list: list[torch.Tensor] = []
    act_list: list[torch.Tensor] = []
    mask_list: list[torch.Tensor] = []
    logp_list: list[torch.Tensor] = []
    val_list: list[torch.Tensor] = []
    rew_list: list[torch.Tensor] = []
    valid_list: list[torch.Tensor] = []

    with torch.no_grad():
        while bool(active.any()):
            action, value, logp = policy(obs, action_masks=mask)
            obs_list.append(obs)
            act_list.append(action)
            mask_list.append(mask)
            logp_list.append(logp)
            val_list.append(value.squeeze(-1))
            valid_list.append(active.clone())

            next_obs, next_mask, reward, terminated, truncated = vec_env.step(
                action, active=active
            )
            rew_list.append(reward)

            arrived_ok = terminated & (vec_env.cur == vec_env.target) & (
                vec_env.elapsed <= vec_env.budget + 1e-6
            )
            ep_success = ep_success | arrived_ok
            if bool(truncated.any()):
                trunc_final_obs = torch.where(
                    truncated[:, None], next_obs, trunc_final_obs
                )
                was_truncated = was_truncated | truncated

            active = active & (~(terminated | truncated))
            obs, mask = next_obs, next_mask

        last_val = torch.zeros(b, dtype=torch.float32, device=dev)
        if bool(was_truncated.any()):
            boot = policy.predict_values(trunc_final_obs).squeeze(-1)
            last_val = torch.where(was_truncated, boot, last_val)

    obs_t = torch.stack(obs_list, dim=0)  # (T, B, D)
    act_t = torch.stack(act_list, dim=0)  # (T, B)
    mask_t = torch.stack(mask_list, dim=0)  # (T, B, K)
    logp_t = torch.stack(logp_list, dim=0)  # (T, B)
    val_t = torch.stack(val_list, dim=0)  # (T, B)
    rew_t = torch.stack(rew_list, dim=0)  # (T, B)
    valid_t = torch.stack(valid_list, dim=0)  # (T, B)

    # Exact per-episode backward GAE across all B episodes simultaneously on device.
    t_len = obs_t.shape[0]
    adv_t = torch.zeros((t_len, b), dtype=torch.float32, device=dev)
    next_val = last_val
    next_adv = torch.zeros(b, dtype=torch.float32, device=dev)
    zeros_b = torch.zeros(b, dtype=torch.float32, device=dev)
    for t in reversed(range(t_len)):
        m_t = valid_t[t]
        v_t = val_t[t]
        delta = rew_t[t] + gamma * next_val - v_t
        cur_adv = delta + gamma * gae_lambda * next_adv
        adv_t[t] = torch.where(m_t, cur_adv, zeros_b)
        next_adv = torch.where(m_t, cur_adv, next_adv)
        next_val = torch.where(m_t, v_t, next_val)
    ret_t = adv_t + val_t

    flat_valid = valid_t.reshape(-1)
    batch: dict[str, torch.Tensor] = {
        "obs": obs_t.reshape(-1, obs_t.shape[-1])[flat_valid],
        "act": act_t.reshape(-1)[flat_valid],
        "mask": mask_t.reshape(-1, mask_t.shape[-1])[flat_valid],
        "logp": logp_t.reshape(-1)[flat_valid],
        "adv": adv_t.reshape(-1)[flat_valid],
        "ret": ret_t.reshape(-1)[flat_valid],
        "val": val_t.reshape(-1)[flat_valid],
    }
    metrics = {
        "episodes": float(b),
        "steps": float(batch["act"].shape[0]),
        "mean_score": float(vec_env.score.mean().item()),
        "mean_pois": float(vec_env.collected_counts().to(torch.float32).mean().item()),
        "mean_narrow_m": float(vec_env.narrow_m.mean().item()),
        "mean_banned_m": float(vec_env.banned_m.mean().item()),
        "success_rate": float(ep_success.to(torch.float32).mean().item()),
    }
    return batch, metrics


def update_policy(
    model: StreetPPOModel,
    batch: dict[str, np.ndarray] | dict[str, torch.Tensor],
    update_passes: int,
    batch_size: int,
    clip_range: float,
    ent_coef: float,
    vf_coef: float,
    max_grad_norm: float,
    *,
    clip_range_vf: float = 0.2,
    target_kl: float | None = 0.03,
) -> dict[str, float]:
    """Run PPO-clip minibatch optimization on ``model.policy``'s device (CUDA or CPU)."""
    policy = model.policy
    optimizer = model.optimizer
    policy.train()
    dev = policy_device(policy)

    obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=dev)
    act = torch.as_tensor(batch["act"], dtype=torch.long, device=dev)
    masks = torch.as_tensor(batch["mask"], dtype=torch.bool, device=dev)
    old_logp = torch.as_tensor(batch["logp"], dtype=torch.float32, device=dev)
    adv = torch.as_tensor(batch["adv"], dtype=torch.float32, device=dev)
    ret = torch.as_tensor(batch["ret"], dtype=torch.float32, device=dev)
    old_val = (
        torch.as_tensor(batch["val"], dtype=torch.float32, device=dev)
        if "val" in batch
        else None
    )

    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    ret_scale = max(float(ret.std().item()), 1.0)

    if hasattr(policy, "actor_parameters") and hasattr(policy, "critic_parameters"):
        actor_params = [p for p in policy.actor_parameters() if p.requires_grad]
        critic_params = [p for p in policy.critic_parameters() if p.requires_grad]
    else:
        actor_params = [
            p
            for name, p in policy.named_parameters()
            if p.requires_grad and ("policy" in name or "action" in name)
        ]
        critic_params = [
            p
            for name, p in policy.named_parameters()
            if p.requires_grad and ("value" in name)
        ]
    seen_ids = {id(p) for p in (*actor_params, *critic_params)}
    other_params = [
        p for p in policy.parameters() if p.requires_grad and id(p) not in seen_ids
    ]

    n = len(act)
    stats: dict[str, float] = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "approx_kl": 0.0,
        "entropy": 0.0,
    }
    stop_early = False
    for _ in range(update_passes):
        if stop_early:
            break
        for idx in torch.randperm(n, device=dev).split(batch_size):
            value, logp, entropy = policy.evaluate_actions(
                obs[idx], act[idx], action_masks=masks[idx]
            )
            log_ratio = logp - old_logp[idx]
            ratio = torch.exp(log_ratio)
            surrogate = torch.min(
                adv[idx] * ratio,
                adv[idx] * torch.clamp(ratio, 1 - clip_range, 1 + clip_range),
            )
            policy_loss = -surrogate.mean()

            v_flat = value.flatten()
            if old_val is not None:
                v_clipped = old_val[idx] + torch.clamp(
                    v_flat - old_val[idx],
                    -clip_range_vf * ret_scale,
                    clip_range_vf * ret_scale,
                )
                vf_unclipped = (v_flat - ret[idx]) ** 2
                vf_clipped_sq = (v_clipped - ret[idx]) ** 2
                value_loss = (
                    0.5 * torch.max(vf_unclipped, vf_clipped_sq).mean() / (ret_scale**2)
                )
            else:
                value_loss = 0.5 * ((v_flat - ret[idx]) ** 2).mean() / (ret_scale**2)

            ent_mean = entropy.mean()
            loss = policy_loss + vf_coef * value_loss - ent_coef * ent_mean
            optimizer.zero_grad()
            loss.backward()
            if actor_params:
                torch.nn.utils.clip_grad_norm_(actor_params, max_grad_norm)
            if critic_params:
                torch.nn.utils.clip_grad_norm_(critic_params, max_grad_norm)
            if other_params:
                torch.nn.utils.clip_grad_norm_(other_params, max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
            stats = {
                "policy_loss": float(policy_loss.item()),
                "value_loss": float(value_loss.item()),
                "approx_kl": approx_kl,
                "entropy": float(ent_mean.item()),
            }
            if target_kl is not None and approx_kl > 1.5 * target_kl:
                stop_early = True
                break
    return stats


def train(
    graph: GraphData,
    epochs: int = 100,
    episodes_per_epoch: int = 16,
    update_passes: int = 6,
    batch_size: int | None = None,
    learning_rate: float = 3e-4,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    clip_range_vf: float = 0.2,
    ent_coef: float = 0.02,
    min_ent_coef: float = 0.008,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    target_kl: float | None = 0.03,
    hidden: int = 128,
    seed: int = 0,
    device: str = "auto",
    num_envs: int | None = None,
    resume: Path | None = None,
    save_best: bool = True,
    checkpoint: Path | None = CHECKPOINT,
    verbose: bool = False,
    log: Callable[[str], None] = print,
    **env_kwargs: Any,
) -> StreetPPOModel:
    """Train permutation-equivariant street-level PPO on GPU (vectorized ``num_envs``) or CPU."""
    resolved_device = resolve_device(device)
    use_vec = num_envs is not None and num_envs > 1
    eff_batch = (
        int(batch_size)
        if batch_size is not None
        else (max(256, min(4096, int(num_envs) * 8)) if use_vec else 256)
    )
    log(
        f"device: {device_summary(resolved_device)} | "
        f"mode: {'vectorized (' + str(num_envs) + ' envs)' if use_vec else 'sequential (' + str(episodes_per_epoch) + ' eps/epoch)'} | "
        f"batch_size: {eff_batch}"
    )

    torch.manual_seed(seed)
    if resolved_device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)

    train_env_kwargs = dict(env_kwargs)
    train_env_kwargs.setdefault("revisit_penalty", 0.05)
    train_env_kwargs.setdefault("u_turn_penalty", 0.15)

    if use_vec:
        assert num_envs is not None
        vec_env = VecBusRouteEnv(
            graph,
            num_envs=num_envs,
            device=resolved_device,
            seed=seed,
            **train_env_kwargs,
        )
        edge_features = vec_env.edge_features
        num_edges = vec_env.K
    else:
        for slot in SLOTS:
            graph.poi_distance_table(slot)
        env = BusRouteEnv(graph, **train_env_kwargs)
        edge_features = env.edge_features
        num_edges = env.K

    if resume is not None:
        model = StreetPPOModel.load(resume, device=resolved_device)
        for group in model.optimizer.param_groups:
            group["lr"] = learning_rate
        log(f"resumed weights from {resume}")
    else:
        policy = StreetEdgePolicy(
            num_edges=num_edges,
            edge_features=edge_features,
            global_features=GLOBAL_FEATURES,
            hidden_dim=hidden,
        )
        model = StreetPPOModel(policy, learning_rate=learning_rate, device=resolved_device)

    rng = np.random.default_rng(seed)
    total_steps = 0
    ent_floor = min(float(min_ent_coef), float(ent_coef))
    best_score = -float("inf")
    saved_any = False
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        progress = (epoch - 1) / max(epochs, 1)
        lr_now = learning_rate * (1.0 - 0.9 * progress)
        ent_now = ent_coef + (ent_floor - ent_coef) * progress
        for group in model.optimizer.param_groups:
            group["lr"] = lr_now

        if use_vec:
            batch, ep_metrics = collect_vectorized_epoch(
                vec_env, model.policy, gamma, gae_lambda
            )
            step_count = int(ep_metrics["steps"])
            total_steps += step_count
            stats = update_policy(
                model,
                batch,
                update_passes,
                eff_batch,
                clip_range,
                ent_now,
                vf_coef,
                max_grad_norm,
                clip_range_vf=clip_range_vf,
                target_kl=target_kl,
            )
            dt_ep = max(time.perf_counter() - t_ep, 1e-6)
            elapsed_total = time.perf_counter() - t_start
            eta_s = (elapsed_total / epoch) * (epochs - epoch)
            mean_score = ep_metrics["mean_score"]
            succ = ep_metrics["success_rate"]
            is_best = (not save_best) or (mean_score > best_score)
            if save_best and mean_score > best_score:
                best_score = mean_score
                if checkpoint is not None:
                    model.save(checkpoint)
                    saved_any = True
            star = " *" if (save_best and is_best and checkpoint is not None) else ""
            log(
                f"epoch {epoch:4d}/{epochs} | {int(ep_metrics['episodes'])} eps, "
                f"{step_count:,} steps (total {total_steps:,}) | "
                f"{step_count / dt_ep:,.0f} steps/s | "
                f"score={mean_score:.2f} ({ep_metrics['mean_pois']:.1f} POIs) "
                f"narrow={ep_metrics['mean_narrow_m']:.0f}m banned={ep_metrics['mean_banned_m']:.0f}m "
                f"succ={succ:.2f} | pi={stats['policy_loss']:.3f} vf={stats['value_loss']:.3f} "
                f"kl={stats['approx_kl']:.4f} ent={stats['entropy']:.3f} | "
                f"elapsed {_format_duration(elapsed_total)} ETA {_format_duration(eta_s)}{star}"
            )
        else:
            log(f"=== EPOCH {epoch}/{epochs} ===")
            model.policy.eval()
            episodes = []
            for k in range(1, episodes_per_epoch + 1):
                ep = run_episode(
                    env,
                    model.policy,
                    seed=int(rng.integers(2**31)),
                    verbose=verbose,
                    log=log,
                )
                episodes.append(ep)
                i = ep["info"]
                log(
                    f"  episode {k}/{episodes_per_epoch}: {i['start_name']} -> {i['end_name']}  "
                    f"steps={i['steps']}  return={i['return']:+.2f}  poi_score={i['score']:.2f} "
                    f"({i['pois']} POIs)  narrow={i['narrow_m']:.0f}m  "
                    f"{i['elapsed_min']:.0f}/{i['budget_min']:.0f} min  "
                    f"{'reached B' if i['success'] else 'FAILED'}"
                )

            parts: dict[str, list[np.ndarray]] = {
                k: [] for k in ("obs", "act", "mask", "logp", "adv", "ret", "val")
            }
            for ep in episodes:
                adv, ret = compute_gae(
                    ep["reward"], ep["value"], ep["last_value"], gamma, gae_lambda
                )
                for k, v in (
                    ("obs", ep["obs"]),
                    ("act", ep["act"]),
                    ("mask", ep["mask"]),
                    ("logp", ep["logp"]),
                    ("adv", adv),
                    ("ret", ret),
                    ("val", ep["value"]),
                ):
                    parts[k].append(np.asarray(v))
            seq_batch = {k: np.concatenate(v) for k, v in parts.items()}
            total_steps += len(seq_batch["act"])

            stats = update_policy(
                model,
                seq_batch,
                update_passes,
                eff_batch,
                clip_range,
                ent_now,
                vf_coef,
                max_grad_norm,
                clip_range_vf=clip_range_vf,
                target_kl=target_kl,
            )
            mean_score = float(np.mean([e["info"]["score"] for e in episodes]))
            if save_best and mean_score > best_score:
                best_score = mean_score
                if checkpoint is not None:
                    model.save(checkpoint)
                    saved_any = True
            log(
                f"  -> learn: {len(episodes)} episodes, {len(seq_batch['act'])} steps (total {total_steps}) | "
                f"mean poi_score={mean_score:.2f} "
                f"success={np.mean([e['info']['success'] for e in episodes]):.2f} "
                f"pi_loss={stats['policy_loss']:.3f} value_loss={stats['value_loss']:.3f} "
                f"kl={stats['approx_kl']:.4f} ent={stats['entropy']:.3f}"
            )

    if checkpoint is not None and (not save_best or not saved_any):
        model.save(checkpoint)
    return model


# ---------------------------------------------------------------- baselines
def _pick_random(
    obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator, _model: Any
) -> int:
    return int(rng.choice(np.flatnonzero(mask)))


def _pick_shortest(
    obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator, _model: Any
) -> int:
    ef = (len(obs) - GLOBAL_FEATURES) // len(mask)
    progress = obs[: len(mask) * ef].reshape(len(mask), ef)[:, 3]
    return int(np.argmax(np.where(mask, progress, -np.inf)))


def _pick_greedy(
    obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator, _model: Any
) -> int:
    ef = (len(obs) - GLOBAL_FEATURES) // len(mask)
    f = obs[: len(mask) * ef].reshape(len(mask), ef)
    value = f[:, 5] * 10 + f[:, 4] + 0.01 * f[:, 3] - 0.1 * f[:, 6] - 0.2 * f[:, 7]
    return int(np.argmax(np.where(mask, value, -np.inf)))


def _pick_ppo(
    obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator, model: StreetPPOModel
) -> int:
    action, _ = model.predict(obs, action_masks=mask, deterministic=True)
    return int(action)


POLICIES = {
    "random": _pick_random,
    "shortest": _pick_shortest,
    "greedy": _pick_greedy,
    "ppo": _pick_ppo,
}


def evaluate(
    graph: GraphData,
    policy: str,
    model: StreetPPOModel | None = None,
    episodes: int = 30,
    seed: int = 1000,
    *,
    num_rollouts: int = 1,
    anti_loop: bool = True,
    temperature: float = 1.35,
    **env_kwargs: Any,
) -> dict[str, Any]:
    """Evaluate a policy over ``episodes`` fixed scenarios for apples-to-apples comparison."""
    if (
        isinstance(num_rollouts, bool)
        or not isinstance(num_rollouts, int)
        or num_rollouts < 1
    ):
        raise ValueError("num_rollouts must be a positive integer")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    resolved_env_kwargs = dict(env_kwargs)
    if (
        policy == "ppo"
        and model is not None
        and "edge_features" not in resolved_env_kwargs
    ):
        resolved_env_kwargs["edge_features"] = infer_edge_features(
            model, graph.max_degree
        )
    pick, env = POLICIES[policy], BusRouteEnv(graph, **resolved_env_kwargs)
    rng = np.random.default_rng(seed)
    scores, wins, pois, narrows, banneds = [], [], [], [], []
    for ep in range(episodes):
        if policy == "ppo":
            assert model is not None
            best_info: dict[str, Any] | None = None
            best_ret = -float("inf")
            for k in range(num_rollouts):
                obs, _ = env.reset(seed=seed + ep)
                done, info, ep_ret = False, {}, 0.0
                deterministic = k == 0
                r_rng = (
                    None
                    if deterministic
                    else np.random.default_rng(seed + ep * 1009 + k)
                )
                temp = (
                    1.0
                    if (deterministic or num_rollouts <= 2)
                    else 1.0 + (temperature - 1.0) * (k - 1) / (num_rollouts - 2)
                )
                prev_node: int | None = None
                since_poi_edges: set[int] = set()
                block_u_turn = not deterministic
                while not done:
                    mask = env.action_masks()
                    if anti_loop:
                        mask = refine_anti_loop_mask(
                            env,
                            mask,
                            prev_node,
                            since_poi_edges,
                            block_u_turn=block_u_turn,
                        )
                    if deterministic:
                        act = _pick_ppo(obs, mask, rng, model)
                    else:
                        assert r_rng is not None
                        act = sample_masked_action(
                            model, obs, mask, r_rng, temperature=temp
                        )
                    old_cur = env.cur
                    obs, r, term, trunc, info = env.step(act)
                    ep_ret += r
                    if anti_loop:
                        if info["gained_score"] > 0.0:
                            since_poi_edges.clear()
                            prev_node = None
                        else:
                            since_poi_edges.add(int(info["edge_idx"]))
                            prev_node = old_cur
                    done = term or trunc
                if best_info is None or (info["success"], ep_ret) > (
                    best_info["success"],
                    best_ret,
                ):
                    best_info, best_ret = info, ep_ret
            assert best_info is not None
            info = best_info
        else:
            obs, _ = env.reset(seed=seed + ep)
            done, info = False, {}
            while not done:
                obs, _, term, trunc, info = env.step(
                    pick(obs, env.action_masks(), rng, model)
                )
                done = term or trunc
        scores.append(info["score"])
        wins.append(info["success"])
        pois.append(info["pois"])
        narrows.append(info["narrow_m"])
        banneds.append(info.get("banned_m", 0.0))
    return {
        "policy": policy,
        "mean_score": float(np.mean(scores)),
        "mean_pois": float(np.mean(pois)),
        "mean_narrow_m": float(np.mean(narrows)),
        "mean_banned_m": float(np.mean(banneds)),
        "success_rate": float(np.mean(wins)),
    }


__all__ = [
    "CHECKPOINT",
    "CHECKPOINT_FULL",
    "POLICIES",
    "collect_vectorized_epoch",
    "compute_gae",
    "evaluate",
    "refine_anti_loop_mask",
    "run_episode",
    "train",
    "update_policy",
]
