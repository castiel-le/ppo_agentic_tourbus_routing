"""Tests for street-level BusRouteEnv, StreetEdgePolicy, GPU/CPU device resolution, GAE, and PPO."""

import numpy as np
import pytest
import torch

from backend.core.config.paths import REDUCED_NODES_FILE
from backend.core.config.road_classes import NARROW_WIDTH_M
from backend.core.ppo.device import resolve_device
from backend.core.ppo.env import (
    EDGE_FEATURES,
    GLOBAL_FEATURES,
    LEGACY_EDGE_FEATURES,
    BusRouteEnv,
    GraphData,
    infer_edge_features,
)

pytestmark = pytest.mark.skipif(
    not REDUCED_NODES_FILE.exists(),
    reason="run scripts/reduce_graph.py first",
)


@pytest.fixture(scope="module")
def graph():
    return GraphData.load()


def test_resolve_device():
    assert resolve_device("cpu") == "cpu"
    expected_auto = "cuda" if torch.cuda.is_available() else "cpu"
    assert resolve_device("auto") == expected_auto
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            resolve_device("cuda")
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_episode_always_ends_at_target_in_budget(graph):
    env = BusRouteEnv(graph)
    rng = np.random.default_rng(0)
    for seed in range(3):
        env.reset(seed=seed)
        done, info = False, {}
        while not done:
            mask = env.action_masks()
            assert mask.any()
            _, _, term, trunc, info = env.step(int(rng.choice(np.flatnonzero(mask))))
            done = term or trunc
        assert info["success"] == 1.0
        assert env.elapsed <= env.budget + 1e-6


def test_invalid_action_rejected(graph):
    env = BusRouteEnv(graph)
    env.reset(seed=0)
    bad = (
        int(np.flatnonzero(~env.action_masks())[0])
        if (~env.action_masks()).any()
        else env.K
    )
    with pytest.raises(ValueError):
        env.step(bad)


def test_poi_to_poi_names_in_info(graph):
    env = BusRouteEnv(graph)
    valid_names = set(graph.poi_names) | set(graph.hub_names.values())
    _, reset_info = env.reset(seed=42)
    assert reset_info["start"] != reset_info["end"]
    assert reset_info["start_name"] in valid_names
    assert reset_info["end_name"] in valid_names
    assert 15.0 - 1e-6 <= reset_info["budget_min"] <= 240.0 + 1e-6

    _, named = env.reset(seed=0, options={"start": "P001", "end": "P003"})
    assert named["start_name"] == graph.poi_names[graph.poi_by_id["P001"]]
    assert named["end_name"] == graph.poi_names[graph.poi_by_id["P003"]]


def test_street_edge_policy_permutation_equivariance_and_save_load(graph, tmp_path):
    from safetensors import safe_open

    from backend.core.ppo.policy import StreetEdgePolicy, StreetPPOModel

    env = BusRouteEnv(graph)
    obs, _ = env.reset(seed=0)
    dev = resolve_device("auto")
    torch.manual_seed(0)
    policy = StreetEdgePolicy(
        num_edges=graph.max_degree,
        edge_features=EDGE_FEATURES,
        global_features=GLOBAL_FEATURES,
        hidden_dim=16,
    )
    model = StreetPPOModel(policy, device=dev)
    k = graph.max_degree
    perm = list(reversed(range(k)))
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0)
    edge_block = obs_t[:, : k * EDGE_FEATURES].reshape(1, k, EDGE_FEATURES)
    glob_block = obs_t[:, k * EDGE_FEATURES :]
    perm_obs = torch.cat([edge_block[:, perm, :].reshape(1, -1), glob_block], dim=-1)

    with torch.no_grad():
        logits_orig = model.policy.forward_actor(obs_t)[0]
        logits_perm = model.policy.forward_actor(perm_obs)[0]
        val_orig = model.policy.predict_values(obs_t)
        val_perm = model.policy.predict_values(perm_obs)
    assert torch.allclose(logits_perm, logits_orig[perm], atol=1e-5)
    assert torch.allclose(val_perm, val_orig, atol=1e-5)

    ckpt = tmp_path / "street_equiv.safetensors"
    model.save(ckpt)
    with safe_open(str(ckpt), framework="pt", device="cpu") as handle:
        meta = handle.metadata()
        assert meta["arch"] == "StreetEdgePolicy"
        assert int(meta["edge_features"]) == EDGE_FEATURES
        assert int(meta["hidden_dim"]) == 16

    reloaded = StreetPPOModel.load(ckpt, device=dev)
    with torch.no_grad():
        assert torch.allclose(
            reloaded.policy.forward_actor(obs_t),
            logits_orig.unsqueeze(0),
            atol=1e-6,
        )


def test_update_policy_decoupled_actor_critic_grad_clipping(graph):
    from backend.core.ppo.policy import StreetEdgePolicy, StreetPPOModel
    from backend.core.ppo.train import compute_gae, run_episode, update_policy

    env = BusRouteEnv(graph, max_episode_steps=20)
    torch.manual_seed(0)
    policy = StreetEdgePolicy(
        num_edges=graph.max_degree,
        edge_features=EDGE_FEATURES,
        global_features=GLOBAL_FEATURES,
        hidden_dim=16,
    )
    model = StreetPPOModel(policy, device=resolve_device("auto"))
    ep = run_episode(env, model.policy, seed=0)
    adv, ret = compute_gae(ep["reward"], ep["value"], ep["last_value"], 0.995, 0.95)
    scaled_ret = ret + 1000.0
    batch = {
        "obs": np.asarray(ep["obs"]),
        "act": np.asarray(ep["act"]),
        "mask": np.asarray(ep["mask"]),
        "logp": np.asarray(ep["logp"]),
        "adv": adv,
        "ret": scaled_ret,
        "val": np.asarray(ep["value"]),
    }
    before = [p.detach().clone() for p in model.policy.actor_parameters()]
    stats = update_policy(
        model,
        batch,
        update_passes=2,
        batch_size=max(4, len(ep["act"])),
        clip_range=0.2,
        ent_coef=0.02,
        vf_coef=0.5,
        max_grad_norm=0.5,
        target_kl=None,
    )
    after = [p.detach().clone() for p in model.policy.actor_parameters()]
    actor_delta = sum(float((a - b).abs().sum().item()) for a, b in zip(after, before))
    assert actor_delta > 1e-4
    assert np.isfinite(stats["value_loss"]) and np.isfinite(stats["policy_loss"])


def test_road_width_reward_penalizes_narrow_and_unknown(graph):
    env = BusRouteEnv(graph)
    narrow_idx = int(np.flatnonzero(graph.narrow)[0])
    wide_idx = int(np.flatnonzero(np.isfinite(graph.width) & (~graph.narrow))[0])
    unknown_idx = int(np.flatnonzero(~np.isfinite(graph.width))[0])

    assert env._width_reward(wide_idx) == 0.0
    assert env._width_reward(unknown_idx) < 0.0
    assert env._width_reward(narrow_idx) < 0.0

    narrow_per_km = env._width_reward(narrow_idx) / (graph.length[narrow_idx] / 1000.0)
    unknown_per_km = env._width_reward(unknown_idx) / (
        graph.length[unknown_idx] / 1000.0
    )
    assert narrow_per_km < unknown_per_km <= -env.unknown_width_penalty + 1e-9
    assert graph.width[narrow_idx] < NARROW_WIDTH_M


def test_ppo_smoke(graph, tmp_path):
    from backend.core.ppo.train import evaluate, train

    model = train(
        graph,
        epochs=2,
        episodes_per_epoch=2,
        batch_size=64,
        update_passes=1,
        hidden=16,
        device="auto",
        checkpoint=tmp_path / "m.safetensors",
        log=lambda *_: None,
    )
    row = evaluate(graph, "ppo", model, episodes=2)
    assert 0.0 <= row["success_rate"] <= 1.0


def test_verbose_logs_every_step(graph, tmp_path):
    from backend.core.ppo.train import run_episode, train

    model = train(
        graph,
        epochs=1,
        episodes_per_epoch=1,
        batch_size=16,
        update_passes=1,
        hidden=8,
        max_episode_steps=15,
        device="auto",
        checkpoint=tmp_path / "v.safetensors",
        log=lambda *_: None,
    )
    lines: list[str] = []
    env = BusRouteEnv(graph, max_episode_steps=15)
    ep = run_episode(env, model.policy, seed=0, verbose=True, log=lines.append)

    step_lines = [line for line in lines if line.startswith("    step ")]
    assert lines[0].startswith("  [start] ")
    assert "node " not in lines[0]
    assert len(step_lines) == ep["info"]["steps"]


def test_gae_matches_hand_computation():
    from backend.core.ppo.train import compute_gae

    adv, ret = compute_gae([1.0, 2.0], [0.5, 1.0], 0.0, 1.0, 1.0)
    assert np.allclose(adv, [2.5, 1.0])
    assert np.allclose(ret, [3.0, 2.0])


def test_anti_loop_features_u_turn_penalty_and_legacy_13_features(graph, tmp_path):
    from backend.core.ppo.policy import StreetEdgePolicy, StreetPPOModel, sample_masked_action
    from backend.core.ppo.solver import RouteRequest, StreetContext, StreetPPOSolver
    from backend.core.ppo.train import train

    assert EDGE_FEATURES == 15
    assert LEGACY_EDGE_FEATURES == 13

    env13 = BusRouteEnv(graph, edge_features=LEGACY_EDGE_FEATURES)
    obs13, _ = env13.reset(
        seed=0, options={"start": "H01", "end": "H04", "budget_s": 5400.0}
    )
    assert obs13.shape == (graph.max_degree * LEGACY_EDGE_FEATURES + GLOBAL_FEATURES,)

    end_idx = graph.point_by_id["H04"][0]
    to_end = graph.to_target("morning", end_idx)
    origin = next_node = None
    for e_idx in range(len(graph.dst)):
        u = int(graph.src[e_idx])
        v = int(graph.dst[e_idx])
        if u == v or u == end_idx or v == end_idx:
            continue
        if (
            v in graph.pois_at
            or not np.isfinite(to_end[v])
            or float(to_end[v]) > 1800.0
        ):
            continue
        lo_v, hi_v = int(graph.indptr[v]), int(graph.indptr[v + 1])
        if u in graph.dst[lo_v:hi_v]:
            origin, next_node = u, v
            break
    assert origin is not None and next_node is not None

    env = BusRouteEnv(graph, u_turn_penalty=0.15, revisit_penalty=0.05)
    env_zero = BusRouteEnv(graph, u_turn_penalty=0.0, revisit_penalty=0.05)
    opts = {"start": origin, "end": "H04", "start_minute": 480, "budget_s": 5400.0}
    obs0, _ = env.reset(seed=0, options=opts)
    env_zero.reset(seed=0, options=opts)
    k = graph.max_degree
    f0 = obs0[: k * EDGE_FEATURES].reshape(k, EDGE_FEATURES)
    assert np.allclose(f0[:, 13], 0.0)
    assert np.allclose(f0[:, 14], 0.0)

    chosen_action = int(np.flatnonzero(env._cand[2] == next_node)[0])
    chosen_edge = int(env._cand[0][chosen_action])
    assert env.action_masks()[chosen_action]

    obs1, _, term, trunc, _ = env.step(chosen_action)
    env_zero.step(chosen_action)
    assert not (term or trunc)
    f1 = obs1[: k * EDGE_FEATURES].reshape(k, EDGE_FEATURES)
    u_turn_slot = int(np.flatnonzero(env._cand[2] == origin)[0])
    assert f1[u_turn_slot, 13] == pytest.approx(1.0)
    assert env._edge_visits.get(chosen_edge, 0) == 1
    assert env._just_collected_poi is False

    obs2, r_pen, term2, trunc2, _ = env.step(u_turn_slot)
    _, r_zero, _, _, _ = env_zero.step(u_turn_slot)
    assert not (term2 or trunc2)
    assert r_pen == pytest.approx(r_zero - 0.15)
    f2 = obs2[: k * EDGE_FEATURES].reshape(k, EDGE_FEATURES)
    back_uv_slot = int(np.flatnonzero(env._cand[0] == chosen_edge)[0])
    assert f2[back_uv_slot, 14] == pytest.approx(1.0 / 3.0)

    dev = resolve_device("auto")
    torch.manual_seed(0)
    model = StreetPPOModel(
        StreetEdgePolicy(
            num_edges=graph.max_degree,
            edge_features=LEGACY_EDGE_FEATURES,
            global_features=GLOBAL_FEATURES,
            hidden_dim=16,
        ),
        device=dev,
    )
    rng = np.random.default_rng(7)
    sampled = sample_masked_action(
        model, obs13, env13.action_masks(), rng, temperature=1.5
    )
    assert env13.action_masks()[sampled]
    with pytest.raises(ValueError):
        sample_masked_action(model, obs13, env13.action_masks(), rng, temperature=0.0)

    legacy_ckpt = tmp_path / "legacy13.safetensors"
    train(
        graph,
        epochs=1,
        episodes_per_epoch=2,
        batch_size=16,
        update_passes=1,
        hidden=8,
        edge_features=LEGACY_EDGE_FEATURES,
        max_episode_steps=300,
        device=dev,
        checkpoint=legacy_ckpt,
        log=lambda *_: None,
    )
    loaded = StreetPPOModel.load(legacy_ckpt, device=dev)
    assert infer_edge_features(loaded, graph.max_degree) == LEGACY_EDGE_FEATURES

    all_edges_here = [int(e) for e in env13._cand[0]]
    m_filtered = StreetPPOSolver._refine_anti_loop_mask(
        env13,
        env13.action_masks(),
        prev_node=None,
        since_poi_edges={all_edges_here[0]},
    )
    if int(env13.action_masks().sum()) > 1:
        assert not m_filtered[0]
    m_fallback = StreetPPOSolver._refine_anti_loop_mask(
        env13,
        env13.action_masks(),
        prev_node=None,
        since_poi_edges=set(all_edges_here),
    )
    assert m_fallback.any()

    # U-turn masking must block backtracking and >= 150 deg reversals when a forward edge exists.
    m_no_uturn = StreetPPOSolver._refine_anti_loop_mask(
        env,
        env.action_masks(),
        prev_node=origin,
        since_poi_edges=set(),
        block_u_turn=True,
        prev_edge=chosen_edge,
    )
    if int(env.action_masks().sum()) > 1:
        assert not m_no_uturn[u_turn_slot]

    solver = StreetPPOSolver(legacy_ckpt, model=loaded, num_rollouts=2, anti_loop=True)
    walk = solver.solve(
        StreetContext(graph=graph),
        RouteRequest(start="H01", end="H04", budget_min=90.0),
    )
    assert walk.nodes[0] == graph.point_by_id["H01"][0]
    assert walk.nodes[-1] == graph.point_by_id["H04"][0]


def test_rush_hour_central_ring_ban_enforced_in_env_and_dijkstra(graph):
    """During ban_noon (10:30-12:00) & ban_evening (16:30-19:00), deep-in-ring edges are blocked."""
    from backend.core.graph.loader import NoRoadRouteError
    from backend.core.ppo.solver import RouteRequest, StreetContext, StreetDijkstraSolver

    assert int(graph.edge_banned.sum()) > 1000

    # Deep-in-ring POI (P009: Da Nang Cathedral) is reachable at 08:00 (morning),
    # but legally unreachable at 11:00 (ban_noon) and 17:00 (ban_evening).
    dijkstra = StreetDijkstraSolver()
    ctx = StreetContext(graph=graph)
    morning_walk = dijkstra.solve(
        ctx, RouteRequest.from_departure("H01", "P009", 60.0, departure="08:00")
    )
    assert morning_walk.banned_m == 0.0
    for ban_time in ("11:00", "17:00"):
        with pytest.raises(NoRoadRouteError):
            dijkstra.solve(
                ctx, RouteRequest.from_departure("H01", "P009", 60.0, departure=ban_time)
            )

    # Hub-to-hub trip H01 -> H04 during ban hours must detour cleanly with 0 m on banned edges.
    from backend.core.config.road_classes import BAN_SLOTS

    for ban_time, minute, budget_min in (("11:00", 660, 50.0), ("17:00", 1020, 90.0)):
        detour = dijkstra.solve(
            ctx, RouteRequest.from_departure("H01", "H04", budget_min, departure=ban_time)
        )
        assert detour.banned_m == 0.0
        assert all(not graph.edge_banned[e] for e in detour.edges)

        env = BusRouteEnv(graph)
        env.reset(
            seed=0,
            options={
                "start": "H01",
                "end": "H04",
                "start_minute": minute,
                "budget_s": budget_min * 60.0,
            },
        )
        rng = np.random.default_rng(0)
        done, info = False, {}
        while not done:
            mask = env.action_masks()
            assert mask.any()
            if env._slot() in BAN_SLOTS:
                edges_here = env._cand[0]
                for a in np.flatnonzero(mask):
                    assert not graph.edge_banned[edges_here[a]]
            _, _, term, trunc, info = env.step(int(rng.choice(np.flatnonzero(mask))))
            done = term or trunc
        assert info["success"] == 1.0
        assert info["banned_m"] == 0.0


def test_vec_env_exact_parity_with_single_env(graph):
    """GPU/CPU VecBusRouteEnv must match BusRouteEnv obs, masks, rewards, and ban rules."""
    from backend.core.ppo.vec_env import VecBusRouteEnv

    dev = resolve_device("auto")
    for start_minute in (480, 1020):  # 08:00 morning & 17:00 rush-hour ban
        opts = {"start": "H01", "end": "H04", "start_minute": start_minute, "budget_s": 5400.0}
        ref = BusRouteEnv(graph, revisit_penalty=0.05, u_turn_penalty=0.15)
        vec = VecBusRouteEnv(graph, num_envs=2, device=dev, revisit_penalty=0.05, u_turn_penalty=0.15)

        ref_obs, _ = ref.reset(seed=0, options=opts)
        vec_obs, vec_mask = vec.reset(options=opts)

        rng = np.random.default_rng(123 + start_minute)
        for _ in range(35):
            ref_mask = ref.action_masks()
            assert np.array_equal(vec_mask[0].cpu().numpy(), ref_mask)
            assert np.allclose(vec_obs[0].cpu().numpy(), ref_obs, atol=1e-4)

            act = int(rng.choice(np.flatnonzero(ref_mask)))
            ref_obs, ref_r, ref_term, ref_trunc, ref_info = ref.step(act)
            vec_obs, vec_mask, vec_r, vec_term, vec_trunc = vec.step(
                torch.tensor([act, act], dtype=torch.long, device=dev)
            )
            assert float(vec_r[0].item()) == pytest.approx(ref_r, abs=1e-4)
            assert bool(vec_term[0].item()) == ref_term
            assert bool(vec_trunc[0].item()) == ref_trunc
            assert float(vec.score[0].item()) == pytest.approx(ref.score, abs=1e-4)
            assert float(vec.narrow_m[0].item()) == pytest.approx(ref.narrow_m, abs=1e-3)
            assert float(vec.banned_m[0].item()) == pytest.approx(ref.banned_m, abs=1e-3)
            if ref_term or ref_trunc:
                break


def test_vectorized_gpu_train_and_resume_safetensors(graph, tmp_path):
    """Vectorized training (--envs) saves a valid .safetensors checkpoint and supports --resume."""
    from backend.core.ppo.train import evaluate, train

    ckpt = tmp_path / "vec_ppo.safetensors"
    model = train(
        graph,
        epochs=2,
        num_envs=8,
        update_passes=2,
        batch_size=128,
        hidden=16,
        max_episode_steps=120,
        device="auto",
        checkpoint=ckpt,
        log=lambda *_: None,
    )
    assert ckpt.is_file()
    resumed = train(
        graph,
        epochs=1,
        num_envs=8,
        update_passes=1,
        batch_size=128,
        hidden=16,
        max_episode_steps=120,
        device="auto",
        resume=ckpt,
        checkpoint=ckpt,
        log=lambda *_: None,
    )
    row = evaluate(graph, "ppo", resumed, episodes=2)
    assert 0.0 <= row["success_rate"] <= 1.0
    assert row["mean_banned_m"] >= 0.0


