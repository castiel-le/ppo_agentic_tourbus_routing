"""GPU-native vectorized street-level tour-bus environment for batched PPO rollouts."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from backend.core.config.road_classes import (
    BAN_SLOTS,
    DEFAULT_WIDTH_M,
    MAX_WIDTH_NORM_M,
    NARROW_WIDTH_M,
    SLOTS,
)
from backend.core.ppo.device import resolve_device
from backend.core.ppo.env import (
    EDGE_FEATURES,
    GLOBAL_FEATURES,
    LEGACY_EDGE_FEATURES,
    GraphData,
)
from backend.core.utils.timeslots import slot_of

_SLOT_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(SLOTS)}
_MORNING_IDX: int = _SLOT_TO_IDX["morning"]
_BAN_SLOT_MASK: tuple[bool, ...] = tuple(s in BAN_SLOTS for s in SLOTS)


class VecBusRouteEnv:
    """Vectorized PyTorch environment stepping ``num_envs`` trips in lockstep on GPU or CPU.

    Holds the road graph, 5-slot travel times, precomputed reverse-Dijkstra tables,
    road widths, and rush-hour central-ring ban masks directly on ``device`` so
    batched rollouts run with zero per-step CPU/GPU synchronization.
    """

    def __init__(
        self,
        graph: GraphData,
        num_envs: int,
        *,
        device: str | torch.device = "auto",
        edge_features: int = EDGE_FEATURES,
        max_episode_steps: int = 1000,
        budget_factor: tuple[float, float] = (1.2, 6.0),
        min_extra_min: float = 10.0,
        max_extra_min: float = 60.0,
        max_budget_min: float = 240.0,
        include_hubs: bool = True,
        time_penalty: float = 0.01,
        progress_coef: float = 0.02,
        revisit_penalty: float = 0.05,
        u_turn_penalty: float = 0.15,
        narrow_penalty: float = 1.0,
        unknown_width_penalty: float = 0.05,
        ban_penalty: float = 10.0,
        success_bonus: float = 1.0,
        fail_penalty: float = 5.0,
        safety_margin: float = 1.05,
        seed: int = 0,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        if edge_features not in (LEGACY_EDGE_FEATURES, EDGE_FEATURES):
            raise ValueError(
                f"edge_features must be {LEGACY_EDGE_FEATURES} or {EDGE_FEATURES}"
            )
        resolved = (
            str(device)
            if isinstance(device, torch.device)
            else resolve_device(device)
        )
        self.device = torch.device(resolved)
        self.g = graph
        self.num_envs = int(num_envs)
        self.n_nodes = int(graph.n)
        self.n_edges = int(len(graph.dst))
        self.K = int(graph.max_degree)
        self.edge_features = int(edge_features)
        self.obs_dim = self.K * self.edge_features + GLOBAL_FEATURES
        self.max_steps = int(max_episode_steps)
        self.budget_factor = budget_factor
        self.min_extra_s = float(min_extra_min) * 60.0
        self.max_extra_s = max(float(max_extra_min), float(min_extra_min)) * 60.0
        self.max_budget_s = float(max_budget_min) * 60.0
        self.include_hubs = bool(include_hubs)
        self.time_penalty = float(time_penalty)
        self.progress_coef = float(progress_coef)
        self.revisit_penalty = float(revisit_penalty)
        self.u_turn_penalty = float(u_turn_penalty)
        self.narrow_penalty = float(narrow_penalty)
        self.unknown_width_penalty = float(unknown_width_penalty)
        self.ban_penalty = float(ban_penalty)
        self.success_bonus = float(success_bonus)
        self.fail_penalty = float(fail_penalty)
        self.margin = float(safety_margin)

        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(int(seed))

        self._build_static_tensors()
        self._alloc_state()

    def _build_static_tensors(self) -> None:
        g = self.g
        n, k = self.n_nodes, self.K
        n_slots = len(SLOTS)

        edge_exists = np.zeros((n, k), dtype=bool)
        edge_id = np.zeros((n, k), dtype=np.int64)
        edge_dst = np.zeros((n, k), dtype=np.int64)
        edge_len_m = np.zeros((n, k), dtype=np.float32)
        edge_time = np.zeros((n_slots, n, k), dtype=np.float32)
        edge_narrow = np.zeros((n, k), dtype=np.float32)
        edge_width_norm = np.full(
            (n, k), DEFAULT_WIDTH_M / MAX_WIDTH_NORM_M, dtype=np.float32
        )
        edge_unknown_w = np.zeros((n, k), dtype=np.float32)
        edge_width_rew = np.zeros((n, k), dtype=np.float32)
        edge_banned = np.zeros((n, k), dtype=bool)

        # Precompute per-edge static arrays once on CPU, then pack into dense (N, K) tables.
        deg = np.diff(g.indptr)
        finite_w = np.isfinite(g.width)
        len_km = g.length / 1000.0
        safe_w = np.where(g.narrow, g.width, NARROW_WIDTH_M)
        w_rew_flat = np.where(
            finite_w,
            np.where(
                g.narrow,
                -self.narrow_penalty
                * len_km
                * (1.0 + (NARROW_WIDTH_M - safe_w) / NARROW_WIDTH_M),
                0.0,
            ),
            -self.unknown_width_penalty * len_km,
        ).astype(np.float32)
        w_norm_flat = np.where(
            finite_w,
            np.clip(g.width / MAX_WIDTH_NORM_M, 0.0, 1.0),
            DEFAULT_WIDTH_M / MAX_WIDTH_NORM_M,
        ).astype(np.float32)
        unk_flat = (~finite_w).astype(np.float32)

        # Vectorized scatter from CSR into (N, K).
        if self.n_edges > 0:
            edge_indices = np.arange(self.n_edges, dtype=np.int64)
            local_slot = edge_indices - g.indptr[g.src]
            u_idx = g.src
            edge_exists[u_idx, local_slot] = True
            edge_id[u_idx, local_slot] = edge_indices
            edge_dst[u_idx, local_slot] = g.dst
            edge_len_m[u_idx, local_slot] = g.length.astype(np.float32)
            edge_narrow[u_idx, local_slot] = g.narrow.astype(np.float32)
            edge_width_norm[u_idx, local_slot] = w_norm_flat
            edge_unknown_w[u_idx, local_slot] = unk_flat
            edge_width_rew[u_idx, local_slot] = w_rew_flat
            edge_banned[u_idx, local_slot] = g.edge_banned
            for s_idx, slot in enumerate(SLOTS):
                edge_time[s_idx, u_idx, local_slot] = g.time[slot].astype(np.float32)

        dev = self.device
        self.edge_exists = torch.as_tensor(edge_exists, dtype=torch.bool, device=dev)
        self.edge_id = torch.as_tensor(edge_id, dtype=torch.long, device=dev)
        self.edge_dst = torch.as_tensor(edge_dst, dtype=torch.long, device=dev)
        self.edge_len_m = torch.as_tensor(edge_len_m, dtype=torch.float32, device=dev)
        self.edge_len_feat = torch.clamp(self.edge_len_m / 1000.0, max=5.0)
        self.edge_time = torch.as_tensor(edge_time, dtype=torch.float32, device=dev)
        self.edge_narrow = torch.as_tensor(edge_narrow, dtype=torch.float32, device=dev)
        self.edge_width_norm = torch.as_tensor(
            edge_width_norm, dtype=torch.float32, device=dev
        )
        self.edge_unknown_w = torch.as_tensor(
            edge_unknown_w, dtype=torch.float32, device=dev
        )
        self.edge_width_rew = torch.as_tensor(
            edge_width_rew, dtype=torch.float32, device=dev
        )
        self.edge_banned = torch.as_tensor(edge_banned, dtype=torch.bool, device=dev)

        # Time-slot lookup by minute-of-day [0..1439].
        slot_by_min = np.array(
            [_SLOT_TO_IDX[slot_of(m)] for m in range(1440)], dtype=np.int64
        )
        self.slot_by_minute = torch.as_tensor(slot_by_min, dtype=torch.long, device=dev)
        self.ban_slot_flags = torch.as_tensor(
            _BAN_SLOT_MASK, dtype=torch.bool, device=dev
        )

        # POI bitmasks and scores (supports up to 62 POIs in int64).
        n_poi = len(g.poi_score)
        if n_poi > 62:
            raise ValueError(
                f"VecBusRouteEnv supports up to 62 POIs in int64 bitmasks, got {n_poi}"
            )
        self.n_poi = n_poi
        node_poi_mask = np.zeros(n, dtype=np.int64)
        for node, idx_list in g.pois_at.items():
            m = 0
            for idx in idx_list:
                m |= 1 << idx
            node_poi_mask[int(node)] = m
        self.node_poi_mask = torch.as_tensor(
            node_poi_mask, dtype=torch.int64, device=dev
        )
        self.poi_scores = torch.as_tensor(
            g.poi_score.astype(np.float32), dtype=torch.float32, device=dev
        )
        self.poi_bits = (
            torch.ones(n_poi, dtype=torch.int64, device=dev)
            << torch.arange(n_poi, dtype=torch.int64, device=dev)
        )

        # Unique POI node distance tables (5, N, U) + per-unique-node masks & scores.
        u_nodes = g._unique_poi_nodes
        u_masks = np.asarray(g._unique_poi_masks, dtype=np.int64)
        u_scores = np.array(
            [
                sum(float(g.poi_score[p]) for p in g.pois_at.get(int(nd), ()))
                for nd in u_nodes
            ],
            dtype=np.float32,
        )
        poi_tables = np.stack(
            [g.poi_distance_table(s).astype(np.float32) for s in SLOTS], axis=0
        )
        self.n_unique_poi = len(u_nodes)
        self.poi_dist_table = torch.as_tensor(
            poi_tables, dtype=torch.float32, device=dev
        )
        self.unique_poi_nodes = torch.as_tensor(
            u_nodes, dtype=torch.long, device=dev
        )
        self.unique_poi_masks = torch.as_tensor(
            u_masks, dtype=torch.int64, device=dev
        )
        self.unique_poi_scores = torch.as_tensor(
            u_scores, dtype=torch.float32, device=dev
        )
        self.unique_score_scale = torch.clamp(self.unique_poi_scores / 5.0, min=0.25)

        # Candidate endpoints (hubs + POIs) and precomputed reverse-Dijkstra (5, E_ep, N).
        if self.include_hubs and len(g.point_by_id) >= 2:
            ep_list = sorted({int(node) for node, _ in g.point_by_id.values()})
        else:
            ep_list = sorted({int(nd) for nd in g.poi_node})
        self.endpoint_nodes_list = ep_list
        self.endpoint_idx_by_node = {nd: i for i, nd in enumerate(ep_list)}
        self.n_endpoints = len(ep_list)

        to_target_all = np.empty(
            (n_slots, self.n_endpoints, n), dtype=np.float32
        )
        for s_idx, slot in enumerate(SLOTS):
            for ep_i, target_node in enumerate(ep_list):
                to_target_all[s_idx, ep_i] = g.to_target(slot, target_node).astype(
                    np.float32
                )
        self.to_target_all = torch.as_tensor(
            to_target_all, dtype=torch.float32, device=dev
        )

        # Precompute legal connected (start_ep, end_ep) pairs per slot for O(1) reset sampling.
        self.valid_pairs_by_slot: list[torch.Tensor] = []
        ep_arr = np.asarray(ep_list, dtype=np.int64)
        for s_idx in range(n_slots):
            # direct[a, b] = to_target_all[s_idx, b, ep_list[a]]
            direct_mat = to_target_all[s_idx][:, ep_arr].T
            pairs_a, pairs_b = np.where(np.isfinite(direct_mat))
            keep = pairs_a != pairs_b
            pairs = np.column_stack([pairs_a[keep], pairs_b[keep]]).astype(np.int64)
            if len(pairs) == 0:
                raise ValueError(
                    f"No connected endpoint pairs found for slot '{SLOTS[s_idx]}'"
                )
            self.valid_pairs_by_slot.append(
                torch.as_tensor(pairs, dtype=torch.long, device=dev)
            )
        self.endpoint_nodes = torch.as_tensor(ep_arr, dtype=torch.long, device=dev)

    def _alloc_state(self) -> None:
        b, dev = self.num_envs, self.device
        self._env_arange = torch.arange(b, dtype=torch.long, device=dev)
        self.cur = torch.zeros(b, dtype=torch.long, device=dev)
        self.origin = torch.zeros(b, dtype=torch.long, device=dev)
        self.target = torch.zeros(b, dtype=torch.long, device=dev)
        self.target_ep = torch.zeros(b, dtype=torch.long, device=dev)
        self.start_minute = torch.zeros(b, dtype=torch.long, device=dev)
        self.budget = torch.zeros(b, dtype=torch.float32, device=dev)
        self.elapsed = torch.zeros(b, dtype=torch.float32, device=dev)
        self.steps = torch.zeros(b, dtype=torch.long, device=dev)
        self.score = torch.zeros(b, dtype=torch.float32, device=dev)
        self.narrow_m = torch.zeros(b, dtype=torch.float32, device=dev)
        self.unknown_width_m = torch.zeros(b, dtype=torch.float32, device=dev)
        self.banned_m = torch.zeros(b, dtype=torch.float32, device=dev)
        self.prev_node = torch.full((b,), -1, dtype=torch.long, device=dev)
        self.just_collected_poi = torch.zeros(b, dtype=torch.bool, device=dev)
        self.collected_mask = torch.zeros(b, dtype=torch.int64, device=dev)
        self.visited = torch.zeros((b, self.n_nodes), dtype=torch.bool, device=dev)
        self.edge_visits = torch.zeros(
            (b, max(self.n_edges, 1)), dtype=torch.uint8, device=dev
        )
        self._last_mask = torch.zeros((b, self.K), dtype=torch.bool, device=dev)

    def _slots_now(self) -> torch.Tensor:
        minute = (self.start_minute + (self.elapsed // 60.0).to(torch.long)) % 1440
        return self.slot_by_minute[minute]

    def _collect_nodes(self, nodes: torch.Tensor) -> torch.Tensor:
        """Collect uncollected POIs at ``nodes``; updates ``collected_mask`` and ``score``."""
        new_bits = self.node_poi_mask[nodes] & (~self.collected_mask)
        if self.n_poi == 0:
            return torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        hit = (new_bits.unsqueeze(-1) & self.poi_bits) != 0
        gained = (hit.to(torch.float32) * self.poi_scores).sum(dim=-1)
        self.collected_mask = self.collected_mask | new_bits
        self.score = self.score + gained
        return gained

    def reset(
        self,
        *,
        options: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reset all ``num_envs`` environments on ``device`` and return ``(obs, action_mask)``."""
        b, dev = self.num_envs, self.device
        opt = options or {}

        if opt.get("start_minute") is not None:
            sm = opt["start_minute"]
            if isinstance(sm, (int, np.integer)):
                self.start_minute.fill_(int(sm))
            else:
                self.start_minute.copy_(torch.as_tensor(sm, dtype=torch.long, device=dev))
        else:
            self.start_minute.copy_(
                torch.randint(6 * 60, 20 * 60, (b,), generator=self._gen, device=dev)
            )
        slot0 = self.slot_by_minute[self.start_minute % 1440]

        if opt.get("start") is not None and opt.get("end") is not None:
            s_val, e_val = opt["start"], opt["end"]
            a_node = (
                self.g.point_by_id[s_val][0] if isinstance(s_val, str) else int(s_val)
            )
            b_node = (
                self.g.point_by_id[e_val][0] if isinstance(e_val, str) else int(e_val)
            )
            if b_node not in self.endpoint_idx_by_node:
                raise ValueError(f"Target node {b_node} is not a registered endpoint")
            self.origin.fill_(a_node)
            self.target.fill_(b_node)
            self.target_ep.fill_(self.endpoint_idx_by_node[b_node])
        else:
            start_ep = torch.empty(b, dtype=torch.long, device=dev)
            end_ep = torch.empty(b, dtype=torch.long, device=dev)
            for s_idx in range(len(SLOTS)):
                sel = torch.nonzero(slot0 == s_idx, as_tuple=False).squeeze(-1)
                if sel.numel() == 0:
                    continue
                pairs = self.valid_pairs_by_slot[s_idx]
                pick = torch.randint(
                    0, len(pairs), (sel.numel(),), generator=self._gen, device=dev
                )
                chosen = pairs[pick]
                start_ep[sel] = chosen[:, 0]
                end_ep[sel] = chosen[:, 1]
            self.origin.copy_(self.endpoint_nodes[start_ep])
            self.target.copy_(self.endpoint_nodes[end_ep])
            self.target_ep.copy_(end_ep)

        direct = self.to_target_all[slot0, self.target_ep, self.origin]
        morning_direct = self.to_target_all[_MORNING_IDX, self.target_ep, self.origin]
        direct = torch.where(torch.isfinite(direct), direct, morning_direct)

        if opt.get("budget_s") is not None:
            bs = opt["budget_s"]
            if isinstance(bs, (int, float, np.floating, np.integer)):
                self.budget.fill_(float(bs))
            else:
                self.budget.copy_(torch.as_tensor(bs, dtype=torch.float32, device=dev))
        else:
            lo_f, hi_f = self.budget_factor
            factor = lo_f + (hi_f - lo_f) * torch.rand(
                b, generator=self._gen, device=dev
            )
            extra = self.min_extra_s + (
                self.max_extra_s - self.min_extra_s
            ) * torch.rand(b, generator=self._gen, device=dev)
            sampled = direct * factor + extra
            min_budget = torch.clamp(direct * 1.15, min=15.0 * 60.0)
            hi_budget = torch.clamp(min_budget, min=self.max_budget_s)
            self.budget.copy_(torch.minimum(torch.maximum(sampled, min_budget), hi_budget))

        self.cur.copy_(self.origin)
        self.elapsed.zero_()
        self.steps.zero_()
        self.score.zero_()
        self.narrow_m.zero_()
        self.unknown_width_m.zero_()
        self.banned_m.zero_()
        self.prev_node.fill_(-1)
        self.just_collected_poi.zero_()
        self.collected_mask.zero_()
        self.visited.zero_()
        self.visited[self._env_arange, self.origin] = True
        self.edge_visits.zero_()
        self._collect_nodes(self.origin)
        return self._observe()

    def _observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        b, k, dev = self.num_envs, self.K, self.device
        slot = self._slots_now()
        cur = self.cur

        exists = self.edge_exists[cur]  # (B, K)
        eids = self.edge_id[cur]  # (B, K)
        dst = self.edge_dst[cur]  # (B, K)
        t = self.edge_time[slot, cur]  # (B, K)
        back = self.to_target_all[slot[:, None], self.target_ep[:, None], dst]  # (B, K)
        is_ban = self.ban_slot_flags[slot]  # (B,)
        allowed = torch.where(
            is_ban[:, None], ~self.edge_banned[cur], torch.ones_like(exists)
        )
        slack = self.budget[:, None] - self.elapsed[:, None] - t - back * self.margin
        valid = exists & allowed & torch.isfinite(back) & (slack >= 0.0)

        # Safe fallback matching BusRouteEnv._candidates() when no edge satisfies slack >= 0.
        need_fb = ~valid.any(dim=-1)
        if need_fb.any():
            legal_fin = exists & allowed & torch.isfinite(back)
            has_legal = legal_fin.any(dim=-1)
            inf = torch.tensor(float("inf"), dtype=torch.float32, device=dev)
            cost_legal = torch.where(legal_fin, t + back, inf)
            morning_back = self.to_target_all[
                _MORNING_IDX, self.target_ep[:, None], dst
            ]
            cost_any = torch.where(exists, t + morning_back, inf)
            cost = torch.where(has_legal[:, None], cost_legal, cost_any)
            best_j = torch.argmin(cost, dim=-1, keepdim=True)
            fb_mask = torch.zeros_like(valid)
            fb_mask.scatter_(1, best_j, True)
            valid = torch.where(need_fb[:, None], fb_mask, valid)

        here_back = self.to_target_all[slot, self.target_ep, cur]
        morning_here = self.to_target_all[_MORNING_IDX, self.target_ep, cur]
        here_back = torch.where(torch.isfinite(here_back), here_back, morning_here)
        safe_back = torch.where(torch.isfinite(back), back, here_back[:, None])
        remain = torch.clamp(self.budget - self.elapsed, min=0.0)

        # Intermediate uncollected POI features using current time slot.
        if self.n_unique_poi > 0:
            active_u = (
                (self.unique_poi_masks[None, :] & (~self.collected_mask[:, None])) != 0
            ) & (self.unique_poi_nodes[None, :] != self.target[:, None])  # (B, U)
            inf = torch.tensor(float("inf"), dtype=torch.float32, device=dev)
            here_dists = self.poi_dist_table[slot, cur]  # (B, U)
            here_dists = here_dists.masked_fill(~active_u, inf)
            here_poi = here_dists.min(dim=-1).values  # (B,)
            here_cluster_pot = (here_dists / self.unique_score_scale).min(dim=-1).values

            to_dists = self.poi_dist_table[slot[:, None], dst]  # (B, K, U)
            to_dists = to_dists.masked_fill(~active_u[:, None, :], inf)
            poi_to, nearest_u_idx = to_dists.min(dim=-1)  # (B, K)
            nearest_poi_score_to = torch.where(
                torch.isfinite(poi_to),
                self.unique_poi_scores[nearest_u_idx],
                torch.zeros_like(poi_to),
            )
            cluster_pot_to = (to_dists / self.unique_score_scale).min(dim=-1).values
        else:
            here_poi = torch.full((b,), float("inf"), dtype=torch.float32, device=dev)
            poi_to = torch.full((b, k), float("inf"), dtype=torch.float32, device=dev)
            nearest_poi_score_to = torch.zeros((b, k), dtype=torch.float32, device=dev)
            here_cluster_pot = here_poi
            cluster_pot_to = poi_to

        denom_t = torch.clamp(t, min=1e-6)
        both_poi = torch.isfinite(here_poi)[:, None] & torch.isfinite(poi_to)
        safe_here_poi = torch.where(
            torch.isfinite(here_poi), here_poi, torch.zeros_like(here_poi)
        )
        safe_poi_to = torch.where(both_poi, poi_to, torch.zeros_like(poi_to))
        gain = torch.where(
            both_poi,
            (safe_here_poi[:, None] - safe_poi_to) / denom_t,
            torch.zeros_like(t),
        )

        both_cluster = (
            torch.isfinite(here_cluster_pot)[:, None] & torch.isfinite(cluster_pot_to)
        )
        safe_here_cl = torch.where(
            torch.isfinite(here_cluster_pot),
            here_cluster_pot,
            torch.zeros_like(here_cluster_pot),
        )
        safe_cl_to = torch.where(
            both_cluster, cluster_pot_to, torch.zeros_like(cluster_pot_to)
        )
        cluster_gain = torch.where(
            both_cluster,
            (safe_here_cl[:, None] - safe_cl_to) / denom_t,
            torch.zeros_like(t),
        )

        # Uncollected POI score immediately at dst (feature 5).
        if self.n_poi > 0:
            uncol = self.node_poi_mask[dst] & (~self.collected_mask[:, None])  # (B, K)
            hit = (uncol.unsqueeze(-1) & self.poi_bits) != 0
            imm_score = (hit.to(torch.float32) * self.poi_scores).sum(dim=-1) / 5.0
        else:
            imm_score = torch.zeros((b, k), dtype=torch.float32, device=dev)

        revisit = self.visited[self._env_arange[:, None], dst].to(torch.float32)

        feat = torch.zeros((b, k, self.edge_features), dtype=torch.float32, device=dev)
        feat[:, :, 0] = valid.to(torch.float32)
        feat[:, :, 1] = self.edge_len_feat[cur]
        feat[:, :, 2] = torch.clamp(t / 600.0, max=5.0)
        feat[:, :, 3] = torch.clamp((here_back[:, None] - safe_back) / denom_t, -1.0, 1.0)
        feat[:, :, 4] = torch.clamp(gain, -1.0, 1.0)
        feat[:, :, 5] = imm_score
        feat[:, :, 6] = revisit
        feat[:, :, 7] = self.edge_narrow[cur]
        feat[:, :, 8] = self.edge_width_norm[cur]
        feat[:, :, 9] = self.edge_unknown_w[cur]
        feat[:, :, 10] = torch.clamp(
            (remain[:, None] - t - safe_back * self.margin)
            / torch.clamp(self.budget[:, None], min=1e-6),
            -1.0,
            1.0,
        )
        feat[:, :, 11] = torch.clamp(nearest_poi_score_to / 5.0, 0.0, 2.0)
        feat[:, :, 12] = torch.clamp(cluster_gain, -1.0, 1.0)
        if self.edge_features >= 15:
            feat[:, :, 13] = (
                (self.prev_node[:, None] >= 0) & (dst == self.prev_node[:, None])
            ).to(torch.float32)
            ev = self.edge_visits[self._env_arange[:, None], eids].to(torch.float32)
            feat[:, :, 14] = torch.clamp(ev / 3.0, max=1.0)

        # Zero out padded non-existent edge slots.
        feat = feat * exists.unsqueeze(-1).to(torch.float32)

        tod = (
            2.0
            * math.pi
            * ((self.start_minute.to(torch.float32) + self.elapsed / 60.0) % 1440.0)
            / 1440.0
        )
        if self.n_poi > 0:
            col_frac = (
                ((self.collected_mask.unsqueeze(-1) & self.poi_bits) != 0)
                .to(torch.float32)
                .mean(dim=-1)
            )
        else:
            col_frac = torch.zeros(b, dtype=torch.float32, device=dev)
        poi_frac = torch.where(
            torch.isfinite(here_poi),
            torch.clamp(here_poi / self.budget, 0.0, 1.0),
            torch.ones(b, dtype=torch.float32, device=dev),
        )
        glob = torch.stack(
            [
                remain / self.budget,
                torch.clamp((remain - here_back) / self.budget, 0.0, 1.0),
                torch.clamp(here_back / self.budget, 0.0, 1.0),
                torch.sin(tod),
                torch.cos(tod),
                poi_frac,
                col_frac,
                self.steps.to(torch.float32) / float(self.max_steps),
            ],
            dim=-1,
        )

        self._last_mask = valid
        obs = torch.cat([feat.reshape(b, k * self.edge_features), glob], dim=-1)
        return obs, valid

    def step(
        self, actions: torch.Tensor, active: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Step all active environments simultaneously on ``device``.

        Args:
            actions: ``(B,)`` int64 action indices selected from ``action_masks``.
            active: Optional ``(B,)`` boolean mask of environments that have not yet finished.

        Returns:
            ``(next_obs, next_mask, rewards, terminated, truncated)`` tensors on ``device``.
        """
        b, dev = self.num_envs, self.device
        act = actions.to(dtype=torch.long, device=dev)
        if active is None:
            active_b = torch.ones(b, dtype=torch.bool, device=dev)
        else:
            active_b = active.to(dtype=torch.bool, device=dev)

        cur = self.cur
        slot = self._slots_now()
        eids = self.edge_id[cur, act]
        nxt = self.edge_dst[cur, act]
        dt = self.edge_time[slot, cur, act]
        elen = self.edge_len_m[cur, act]
        w_rew = self.edge_width_rew[cur, act]
        is_narrow = self.edge_narrow[cur, act] > 0.5
        is_unk = self.edge_unknown_w[cur, act] > 0.5
        banned_now = self.ban_slot_flags[slot] & self.edge_banned[cur, act]

        # Potential-based POI progress shaping using the same active POI snapshot on both endpoints.
        if self.n_unique_poi > 0:
            active_u = (
                (self.unique_poi_masks[None, :] & (~self.collected_mask[:, None])) != 0
            ) & (self.unique_poi_nodes[None, :] != self.target[:, None])
            inf = torch.tensor(float("inf"), dtype=torch.float32, device=dev)
            old_here = self.poi_dist_table[slot, cur].masked_fill(~active_u, inf).min(dim=-1).values
            old_nxt = self.poi_dist_table[slot, nxt].masked_fill(~active_u, inf).min(dim=-1).values
            both = torch.isfinite(old_here) & torch.isfinite(old_nxt)
            shaping = torch.where(
                both,
                self.progress_coef * (old_here - old_nxt) / 60.0,
                torch.zeros(b, dtype=torch.float32, device=dev),
            )
        else:
            shaping = torch.zeros(b, dtype=torch.float32, device=dev)

        revisited = self.visited[self._env_arange, nxt]
        u_turn = (~self.just_collected_poi) & (self.prev_node >= 0) & (nxt == self.prev_node)

        reward = -self.time_penalty * (dt / 60.0) + shaping + w_rew
        reward = reward - torch.where(banned_now, self.ban_penalty, 0.0)
        reward = reward - torch.where(revisited, self.revisit_penalty, 0.0)
        reward = reward - torch.where(u_turn, self.u_turn_penalty, 0.0)

        # Update only active environments.
        active_idx = torch.nonzero(active_b, as_tuple=False).squeeze(-1)
        if active_idx.numel() > 0:
            prev_active = cur[active_idx]
            nxt_active = nxt[active_idx]
            eid_active = eids[active_idx]

            cur_visits = self.edge_visits[active_idx, eid_active]
            self.edge_visits[active_idx, eid_active] = torch.clamp(
                cur_visits.to(torch.int16) + 1, max=255
            ).to(torch.uint8)
            self.visited[active_idx, nxt_active] = True
            self.elapsed[active_idx] += dt[active_idx]
            self.steps[active_idx] += 1
            self.cur[active_idx] = nxt_active
            self.narrow_m[active_idx] += torch.where(
                is_narrow[active_idx], elen[active_idx], 0.0
            )
            self.unknown_width_m[active_idx] += torch.where(
                is_unk[active_idx], elen[active_idx], 0.0
            )
            self.banned_m[active_idx] += torch.where(
                banned_now[active_idx], elen[active_idx], 0.0
            )

            # Collect POIs for active environments.
            new_bits = self.node_poi_mask[nxt_active] & (~self.collected_mask[active_idx])
            if self.n_poi > 0:
                hit = (new_bits.unsqueeze(-1) & self.poi_bits) != 0
                gained = (hit.to(torch.float32) * self.poi_scores).sum(dim=-1)
            else:
                gained = torch.zeros(active_idx.numel(), dtype=torch.float32, device=dev)
            self.collected_mask[active_idx] |= new_bits
            self.score[active_idx] += gained
            self.prev_node[active_idx] = prev_active
            self.just_collected_poi[active_idx] = gained > 0.0
            reward[active_idx] += gained

        arrived = (self.cur == self.target) & active_b
        late = (self.elapsed > self.budget + 1e-6) & active_b
        terminated = arrived | late
        truncated = (~terminated) & (self.steps >= self.max_steps) & active_b
        success = arrived & (~late)

        reward = reward + torch.where(success, self.success_bonus, 0.0)
        reward = reward - torch.where(
            (terminated | truncated) & (~success), self.fail_penalty, 0.0
        )
        reward = torch.where(active_b, reward, torch.zeros_like(reward))

        next_obs, next_mask = self._observe()
        return next_obs, next_mask, reward, terminated, truncated

    def collected_counts(self) -> torch.Tensor:
        """Return ``(B,)`` count of collected unique POIs per environment."""
        if self.n_poi == 0:
            return torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        return ((self.collected_mask.unsqueeze(-1) & self.poi_bits) != 0).sum(dim=-1)
