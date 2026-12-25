"""Pure PyTorch permutation-equivariant street-level PPO policy with .safetensors checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from gymnasium import spaces
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.distributions import Categorical

from backend.core.ppo.device import resolve_device

# Large negative logit for masked actions (matches numerically stable masked categoricals).
MASK_NEG_INF = -1e8
CHECKPOINT_FORMAT = "busroute-street-ppo-v1"


def policy_device(policy: Any) -> torch.device:
    """Return the active ``torch.device`` of a policy module."""
    dev = getattr(policy, "device", None)
    if dev is not None:
        return torch.device(dev)
    try:
        return next(policy.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _ortho_init(module: nn.Module, gain: float) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _masked_mean_max(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute permutation-invariant masked mean and max pooling over ``dim=1``."""
    if h.shape[1] == 0:
        return h.new_zeros((h.shape[0], 2 * h.shape[2]))
    any_valid = mask.any(dim=1, keepdim=True)
    weights = mask.unsqueeze(-1).to(h.dtype)
    mean_pool = (h * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
    neg_inf = torch.finfo(h.dtype).min
    max_pool = h.masked_fill(~mask.unsqueeze(-1), neg_inf).max(dim=1).values
    max_pool = torch.where(any_valid, max_pool, h.new_zeros((1, 1)))
    return torch.cat([mean_pool, max_pool], dim=-1)


class StreetEdgePolicy(nn.Module):
    """Permutation-equivariant actor-critic network for street-level PPO routing."""

    def __init__(
        self,
        num_edges: int,
        *,
        edge_features: int = 15,
        global_features: int = 8,
        hidden_dim: int = 128,
        ortho_init: bool = True,
    ) -> None:
        super().__init__()
        self.num_edges = int(num_edges)
        self.edge_features = int(edge_features)
        self.global_features = int(global_features)
        self.hidden_dim = int(hidden_dim)

        in_dim = self.edge_features + self.global_features
        self.actor_edge_enc = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.Tanh(),
        )
        self.actor_head = nn.Sequential(
            nn.Linear(3 * self.hidden_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 1),
        )

        self.critic_edge_enc = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.Tanh(),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(2 * self.hidden_dim + self.global_features, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Tanh(),
        )
        self.value_net = nn.Linear(self.hidden_dim, 1)

        if ortho_init:
            self.apply(lambda m: _ortho_init(m, gain=float(np.sqrt(2.0))))
            _ortho_init(self.actor_head[-1], gain=0.01)
            _ortho_init(self.value_net, gain=1.0)

    @property
    def obs_dim(self) -> int:
        return self.num_edges * self.edge_features + self.global_features

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def config(self) -> dict[str, str]:
        """Serialize architecture metadata as string key/value pairs for safetensors header."""
        return {
            "format": CHECKPOINT_FORMAT,
            "arch": "StreetEdgePolicy",
            "num_edges": str(self.num_edges),
            "edge_features": str(self.edge_features),
            "global_features": str(self.global_features),
            "hidden_dim": str(self.hidden_dim),
        }

    def _split(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        edge_flat = self.num_edges * self.edge_features
        edge_feats = features[:, :edge_flat].reshape(
            -1, self.num_edges, self.edge_features
        )
        global_feats = features[:, edge_flat : edge_flat + self.global_features]
        valid_mask = edge_feats[:, :, 0] > 0.5
        return edge_feats, global_feats, valid_mask

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        edge_feats, global_feats, valid_mask = self._split(features)
        g_exp = global_feats.unsqueeze(1).expand(-1, self.num_edges, -1)
        h_edges = self.actor_edge_enc(torch.cat([edge_feats, g_exp], dim=-1))
        ctx = (
            _masked_mean_max(h_edges, valid_mask)
            .unsqueeze(1)
            .expand(-1, self.num_edges, -1)
        )
        return self.actor_head(torch.cat([h_edges, ctx], dim=-1)).squeeze(-1)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        edge_feats, global_feats, valid_mask = self._split(features)
        g_exp = global_feats.unsqueeze(1).expand(-1, self.num_edges, -1)
        h_edges = self.critic_edge_enc(torch.cat([edge_feats, g_exp], dim=-1))
        pooled = _masked_mean_max(h_edges, valid_mask)
        return self.critic_head(torch.cat([pooled, global_feats], dim=-1))

    def predict_values(self, obs: torch.Tensor) -> torch.Tensor:
        return self.value_net(self.forward_critic(obs))

    def get_distribution(
        self, obs: torch.Tensor, action_masks: torch.Tensor | np.ndarray | None = None
    ) -> Categorical:
        logits = self.forward_actor(obs)
        if action_masks is not None:
            mask_t = torch.as_tensor(action_masks, dtype=torch.bool, device=logits.device)
            if mask_t.ndim == 1:
                mask_t = mask_t.unsqueeze(0)
            logits = logits.masked_fill(~mask_t, MASK_NEG_INF)
        return Categorical(logits=logits)

    def forward(
        self,
        obs: torch.Tensor,
        action_masks: torch.Tensor | np.ndarray | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.get_distribution(obs, action_masks=action_masks)
        actions = dist.probs.argmax(dim=-1) if deterministic else dist.sample()
        log_probs = dist.log_prob(actions)
        values = self.predict_values(obs)
        return actions, values, log_probs

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        action_masks: torch.Tensor | np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.get_distribution(obs, action_masks=action_masks)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        values = self.predict_values(obs)
        return values, log_probs, entropy

    def actor_parameters(self) -> list[nn.Parameter]:
        """Return parameters belonging strictly to the actor tower."""
        return [
            *self.actor_edge_enc.parameters(),
            *self.actor_head.parameters(),
        ]

    def critic_parameters(self) -> list[nn.Parameter]:
        """Return parameters belonging strictly to the critic tower."""
        return [
            *self.critic_edge_enc.parameters(),
            *self.critic_head.parameters(),
            *self.value_net.parameters(),
        ]


class StreetPPOModel:
    """Self-contained PyTorch PPO model saved and loaded directly as ``.safetensors``."""

    def __init__(
        self,
        policy: StreetEdgePolicy,
        *,
        learning_rate: float = 3e-4,
        device: str | torch.device = "auto",
    ) -> None:
        resolved = (
            str(device)
            if isinstance(device, torch.device)
            else resolve_device(device)
        )
        self.device = torch.device(resolved)
        self.policy = policy.to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(self.policy.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.policy.num_edges)

    def predict(
        self,
        obs: np.ndarray,
        action_masks: np.ndarray | None = None,
        deterministic: bool = True,
    ) -> tuple[int, None]:
        """Predict a single discrete action on CPU or GPU."""
        self.policy.eval()
        with torch.no_grad():
            obs_t = torch.as_tensor(
                obs, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            mask_t = (
                torch.as_tensor(
                    action_masks, dtype=torch.bool, device=self.device
                ).unsqueeze(0)
                if action_masks is not None
                else None
            )
            action, _, _ = self.policy(
                obs_t, action_masks=mask_t, deterministic=deterministic
            )
        return int(action.item()), None

    def save(self, path: str | Path) -> Path:
        """Save policy weights and architecture metadata to a ``.safetensors`` file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            k: v.detach().cpu().contiguous()
            for k, v in self.policy.state_dict().items()
        }
        save_file(tensors, str(target), metadata=self.policy.config())
        return target

    @classmethod
    def load(
        cls, path: str | Path, *, device: str = "auto"
    ) -> StreetPPOModel:
        """Load a ``.safetensors`` checkpoint directly onto CPU or CUDA GPU."""
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"PPO checkpoint not found: {src}")
        resolved = resolve_device(device)
        with safe_open(str(src), framework="pt", device=resolved) as handle:
            meta = handle.metadata() or {}
            if "num_edges" not in meta or "hidden_dim" not in meta:
                raise ValueError(
                    f"Checkpoint '{src}' is missing required safetensors architecture metadata"
                )
            policy = StreetEdgePolicy(
                num_edges=int(meta["num_edges"]),
                edge_features=int(meta.get("edge_features", 15)),
                global_features=int(meta.get("global_features", 8)),
                hidden_dim=int(meta["hidden_dim"]),
                ortho_init=False,
            )
            state_dict = {key: handle.get_tensor(key) for key in handle.keys()}
        policy.load_state_dict(state_dict, strict=True)
        policy.eval()
        return cls(policy, device=resolved)


def sample_masked_action(
    model: StreetPPOModel | StreetEdgePolicy,
    obs: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    *,
    temperature: float = 1.0,
) -> int:
    """Sample a valid masked discrete action on CPU or GPU, seeded by ``rng``."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    valid = np.flatnonzero(mask)
    if len(valid) == 0:
        raise ValueError("Empty action mask")
    if len(valid) == 1:
        return int(valid[0])

    policy = model.policy if isinstance(model, StreetPPOModel) else model
    dev = policy_device(policy)
    with torch.no_grad():
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0)
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=dev).unsqueeze(0)
        dist = policy.get_distribution(obs_t, action_masks=mask_t)
        if temperature == 1.0:
            probs_arr = dist.probs[0].detach().cpu().numpy()
            probs = np.where(mask, np.maximum(probs_arr, 0.0), 0.0)[valid]
        else:
            logits = dist.logits[0].detach().cpu().numpy()
            v_logits = logits[valid] / float(temperature)
            v_logits = v_logits - float(np.max(v_logits))
            probs = np.exp(v_logits)
    if not np.all(np.isfinite(probs)):
        return int(valid[0])
    total_p = float(probs.sum())
    if total_p > 0.0:
        return int(rng.choice(valid, p=probs / total_p))
    return int(valid[0])
