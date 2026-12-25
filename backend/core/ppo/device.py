"""Torch device selection helpers for GPU/CPU PPO training and inference."""

from __future__ import annotations

import torch


def resolve_device(device: str = "auto") -> str:
    """Resolve ``'auto'``, ``'cuda'`` (or ``'cuda:N'``), or ``'cpu'`` to a valid Torch device string.

    Args:
        device: Requested execution device. ``'auto'`` selects ``'cuda'`` when a CUDA
            GPU is available and falls back to ``'cpu'`` otherwise.

    Returns:
        Normalized Torch device string (e.g. ``'cuda'``, ``'cuda:0'``, or ``'cpu'``).

    Raises:
        ValueError: If ``device`` is not ``auto``, ``cpu``, or ``cuda[:index]``.
        RuntimeError: If CUDA was explicitly requested but no CUDA device is available.
    """
    raw = str(device).strip().lower()
    if raw == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if raw == "cpu":
        return "cpu"
    if raw == "cuda" or raw.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device '{device}' requested, but torch.cuda.is_available() is False. "
                "Install a CUDA-enabled PyTorch build or pass --device cpu / --device auto."
            )
        if ":" in raw:
            idx_str = raw.split(":", 1)[1]
            if not idx_str.isdigit() or int(idx_str) >= torch.cuda.device_count():
                raise ValueError(
                    f"Invalid CUDA device '{device}' (available count: {torch.cuda.device_count()})"
                )
        return raw
    raise ValueError(f"Unsupported device '{device}'; expected 'auto', 'cuda', or 'cpu'")


def device_summary(device: str) -> str:
    """Return a human-readable description of the resolved Torch device."""
    resolved = resolve_device(device)
    if resolved.startswith("cuda"):
        idx = int(resolved.split(":", 1)[1]) if ":" in resolved else torch.cuda.current_device()
        return f"{resolved} ({torch.cuda.get_device_name(idx)})"
    return "cpu"
