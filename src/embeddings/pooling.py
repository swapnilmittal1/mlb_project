from __future__ import annotations

import torch
import torch.nn.functional as F


def mean_pool_sequence(
    last_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Mean-pool over sequence positions, excluding padding.

    last_hidden_states: (batch, seq_len, hidden)
    attention_mask: (batch, seq_len) with 1 = token, 0 = pad
    """
    if last_hidden_states.dim() != 3:
        raise ValueError("last_hidden_states must be 3D")
    if attention_mask.shape != (last_hidden_states.shape[0], last_hidden_states.shape[1]):
        raise ValueError("attention_mask must match batch and seq_len")

    mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden_states.dtype)
    summed = (last_hidden_states * mask).sum(dim=1)
    lengths = attention_mask.sum(dim=1, keepdim=True).clamp(min=1).to(dtype=last_hidden_states.dtype)
    return summed / lengths


def l2_normalize_torch(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return F.normalize(x, p=2, dim=dim, eps=1e-12)
