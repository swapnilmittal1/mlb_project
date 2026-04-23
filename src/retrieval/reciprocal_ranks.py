from __future__ import annotations

import numpy as np


def one_based_ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    """
    Given scores of shape (N,), return one-based rank per index (1 = best), ties broken by index order.
    """
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.int32)
    ranks[order] = np.arange(1, len(order) + 1, dtype=np.int32)
    return ranks


def build_yeast_to_human_ranks(
    y_indices: set[int] | list[int],
    y_norm: np.ndarray,
    h_norm: np.ndarray,
) -> dict[int, np.ndarray]:
    """
    For each yeast index y, compute full vector of one-based ranks of all human rows
    in yeast-to-all-human similarity. Shape per value: (Nh,).
    """
    h_norm = np.asarray(h_norm, dtype=np.float32)
    y_norm = np.asarray(y_norm, dtype=np.float32)
    out: dict[int, np.ndarray] = {}
    for y_idx in y_indices:
        scores = y_norm[int(y_idx)] @ h_norm.T
        out[int(y_idx)] = one_based_ranks_from_scores(scores)
    return out
