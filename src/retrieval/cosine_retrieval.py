from __future__ import annotations

import numpy as np
import pandas as pd


def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.clip(norms, a_min=1e-12, a_max=None)
    return embeddings / norms


def retrieve_top_k(
    query_embeddings: np.ndarray,
    target_embeddings: np.ndarray,
    query_ids: list[str],
    target_ids: list[str],
    top_k: int = 10,
) -> pd.DataFrame:
    if query_embeddings.ndim != 2 or target_embeddings.ndim != 2:
        raise ValueError("Embeddings must be 2D arrays")
    if len(query_ids) != query_embeddings.shape[0]:
        raise ValueError("query_ids length must match query embedding rows")
    if len(target_ids) != target_embeddings.shape[0]:
        raise ValueError("target_ids length must match target embedding rows")

    query_norm = l2_normalize(query_embeddings)
    target_norm = l2_normalize(target_embeddings)
    similarity = query_norm @ target_norm.T

    k = min(top_k, similarity.shape[1])
    partition_idx = np.argpartition(-similarity, kth=np.arange(k), axis=1)[:, :k]
    partition_scores = np.take_along_axis(similarity, partition_idx, axis=1)
    rerank_order = np.argsort(-partition_scores, axis=1)

    top_idx = np.take_along_axis(partition_idx, rerank_order, axis=1)
    top_scores = np.take_along_axis(partition_scores, rerank_order, axis=1)

    rows: list[dict[str, object]] = []
    for query_row, query_id in enumerate(query_ids):
        for rank, (target_row, score) in enumerate(zip(top_idx[query_row], top_scores[query_row]), start=1):
            rows.append(
                {
                    "query_id": query_id,
                    "target_id": target_ids[int(target_row)],
                    "rank": rank,
                    "score": float(score),
                }
            )

    return pd.DataFrame(rows)
