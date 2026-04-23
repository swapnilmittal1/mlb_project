from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def build_top_k_from_similarity(
    similarity_eval: np.ndarray,
    query_ids: list[str],
    target_ids: list[str],
    top_k: int,
) -> pd.DataFrame:
    if similarity_eval.ndim != 2:
        raise ValueError("similarity_eval must be a 2D matrix")
    if len(query_ids) != similarity_eval.shape[0]:
        raise ValueError("query_ids length must match similarity rows")
    if len(target_ids) != similarity_eval.shape[1]:
        raise ValueError("target_ids length must match similarity columns")

    k = min(int(top_k), similarity_eval.shape[1])
    partition = np.argpartition(-similarity_eval, kth=np.arange(k), axis=1)[:, :k]
    partition_scores = np.take_along_axis(similarity_eval, partition, axis=1)
    rerank_order = np.argsort(-partition_scores, axis=1)
    top_idx = np.take_along_axis(partition, rerank_order, axis=1)
    top_scores = np.take_along_axis(partition_scores, rerank_order, axis=1)

    rows: list[dict[str, object]] = []
    for query_row, query_id in enumerate(query_ids):
        for rank, (target_row, score) in enumerate(zip(top_idx[query_row], top_scores[query_row]), start=1):
            rows.append(
                {
                    "query_id": str(query_id),
                    "target_id": str(target_ids[int(target_row)]),
                    "rank": rank,
                    "score": float(score),
                }
            )
    return pd.DataFrame(rows)


def _rank_map(predictions_df: pd.DataFrame) -> dict[str, dict[str, int]]:
    rank_lookup: dict[str, dict[str, int]] = {}
    for row in predictions_df.itertuples(index=False):
        rank_lookup.setdefault(str(row.query_id), {})[str(row.target_id)] = int(row.rank)
    return rank_lookup


def blend_rank_penalties(
    blast_rank: int | None,
    cosine_rank: int | None,
    alpha: float,
    blast_depth: int,
    cosine_depth: int,
) -> float:
    blast_penalty = 1.0 if blast_rank is None else (float(blast_rank) - 1.0) / max(float(blast_depth - 1), 1.0)
    cosine_penalty = (
        1.0 if cosine_rank is None else (float(cosine_rank) - 1.0) / max(float(cosine_depth - 1), 1.0)
    )
    return alpha * blast_penalty + (1.0 - alpha) * cosine_penalty


def rank_fuse_predictions(
    blast_predictions_df: pd.DataFrame,
    cosine_predictions_df: pd.DataFrame,
    query_universe: list[str],
    alpha: float,
    blast_depth: int,
    cosine_depth: int,
    out_top_k: int,
) -> pd.DataFrame:
    blast_ranks = _rank_map(blast_predictions_df)
    cosine_ranks = _rank_map(cosine_predictions_df)

    rows: list[dict[str, object]] = []
    for query_id in query_universe:
        candidate_targets = set(blast_ranks.get(str(query_id), {}).keys()) | set(cosine_ranks.get(str(query_id), {}).keys())
        scored_targets: list[tuple[str, float, int | None, int | None]] = []
        for target_id in candidate_targets:
            blast_rank = blast_ranks.get(str(query_id), {}).get(str(target_id))
            cosine_rank = cosine_ranks.get(str(query_id), {}).get(str(target_id))
            penalty = blend_rank_penalties(
                blast_rank=blast_rank,
                cosine_rank=cosine_rank,
                alpha=float(alpha),
                blast_depth=int(blast_depth),
                cosine_depth=int(cosine_depth),
            )
            scored_targets.append((str(target_id), penalty, blast_rank, cosine_rank))

        scored_targets.sort(key=lambda item: (item[1], item[0]))
        for rank, (target_id, penalty, blast_rank, cosine_rank) in enumerate(scored_targets[:out_top_k], start=1):
            rows.append(
                {
                    "query_id": str(query_id),
                    "target_id": target_id,
                    "rank": rank,
                    "score": float(1.0 - penalty),
                    "blast_rank": blast_rank,
                    "cosine_rank": cosine_rank,
                }
            )
    return pd.DataFrame(rows)


def blast_rerank_with_cosine(
    blast_predictions_df: pd.DataFrame,
    similarity_eval: np.ndarray,
    query_ids: list[str],
    target_index_lookup: dict[str, int],
    top_n: int,
    out_top_k: int,
) -> pd.DataFrame:
    query_index_lookup = {str(query_id): idx for idx, query_id in enumerate(query_ids)}
    rows: list[dict[str, object]] = []

    for query_id in query_ids:
        query_hits = (
            blast_predictions_df.loc[blast_predictions_df["query_id"].astype(str) == str(query_id)]
            .sort_values("rank")
            .head(top_n)
        )
        candidates: list[tuple[str, float, int]] = []
        for row in query_hits.itertuples(index=False):
            target_id = str(row.target_id)
            target_idx = target_index_lookup.get(target_id)
            if target_idx is None:
                continue
            score = float(similarity_eval[query_index_lookup[str(query_id)], target_idx])
            candidates.append((target_id, score, int(row.rank)))

        candidates.sort(key=lambda item: (-item[1], item[0]))
        for rank, (target_id, score, blast_rank) in enumerate(candidates[:out_top_k], start=1):
            rows.append(
                {
                    "query_id": str(query_id),
                    "target_id": target_id,
                    "rank": rank,
                    "score": float(score),
                    "blast_rank": blast_rank,
                }
            )
    return pd.DataFrame(rows)


def parse_float_list(text: str | Iterable[float]) -> list[float]:
    if isinstance(text, str):
        return [float(piece.strip()) for piece in text.split(",") if piece.strip()]
    return [float(value) for value in text]


def parse_int_list(text: str | Iterable[int]) -> list[int]:
    if isinstance(text, str):
        return [int(piece.strip()) for piece in text.split(",") if piece.strip()]
    return [int(value) for value in text]
