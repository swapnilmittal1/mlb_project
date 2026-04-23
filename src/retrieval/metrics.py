from __future__ import annotations

import math

import pandas as pd


def _relevance_lookup(relevance_df: pd.DataFrame, query_col: str, target_col: str) -> dict[str, set[str]]:
    grouped = relevance_df.groupby(query_col, dropna=False)[target_col].agg(lambda values: set(values.tolist()))
    return grouped.to_dict()


def recall_at_k(
    predictions_df: pd.DataFrame,
    relevance_df: pd.DataFrame,
    k: int,
    query_col: str = "query_id",
    target_col: str = "target_id",
    rank_col: str = "rank",
) -> float:
    return recall_at_k_with_universe(
        predictions_df,
        relevance_df,
        k,
        query_universe=None,
        query_col=query_col,
        target_col=target_col,
        rank_col=rank_col,
    )


def recall_at_k_with_universe(
    predictions_df: pd.DataFrame,
    relevance_df: pd.DataFrame,
    k: int,
    query_universe: list | None = None,
    query_col: str = "query_id",
    target_col: str = "target_id",
    rank_col: str = "rank",
) -> float:
    """
    If query_universe is provided, evaluate on every query in that set (treats missing
    predictions as a miss). Otherwise use all unique query_id values in relevance_df.
    """
    relevant = _relevance_lookup(relevance_df, query_col, target_col)
    if query_universe is None:
        queries: list = sorted(relevant.keys(), key=str)
    else:
        queries = list(query_universe)
    if not queries:
        return 0.0
    hits = 0
    pred = predictions_df.loc[predictions_df[rank_col] <= k]
    for query_id in queries:
        predicted = set(
            pred.loc[pred[query_col] == query_id, target_col].astype(str).tolist()
        )
        if predicted & set(map(str, relevant.get(query_id, set()))):
            hits += 1
    return hits / len(queries)


def mean_reciprocal_rank(
    predictions_df: pd.DataFrame,
    relevance_df: pd.DataFrame,
    query_col: str = "query_id",
    target_col: str = "target_id",
    rank_col: str = "rank",
) -> float:
    return mrr_with_universe(
        predictions_df,
        relevance_df,
        query_universe=None,
        query_col=query_col,
        target_col=target_col,
        rank_col=rank_col,
    )


def mrr_with_universe(
    predictions_df: pd.DataFrame,
    relevance_df: pd.DataFrame,
    query_universe: list | None = None,
    query_col: str = "query_id",
    target_col: str = "target_id",
    rank_col: str = "rank",
) -> float:
    relevant = _relevance_lookup(relevance_df, query_col, target_col)
    if query_universe is None:
        queries: list = sorted(relevant.keys(), key=str)
    else:
        queries = list(query_universe)
    if not queries:
        return 0.0
    reciprocal_ranks: list[float] = []
    for query_id in queries:
        relevant_targets = {str(t) for t in relevant.get(query_id, set())}
        query_hits = predictions_df.loc[predictions_df[query_col] == query_id].sort_values(rank_col)
        reciprocal_rank = 0.0
        for _, row in query_hits.iterrows():
            if str(row[target_col]) in relevant_targets:
                reciprocal_rank = 1.0 / float(row[rank_col])
                break
        reciprocal_ranks.append(reciprocal_rank)
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def ndcg_at_k(
    predictions_df: pd.DataFrame,
    relevance_df: pd.DataFrame,
    k: int,
    query_col: str = "query_id",
    target_col: str = "target_id",
    rank_col: str = "rank",
) -> float:
    relevant = _relevance_lookup(relevance_df, query_col, target_col)
    scores: list[float] = []

    for query_id, relevant_targets in relevant.items():
        query_hits = predictions_df.loc[
            (predictions_df[query_col] == query_id) & (predictions_df[rank_col] <= k)
        ].sort_values(rank_col)

        dcg = 0.0
        for _, row in query_hits.iterrows():
            gain = 1.0 if row[target_col] in relevant_targets else 0.0
            if gain:
                dcg += gain / math.log2(float(row[rank_col]) + 1.0)

        ideal_hits = min(len(relevant_targets), k)
        idcg = sum(1.0 / math.log2(rank + 1.0) for rank in range(1, ideal_hits + 1))
        scores.append(dcg / idcg if idcg > 0 else 0.0)

    return sum(scores) / max(len(scores), 1)
