from __future__ import annotations

import pandas as pd


def go_jaccard(set_a: set[str], set_b: set[str]) -> float:
    union = set_a | set_b
    if not union:
        return 0.0
    inter = set_a & set_b
    return len(inter) / len(union)


def build_go_term_sets_by_species(
    go_annotations: pd.DataFrame,
) -> dict[tuple[str, str], frozenset[str]]:
    """
    Map (species_key, uniprot_accession) -> frozenset of GO term IDs.
    """
    rows: dict[tuple[str, str], set[str]] = {}
    for row in go_annotations.itertuples(index=False):
        key = (str(row.species_key), str(row.uniprot_accession))
        term = str(row.go_id)
        rows.setdefault(key, set()).add(term)
    return {key: frozenset(values) for key, values in rows.items()}


def mean_go_jaccard_at_k(
    predictions_df: pd.DataFrame,
    query_species_key: str,
    target_species_key: str,
    term_sets: dict[tuple[str, str], frozenset[str]],
    k: int,
    query_col: str = "query_id",
    target_col: str = "target_id",
    rank_col: str = "rank",
    query_universe: list[str] | None = None,
) -> float:
    """
    For each query, mean Jaccard between query GO set and each of the top-k targets' GO sets, then mean over queries.
    Proteins with no GO annotations use an empty set.
    If query_universe is set, every query in that list is included (missing = mean Jaccard 0.0 for that query).
    """
    preds = predictions_df.loc[predictions_df[rank_col] <= k].copy()
    grouped = {
        str(qid): g.sort_values(rank_col)
        for qid, g in preds.groupby(query_col, sort=False)
    }
    if query_universe is None:
        queries: list[str] = sorted(grouped.keys(), key=str)
    else:
        queries = [str(x) for x in query_universe]
    if not queries:
        return 0.0
    scores: list[float] = []
    for query_id in queries:
        group = grouped.get(query_id)
        qset = set(term_sets.get((query_species_key, str(query_id)), frozenset()))
        if group is None or group.empty:
            scores.append(0.0)
            continue
        row_scores: list[float] = []
        for _, r in group.iterrows():
            tset = set(term_sets.get((target_species_key, str(r[target_col])), frozenset()))
            row_scores.append(go_jaccard(qset, tset))
        if row_scores:
            scores.append(float(sum(row_scores) / len(row_scores)))
        else:
            scores.append(0.0)
    return float(sum(scores) / len(scores))
