from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.pilot_subset import PilotSubset, load_pilot_subset
from src.retrieval.go_jaccard import build_go_term_sets_by_species, mean_go_jaccard_at_k
from src.retrieval.metrics import mrr_with_universe, recall_at_k_with_universe


def load_subset_if_present(subset_json_path: str | Path | None) -> PilotSubset | None:
    if subset_json_path is None:
        return None
    return load_pilot_subset(subset_json_path)


def load_embedding_bundle(
    emb_dir: Path,
    source_key: str,
    target_key: str,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    source_array = np.asarray(np.load(emb_dir / f"{source_key}_esm2_mean.npy", mmap_mode="r"), dtype=np.float32)
    target_array = np.asarray(np.load(emb_dir / f"{target_key}_esm2_mean.npy", mmap_mode="r"), dtype=np.float32)
    source_rows = pd.read_parquet(emb_dir / f"{source_key}_rows.parquet")
    target_rows = pd.read_parquet(emb_dir / f"{target_key}_rows.parquet")
    source_ids = source_rows["uniprot_accession"].astype(str).tolist()
    target_ids = target_rows["uniprot_accession"].astype(str).tolist()
    return source_array, target_array, source_ids, target_ids


def build_relevance_table(
    processed_dir: Path,
    subset: PilotSubset | None,
) -> pd.DataFrame:
    ortholog_pairs = pd.read_parquet(processed_dir / "ortholog_pairs.parquet")
    relevance = (
        ortholog_pairs[["source_uniprot_accession", "target_uniprot_accession"]]
        .astype(str)
        .rename(
            columns={
                "source_uniprot_accession": "query_id",
                "target_uniprot_accession": "target_id",
            }
        )
    )
    if subset is not None:
        relevance = relevance.loc[
            relevance["query_id"].isin(subset.source_accessions)
            & relevance["target_id"].isin(subset.target_accessions)
        ].copy()
    return relevance.reset_index(drop=True)


def build_query_universe(
    relevance_df: pd.DataFrame,
    query_ids_available: list[str],
    target_ids_available: list[str],
) -> list[str]:
    query_id_set = set(map(str, query_ids_available))
    target_id_set = set(map(str, target_ids_available))
    queries = {
        str(query_id)
        for query_id, target_id in zip(
            relevance_df["query_id"].tolist(),
            relevance_df["target_id"].tolist(),
            strict=True,
        )
        if str(query_id) in query_id_set and str(target_id) in target_id_set
    }
    return sorted(queries, key=str)


def load_go_term_sets(processed_dir: Path) -> dict[tuple[str, str], frozenset[str]]:
    go_annotations = pd.read_parquet(processed_dir / "go_annotations.parquet")
    return build_go_term_sets_by_species(go_annotations)


def evaluate_predictions(
    predictions_df: pd.DataFrame,
    relevance_df: pd.DataFrame,
    query_universe: list[str],
    term_sets: dict[tuple[str, str], frozenset[str]],
    source_species_key: str,
    target_species_key: str,
    top_k_values: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for k in top_k_values:
        metrics[f"recall_at_{k}"] = float(
            recall_at_k_with_universe(
                predictions_df,
                relevance_df,
                k,
                query_universe=query_universe,
            )
        )
    metrics["mrr"] = float(
        mrr_with_universe(
            predictions_df,
            relevance_df,
            query_universe=query_universe,
        )
    )
    for k in top_k_values:
        metrics[f"mean_go_jaccard_at_{k}"] = float(
            mean_go_jaccard_at_k(
                predictions_df,
                source_species_key,
                target_species_key,
                term_sets,
                k,
                query_universe=query_universe,
            )
        )

    counts = (
        predictions_df.groupby("query_id")["target_id"].count().reindex(query_universe, fill_value=0).astype(int)
    )
    metrics["query_coverage"] = float((counts > 0).mean()) if len(counts) else 0.0
    metrics["mean_predictions_per_query"] = float(counts.mean()) if len(counts) else 0.0
    metrics["median_predictions_per_query"] = float(counts.median()) if len(counts) else 0.0
    metrics["queries_with_predictions"] = float((counts > 0).sum())
    metrics["n_queries"] = float(len(query_universe))
    return metrics


def build_prediction_count_table(
    predictions_df: pd.DataFrame,
    query_universe: list[str],
    method_name: str,
    extra_columns: dict[str, Any] | None = None,
) -> pd.DataFrame:
    counts = (
        predictions_df.groupby("query_id")["target_id"].count().reindex(query_universe, fill_value=0).astype(int)
    )
    df = pd.DataFrame(
        {
            "method": method_name,
            "query_id": counts.index.astype(str),
            "prediction_count": counts.values.astype(int),
        }
    )
    if extra_columns:
        for key, value in extra_columns.items():
            df[key] = value
    return df


def metrics_to_summary_row(
    method_name: str,
    metrics: dict[str, float],
    extra_columns: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "method": method_name,
        "recall@1": metrics["recall_at_1"],
        "recall@5": metrics["recall_at_5"],
        "recall@10": metrics["recall_at_10"],
        "mrr": metrics["mrr"],
        "jaccard@1": metrics["mean_go_jaccard_at_1"],
        "jaccard@5": metrics["mean_go_jaccard_at_5"],
        "jaccard@10": metrics["mean_go_jaccard_at_10"],
        "query_coverage": metrics["query_coverage"],
        "mean_predictions_per_query": metrics["mean_predictions_per_query"],
        "median_predictions_per_query": metrics["median_predictions_per_query"],
    }
    if extra_columns:
        row.update(extra_columns)
    return row
