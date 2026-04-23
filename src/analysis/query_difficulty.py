from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from src.retrieval.benchmark_utils import evaluate_predictions


def assign_tercile_bins(series: pd.Series, labels: list[str]) -> pd.Series:
    ranked = series.rank(method="first")
    return pd.qcut(ranked, q=3, labels=labels)


def build_query_metadata(
    proteins_df: pd.DataFrame,
    go_annotations_df: pd.DataFrame,
    source_species_key: str,
) -> pd.DataFrame:
    queries = proteins_df.loc[proteins_df["species_key"].astype(str) == str(source_species_key)].copy()
    queries["query_id"] = queries["uniprot_accession"].astype(str)
    go_counts = (
        go_annotations_df.loc[go_annotations_df["species_key"].astype(str) == str(source_species_key)]
        .groupby("uniprot_accession")["go_id"]
        .nunique()
        .rename("go_annotation_count")
        .reset_index()
        .rename(columns={"uniprot_accession": "query_id"})
    )
    queries = queries.merge(go_counts, on="query_id", how="left")
    queries["go_annotation_count"] = queries["go_annotation_count"].fillna(0).astype(int)
    return queries[["query_id", "sequence_length", "go_annotation_count"]].drop_duplicates(subset=["query_id"])


def compute_slice_metrics(
    query_metadata_df: pd.DataFrame,
    bin_column: str,
    method_predictions: dict[str, pd.DataFrame],
    relevance_df: pd.DataFrame,
    term_sets: dict[tuple[str, str], frozenset[str]],
    source_species_key: str,
    target_species_key: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for bin_value in query_metadata_df[bin_column].dropna().unique().tolist():
        query_slice = query_metadata_df.loc[query_metadata_df[bin_column] == bin_value, "query_id"].astype(str).tolist()
        relevance_slice = relevance_df.loc[relevance_df["query_id"].astype(str).isin(query_slice)].copy()
        for method_name, predictions_df in method_predictions.items():
            metrics = evaluate_predictions(
                predictions_df=predictions_df,
                relevance_df=relevance_slice,
                query_universe=query_slice,
                term_sets=term_sets,
                source_species_key=source_species_key,
                target_species_key=target_species_key,
            )
            rows.append(
                {
                    "slice_type": bin_column,
                    "slice_bin": str(bin_value),
                    "method": method_name,
                    "n_queries": len(query_slice),
                    "recall@1": metrics["recall_at_1"],
                    "recall@5": metrics["recall_at_5"],
                    "recall@10": metrics["recall_at_10"],
                    "mrr": metrics["mrr"],
                    "jaccard@1": metrics["mean_go_jaccard_at_1"],
                    "jaccard@5": metrics["mean_go_jaccard_at_5"],
                    "jaccard@10": metrics["mean_go_jaccard_at_10"],
                    "query_coverage": metrics["query_coverage"],
                }
            )
    return pd.DataFrame(rows).sort_values(["slice_type", "slice_bin", "method"]).reset_index(drop=True)


def plot_slice_metric(
    metrics_df: pd.DataFrame,
    slice_type: str,
    metric_name: str,
    output_path,
    title: str,
) -> None:
    plot_df = metrics_df.loc[metrics_df["slice_type"] == slice_type].copy()
    bins = plot_df["slice_bin"].drop_duplicates().tolist()
    methods = plot_df["method"].drop_duplicates().tolist()
    x = range(len(bins))
    width = 0.8 / max(len(methods), 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    for method_idx, method_name in enumerate(methods):
        method_df = (
            plot_df.loc[plot_df["method"] == method_name]
            .set_index("slice_bin")
            .reindex(bins)
        )
        offsets = [value - 0.4 + (method_idx + 0.5) * width for value in x]
        ax.bar(offsets, method_df[metric_name].to_numpy(), width=width, label=method_name)

    ax.set_xticks(list(x))
    ax.set_xticklabels(bins)
    ax.set_ylabel(metric_name)
    ax.set_title(title)
    ax.set_ylim(bottom=0.0)
    if metric_name in {"recall@1", "recall@5", "recall@10", "mrr"}:
        ax.set_ylim(top=1.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
