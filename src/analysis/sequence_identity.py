from __future__ import annotations

from pathlib import Path
from typing import Any

from Bio import Align
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.retrieval.benchmark_utils import evaluate_predictions, load_go_term_sets


IDENTITY_BIN_ORDER = ["<30%", "30-50%", ">50%"]


def compute_pair_sequence_identity(
    query_sequence: str,
    target_sequence: str,
    aligner: Align.PairwiseAligner | None = None,
) -> dict[str, float | int]:
    if aligner is None:
        aligner = build_global_aligner()

    alignment = aligner.align(query_sequence, target_sequence)[0]
    coordinates = alignment.coordinates
    matches = 0
    alignment_length = 0

    for step_idx in range(coordinates.shape[1] - 1):
        query_start = int(coordinates[0, step_idx])
        query_end = int(coordinates[0, step_idx + 1])
        target_start = int(coordinates[1, step_idx])
        target_end = int(coordinates[1, step_idx + 1])
        query_span = query_end - query_start
        target_span = target_end - target_start

        alignment_length += max(query_span, target_span)
        if query_span == target_span and query_span > 0:
            query_segment = query_sequence[query_start:query_end]
            target_segment = target_sequence[target_start:target_end]
            matches += sum(
                1 for query_residue, target_residue in zip(query_segment, target_segment, strict=True)
                if query_residue == target_residue
            )

    identity = 0.0 if alignment_length == 0 else 100.0 * matches / alignment_length
    return {
        "sequence_identity": float(identity),
        "alignment_length": int(alignment_length),
        "query_length": int(len(query_sequence)),
        "target_length": int(len(target_sequence)),
    }


def build_global_aligner() -> Align.PairwiseAligner:
    aligner = Align.PairwiseAligner(mode="global")
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -1.0
    aligner.extend_gap_score = -0.5
    return aligner


def assign_identity_bin(sequence_identity: float) -> str:
    if sequence_identity < 30.0:
        return "<30%"
    if sequence_identity <= 50.0:
        return "30-50%"
    return ">50%"


def build_sequence_lookup(
    proteins_df: pd.DataFrame,
    species_key: str,
) -> dict[str, str]:
    species_df = proteins_df.loc[proteins_df["species_key"].astype(str) == str(species_key)].copy()
    species_df["uniprot_accession"] = species_df["uniprot_accession"].astype(str)
    species_df["sequence"] = species_df["sequence"].astype(str)
    return dict(zip(species_df["uniprot_accession"], species_df["sequence"], strict=True))


def build_pair_sequence_identity_table(
    relevance_df: pd.DataFrame,
    proteins_df: pd.DataFrame,
    source_species_key: str,
    target_species_key: str,
) -> pd.DataFrame:
    query_sequence_lookup = build_sequence_lookup(proteins_df, source_species_key)
    target_sequence_lookup = build_sequence_lookup(proteins_df, target_species_key)
    aligner = build_global_aligner()

    rows: list[dict[str, Any]] = []
    for row in relevance_df.itertuples(index=False):
        query_id = str(row.query_id)
        target_id = str(row.target_id)
        query_sequence = query_sequence_lookup[query_id]
        target_sequence = target_sequence_lookup[target_id]
        metrics = compute_pair_sequence_identity(query_sequence, target_sequence, aligner)
        rows.append(
            {
                "query_uniprot_accession": query_id,
                "target_uniprot_accession": target_id,
                **metrics,
                "identity_bin": assign_identity_bin(float(metrics["sequence_identity"])),
            }
        )

    identity_df = pd.DataFrame(rows)
    identity_df["identity_bin"] = pd.Categorical(
        identity_df["identity_bin"],
        categories=IDENTITY_BIN_ORDER,
        ordered=True,
    )
    return identity_df.sort_values(
        ["identity_bin", "sequence_identity", "query_uniprot_accession", "target_uniprot_accession"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)


def select_best_reciprocal_variant(reciprocal_metrics_df: pd.DataFrame) -> dict[str, Any]:
    best_row = reciprocal_metrics_df.sort_values(
        ["recall@10", "mrr", "recall@5", "recall@1", "forward_pool", "reciprocal_k"],
        ascending=[False, False, False, False, False, False],
    ).iloc[0]
    return {
        "method": str(best_row["method"]),
        "reciprocal_k": int(best_row["reciprocal_k"]),
        "forward_pool": int(best_row["forward_pool"]),
    }


def load_method_predictions(
    results_dir: Path,
    reciprocal_method_name: str,
) -> dict[str, pd.DataFrame]:
    return {
        "cosine": pd.read_parquet(results_dir / "forward_top_10.parquet").copy(),
        "reciprocal": pd.read_parquet(
            results_dir / "reciprocal_sweep" / f"{reciprocal_method_name}_predictions.parquet"
        ).copy(),
        "blastp": pd.read_parquet(results_dir / "blast_baseline" / "forward_top_10.parquet").copy(),
    }


def build_pair_method_rank_table(
    identity_df: pd.DataFrame,
    method_predictions: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    pair_df = identity_df.copy()
    pair_df = pair_df.rename(
        columns={
            "query_uniprot_accession": "query_id",
            "target_uniprot_accession": "target_id",
        }
    )

    for method_name, predictions_df in method_predictions.items():
        method_ranks = predictions_df[["query_id", "target_id", "rank"]].rename(columns={"rank": f"{method_name}_rank"})
        pair_df = pair_df.merge(method_ranks, on=["query_id", "target_id"], how="left")

    return pair_df.rename(
        columns={
            "query_id": "query_uniprot_accession",
            "target_id": "target_uniprot_accession",
        }
    )


def compute_stratified_metrics(
    identity_df: pd.DataFrame,
    method_predictions: dict[str, pd.DataFrame],
    processed_dir: Path,
    source_species_key: str,
    target_species_key: str,
) -> pd.DataFrame:
    term_sets = load_go_term_sets(processed_dir)
    rows: list[dict[str, Any]] = []

    for identity_bin in IDENTITY_BIN_ORDER:
        bin_pairs = identity_df.loc[identity_df["identity_bin"] == identity_bin].copy()
        relevance_df = (
            bin_pairs[["query_uniprot_accession", "target_uniprot_accession"]]
            .rename(
                columns={
                    "query_uniprot_accession": "query_id",
                    "target_uniprot_accession": "target_id",
                }
            )
            .reset_index(drop=True)
        )
        query_universe = sorted(relevance_df["query_id"].astype(str).unique().tolist(), key=str)

        for method_name, predictions_df in method_predictions.items():
            method_metrics = evaluate_predictions(
                predictions_df=predictions_df,
                relevance_df=relevance_df,
                query_universe=query_universe,
                term_sets=term_sets,
                source_species_key=source_species_key,
                target_species_key=target_species_key,
            )
            rows.append(
                {
                    "identity_bin": identity_bin,
                    "method": method_name,
                    "n_queries": len(query_universe),
                    "n_ground_truth_pairs": len(relevance_df),
                    "mean_sequence_identity": float(bin_pairs["sequence_identity"].mean()),
                    "median_sequence_identity": float(bin_pairs["sequence_identity"].median()),
                    "recall@1": method_metrics["recall_at_1"],
                    "recall@5": method_metrics["recall_at_5"],
                    "recall@10": method_metrics["recall_at_10"],
                    "mrr": method_metrics["mrr"],
                    "jaccard@1": method_metrics["mean_go_jaccard_at_1"],
                    "jaccard@5": method_metrics["mean_go_jaccard_at_5"],
                    "jaccard@10": method_metrics["mean_go_jaccard_at_10"],
                    "query_coverage": method_metrics["query_coverage"],
                    "mean_predictions_per_query": method_metrics["mean_predictions_per_query"],
                }
            )

    stratified_df = pd.DataFrame(rows)
    stratified_df["identity_bin"] = pd.Categorical(
        stratified_df["identity_bin"],
        categories=IDENTITY_BIN_ORDER,
        ordered=True,
    )
    return stratified_df.sort_values(["identity_bin", "method"]).reset_index(drop=True)


def best_rank_by_query(
    predictions_df: pd.DataFrame,
    relevance_df: pd.DataFrame,
    query_universe: list[str],
) -> pd.Series:
    relevant_pairs = relevance_df.assign(_is_relevant=True)
    hits = predictions_df.merge(relevant_pairs, on=["query_id", "target_id"], how="inner")
    best_ranks = hits.groupby("query_id")["rank"].min()
    return best_ranks.reindex(query_universe, fill_value=np.inf)


def compare_two_methods(
    left_rank: float,
    right_rank: float,
    comparison_k: int,
    left_label: str,
    right_label: str,
) -> str:
    left_hit = left_rank <= comparison_k
    right_hit = right_rank <= comparison_k

    if not left_hit and not right_hit:
        return "neither top-k"
    if left_hit and not right_hit:
        return f"{left_label} better"
    if right_hit and not left_hit:
        return f"{right_label} better"
    if left_rank < right_rank:
        return f"{left_label} better"
    if right_rank < left_rank:
        return f"{right_label} better"
    return "tie"


def build_per_query_method_comparison(
    identity_df: pd.DataFrame,
    method_predictions: dict[str, pd.DataFrame],
    comparison_k: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []

    for identity_bin in IDENTITY_BIN_ORDER:
        bin_pairs = identity_df.loc[identity_df["identity_bin"] == identity_bin].copy()
        relevance_df = (
            bin_pairs[["query_uniprot_accession", "target_uniprot_accession"]]
            .rename(
                columns={
                    "query_uniprot_accession": "query_id",
                    "target_uniprot_accession": "target_id",
                }
            )
            .reset_index(drop=True)
        )
        query_universe = sorted(relevance_df["query_id"].astype(str).unique().tolist(), key=str)

        cosine_ranks = best_rank_by_query(method_predictions["cosine"], relevance_df, query_universe)
        blast_ranks = best_rank_by_query(method_predictions["blastp"], relevance_df, query_universe)
        reciprocal_ranks = best_rank_by_query(method_predictions["reciprocal"], relevance_df, query_universe)

        for query_id in query_universe:
            blast_rank = float(blast_ranks.loc[query_id])
            cosine_rank = float(cosine_ranks.loc[query_id])
            reciprocal_rank = float(reciprocal_ranks.loc[query_id])
            rows.append(
                {
                    "identity_bin": identity_bin,
                    "query_uniprot_accession": query_id,
                    "comparison_k": comparison_k,
                    "blast_best_rank": None if np.isinf(blast_rank) else int(blast_rank),
                    "cosine_best_rank": None if np.isinf(cosine_rank) else int(cosine_rank),
                    "reciprocal_best_rank": None if np.isinf(reciprocal_rank) else int(reciprocal_rank),
                    "blast_vs_cosine": compare_two_methods(blast_rank, cosine_rank, comparison_k, "blast", "cosine"),
                }
            )

    comparison_df = pd.DataFrame(rows)
    comparison_df["identity_bin"] = pd.Categorical(
        comparison_df["identity_bin"],
        categories=IDENTITY_BIN_ORDER,
        ordered=True,
    )
    comparison_df = comparison_df.sort_values(["identity_bin", "query_uniprot_accession"]).reset_index(drop=True)

    win_loss_df = (
        comparison_df.groupby(["identity_bin", "blast_vs_cosine"], observed=False)
        .size()
        .reset_index(name="query_count")
        .sort_values(["identity_bin", "blast_vs_cosine"])
        .reset_index(drop=True)
    )
    return comparison_df, win_loss_df


def plot_grouped_metric_by_bin(
    stratified_metrics_df: pd.DataFrame,
    metric_columns: list[str],
    output_path: Path,
    title: str,
    ylabel: str,
) -> None:
    methods = ["cosine", "reciprocal", "blastp"]
    fig, axes = plt.subplots(1, len(metric_columns), figsize=(5 * len(metric_columns), 5), sharey=True)
    if len(metric_columns) == 1:
        axes = [axes]

    x = np.arange(len(IDENTITY_BIN_ORDER))
    width = 0.24

    for axis, metric_name in zip(axes, metric_columns, strict=True):
        for method_idx, method_name in enumerate(methods):
            method_df = stratified_metrics_df.loc[stratified_metrics_df["method"] == method_name].copy()
            method_df = method_df.set_index("identity_bin").reindex(IDENTITY_BIN_ORDER)
            axis.bar(x + (method_idx - 1) * width, method_df[metric_name].to_numpy(), width=width, label=method_name)

        axis.set_xticks(x)
        axis.set_xticklabels(IDENTITY_BIN_ORDER)
        axis.set_title(metric_name)
        axis.set_ylim(bottom=0.0, top=1.0 if "recall" in metric_name or metric_name == "mrr" else None)
        axis.set_ylabel(ylabel)

    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_win_loss_counts(
    win_loss_df: pd.DataFrame,
    output_path: Path,
) -> None:
    label_order = ["blast better", "cosine better", "tie", "neither top-k"]
    pivot_df = (
        win_loss_df.pivot(index="identity_bin", columns="blast_vs_cosine", values="query_count")
        .reindex(index=IDENTITY_BIN_ORDER, columns=label_order)
        .fillna(0)
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    bottom = np.zeros(len(pivot_df), dtype=float)
    for label in label_order:
        values = pivot_df[label].to_numpy()
        ax.bar(pivot_df.index.astype(str), values, bottom=bottom, label=label)
        bottom += values

    ax.set_title("Blast vs cosine query wins by identity bin")
    ax.set_ylabel("Query count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
