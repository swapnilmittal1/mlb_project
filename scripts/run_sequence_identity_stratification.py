from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.sequence_identity import (
    build_pair_method_rank_table,
    build_pair_sequence_identity_table,
    build_per_query_method_comparison,
    compute_stratified_metrics,
    load_method_predictions,
    plot_grouped_metric_by_bin,
    plot_win_loss_counts,
    select_best_reciprocal_variant,
)
from src.data.pilot_subset import load_pilot_subset
from src.retrieval.benchmark_utils import build_relevance_table
from src.utils.config import load_pair_config
from src.utils.io import ensure_dir
from src.utils.logging import configure_logging
import logging


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sequence-identity stratified evaluation on the pilot benchmark.")
    parser.add_argument("--pair-name", default="human_yeast")
    parser.add_argument("--species-config", default="configs/species_pairs.yaml")
    parser.add_argument("--experiment-config", default="configs/experiment.yaml")
    parser.add_argument("--subset-json", default=None, help="Path to a saved pilot subset JSON file.")
    parser.add_argument("--results-dir", default=None, help="Override benchmark results directory.")
    parser.add_argument("--comparison-k", type=int, default=10)
    return parser.parse_args()


def save_csv_and_parquet(df: pd.DataFrame, output_prefix: Path) -> None:
    df.to_csv(output_prefix.with_suffix(".csv"), index=False)
    df.to_parquet(output_prefix.with_suffix(".parquet"), index=False)


def main() -> None:
    args = parse_args()
    configure_logging()

    cfg = load_pair_config(args.species_config, args.experiment_config, args.pair_name)
    processed_dir = PROJECT_ROOT / cfg["output_dir"]
    source_key = str(cfg["source_species"]["key"])
    target_key = str(cfg["target_species"]["key"])

    subset_json = (
        Path(args.subset_json)
        if args.subset_json
        else (PROJECT_ROOT / cfg["output_dir"] / "subsets" / "pilot_500_2000.json")
    )
    if not subset_json.is_absolute():
        subset_json = PROJECT_ROOT / subset_json
    subset = load_pilot_subset(subset_json)

    results_dir = (
        Path(args.results_dir)
        if args.results_dir
        else (PROJECT_ROOT / cfg["output_dir"] / "benchmark_results" / subset_json.stem)
    )
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir
    output_dir = ensure_dir(results_dir / "sequence_identity_analysis")

    proteins_df = pd.read_parquet(processed_dir / "proteins.parquet")
    relevance_df = build_relevance_table(processed_dir, subset)

    reciprocal_metrics_df = pd.read_csv(results_dir / "reciprocal_sweep" / "reciprocal_sweep_metrics.csv")
    best_reciprocal = select_best_reciprocal_variant(reciprocal_metrics_df)
    method_predictions = load_method_predictions(results_dir, best_reciprocal["method"])

    identity_df = build_pair_sequence_identity_table(
        relevance_df=relevance_df,
        proteins_df=proteins_df,
        source_species_key=source_key,
        target_species_key=target_key,
    )
    pair_method_df = build_pair_method_rank_table(identity_df, method_predictions)
    stratified_metrics_df = compute_stratified_metrics(
        identity_df=identity_df,
        method_predictions=method_predictions,
        processed_dir=processed_dir,
        source_species_key=source_key,
        target_species_key=target_key,
    )
    per_query_comparison_df, win_loss_df = build_per_query_method_comparison(
        identity_df=identity_df,
        method_predictions=method_predictions,
        comparison_k=args.comparison_k,
    )

    save_csv_and_parquet(identity_df, output_dir / "ortholog_pair_sequence_identity")
    save_csv_and_parquet(pair_method_df, output_dir / "ortholog_pair_sequence_identity_with_method_ranks")
    save_csv_and_parquet(stratified_metrics_df, output_dir / "stratified_method_metrics")
    save_csv_and_parquet(per_query_comparison_df, output_dir / "per_query_method_comparison")
    save_csv_and_parquet(win_loss_df, output_dir / "method_win_loss_counts")

    plot_grouped_metric_by_bin(
        stratified_metrics_df=stratified_metrics_df,
        metric_columns=["recall@1", "recall@5", "recall@10"],
        output_path=output_dir / "stratified_recall_comparison.png",
        title="Stratified recall by sequence identity bin",
        ylabel="Recall",
    )
    plot_grouped_metric_by_bin(
        stratified_metrics_df=stratified_metrics_df,
        metric_columns=["mrr"],
        output_path=output_dir / "stratified_mrr_comparison.png",
        title="Stratified MRR by sequence identity bin",
        ylabel="MRR",
    )
    plot_grouped_metric_by_bin(
        stratified_metrics_df=stratified_metrics_df,
        metric_columns=["jaccard@1", "jaccard@5", "jaccard@10"],
        output_path=output_dir / "stratified_go_jaccard_comparison.png",
        title="Stratified GO Jaccard by sequence identity bin",
        ylabel="Mean GO Jaccard",
    )
    plot_win_loss_counts(
        win_loss_df=win_loss_df,
        output_path=output_dir / "method_win_loss_counts_by_identity_bin.png",
    )

    with (output_dir / "sequence_identity_analysis_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "pair_name": cfg["pair_name"],
                "subset_json": str(subset_json.relative_to(PROJECT_ROOT)),
                "best_reciprocal_method": best_reciprocal,
                "comparison_k": args.comparison_k,
                "outputs": {
                    "sequence_identity_table": "ortholog_pair_sequence_identity.csv",
                    "pair_method_rank_table": "ortholog_pair_sequence_identity_with_method_ranks.csv",
                    "stratified_metrics_table": "stratified_method_metrics.csv",
                    "per_query_comparison_table": "per_query_method_comparison.csv",
                    "win_loss_counts_table": "method_win_loss_counts.csv",
                },
            },
            handle,
            indent=2,
        )

    LOGGER.info("Wrote sequence identity analysis outputs to %s", output_dir)


if __name__ == "__main__":
    main()
