from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.benchmark_outputs import load_available_predictions
from src.analysis.query_difficulty import (
    assign_tercile_bins,
    build_query_metadata,
    compute_slice_metrics,
    plot_slice_metric,
)
from src.data.pilot_subset import load_pilot_subset
from src.retrieval.benchmark_utils import build_relevance_table, load_go_term_sets
from src.utils.config import load_pair_config
from src.utils.io import ensure_dir
from src.utils.logging import configure_logging
import logging


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run query difficulty analyses by length and GO density.")
    parser.add_argument("--pair-name", default="human_yeast")
    parser.add_argument("--species-config", default="configs/species_pairs.yaml")
    parser.add_argument("--experiment-config", default="configs/experiment.yaml")
    parser.add_argument("--subset-json", default=None, help="Path to a saved pilot subset JSON file.")
    parser.add_argument("--results-dir", default=None, help="Override benchmark results directory.")
    return parser.parse_args()


def save_table(df: pd.DataFrame, output_prefix: Path) -> None:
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
    output_dir = ensure_dir(results_dir / "query_difficulty_analysis")

    proteins_df = pd.read_parquet(processed_dir / "proteins.parquet")
    go_annotations_df = pd.read_parquet(processed_dir / "go_annotations.parquet")
    query_metadata_df = build_query_metadata(proteins_df, go_annotations_df, source_key)
    query_metadata_df["length_bin"] = assign_tercile_bins(
        query_metadata_df["sequence_length"],
        labels=["short", "medium", "long"],
    )
    query_metadata_df["go_density_bin"] = assign_tercile_bins(
        query_metadata_df["go_annotation_count"],
        labels=["sparse", "medium", "dense"],
    )

    relevance_df = build_relevance_table(processed_dir, subset)
    method_predictions = load_available_predictions(results_dir)
    term_sets = load_go_term_sets(processed_dir)

    metrics_df = pd.concat(
        [
            compute_slice_metrics(
                query_metadata_df=query_metadata_df,
                bin_column="length_bin",
                method_predictions=method_predictions,
                relevance_df=relevance_df,
                term_sets=term_sets,
                source_species_key=source_key,
                target_species_key=target_key,
            ),
            compute_slice_metrics(
                query_metadata_df=query_metadata_df,
                bin_column="go_density_bin",
                method_predictions=method_predictions,
                relevance_df=relevance_df,
                term_sets=term_sets,
                source_species_key=source_key,
                target_species_key=target_key,
            ),
        ],
        ignore_index=True,
    )

    save_table(query_metadata_df, output_dir / "query_metadata_bins")
    save_table(metrics_df, output_dir / "query_difficulty_metrics")

    plot_slice_metric(
        metrics_df=metrics_df,
        slice_type="length_bin",
        metric_name="recall@10",
        output_path=output_dir / "length_bin_recall10.png",
        title="Recall@10 by query length bin",
    )
    plot_slice_metric(
        metrics_df=metrics_df,
        slice_type="go_density_bin",
        metric_name="recall@10",
        output_path=output_dir / "go_density_recall10.png",
        title="Recall@10 by GO annotation density bin",
    )
    plot_slice_metric(
        metrics_df=metrics_df,
        slice_type="length_bin",
        metric_name="mrr",
        output_path=output_dir / "length_bin_mrr.png",
        title="MRR by query length bin",
    )
    plot_slice_metric(
        metrics_df=metrics_df,
        slice_type="go_density_bin",
        metric_name="mrr",
        output_path=output_dir / "go_density_mrr.png",
        title="MRR by GO annotation density bin",
    )

    with (output_dir / "query_difficulty_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "pair_name": cfg["pair_name"],
                "results_dir": str(results_dir.relative_to(PROJECT_ROOT)),
                "subset_json": str(subset_json.relative_to(PROJECT_ROOT)),
                "methods": sorted(method_predictions.keys()),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            handle,
            indent=2,
        )

    LOGGER.info("Wrote query difficulty analysis outputs to %s", output_dir)


if __name__ == "__main__":
    main()
