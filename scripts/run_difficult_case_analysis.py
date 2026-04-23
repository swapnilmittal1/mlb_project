from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.difficult_cases import (
    build_case_study_table,
    build_case_summary_table,
    build_disagreement_go_summary,
    save_case_tables,
)
from src.utils.config import load_pair_config
from src.utils.io import ensure_dir
from src.utils.logging import configure_logging
import logging


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build difficult-case tables for the pilot benchmark.")
    parser.add_argument("--pair-name", default="human_yeast")
    parser.add_argument("--species-config", default="configs/species_pairs.yaml")
    parser.add_argument("--experiment-config", default="configs/experiment.yaml")
    parser.add_argument("--results-dir", default=None, help="Override benchmark results directory.")
    parser.add_argument("--processed-dir", default=None, help="Override processed pair directory.")
    parser.add_argument("--source-species-key", default=None, help="Override query species key.")
    parser.add_argument("--target-species-key", default=None, help="Override target species key.")
    return parser.parse_args()


def save_table(df: pd.DataFrame, output_prefix: Path) -> None:
    df.to_csv(output_prefix.with_suffix(".csv"), index=False)
    df.to_parquet(output_prefix.with_suffix(".parquet"), index=False)


def main() -> None:
    args = parse_args()
    configure_logging()

    cfg = load_pair_config(args.species_config, args.experiment_config, args.pair_name)

    processed_dir = Path(args.processed_dir) if args.processed_dir else (PROJECT_ROOT / cfg["output_dir"])
    if not processed_dir.is_absolute():
        processed_dir = PROJECT_ROOT / processed_dir
    results_dir = (
        Path(args.results_dir)
        if args.results_dir
        else (processed_dir / "benchmark_results" / "pilot_500_2000")
    )
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir

    output_dir = ensure_dir(results_dir / "difficult_case_analysis")

    per_query_df = pd.read_csv(results_dir / "sequence_identity_analysis" / "per_query_method_comparison.csv")
    pair_ranks_df = pd.read_csv(
        results_dir / "sequence_identity_analysis" / "ortholog_pair_sequence_identity_with_method_ranks.csv"
    )
    proteins_df = pd.read_parquet(processed_dir / "proteins.parquet")
    go_annotations_df = pd.read_parquet(processed_dir / "go_annotations.parquet")
    cosine_predictions_df = pd.read_parquet(results_dir / "forward_top_10.parquet")
    blast_predictions_df = pd.read_parquet(results_dir / "blast_baseline" / "forward_top_10.parquet")

    case_df = build_case_study_table(
        per_query_df=per_query_df,
        pair_ranks_df=pair_ranks_df,
        proteins_df=proteins_df,
        go_annotations_df=go_annotations_df,
        cosine_predictions_df=cosine_predictions_df,
        blast_predictions_df=blast_predictions_df,
        source_species_key=args.source_species_key or str(cfg["source_species"]["key"]),
        target_species_key=args.target_species_key or str(cfg["target_species"]["key"]),
    )
    summary_df = build_case_summary_table(case_df)
    disagreement_go_df = build_disagreement_go_summary(case_df)

    save_case_tables(case_df, output_dir)
    save_table(summary_df, output_dir / "difficult_case_summary")
    save_table(disagreement_go_df, output_dir / "difficult_case_go_jaccard_summary")

    with (output_dir / "difficult_case_analysis_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "results_dir": str(results_dir.relative_to(PROJECT_ROOT)),
                "processed_dir": str(processed_dir.relative_to(PROJECT_ROOT)),
                "source_species_key": args.source_species_key or str(cfg["source_species"]["key"]),
                "target_species_key": args.target_species_key or str(cfg["target_species"]["key"]),
                "n_cosine_better": int((case_df["case_group"] == "cosine better").sum()),
                "n_blast_better": int((case_df["case_group"] == "blast better").sum()),
                "n_ties": int((case_df["case_group"] == "tie").sum()),
            },
            handle,
            indent=2,
        )

    LOGGER.info("Wrote difficult case analysis outputs to %s", output_dir)


if __name__ == "__main__":
    main()
