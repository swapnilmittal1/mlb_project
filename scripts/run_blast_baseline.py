from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.blast_baseline import parse_blast_tabular, run_blastp, run_makeblastdb, write_subset_fasta
from src.data.pilot_subset import load_pilot_subset
from src.retrieval.benchmark_utils import (
    build_prediction_count_table,
    build_query_universe,
    build_relevance_table,
    evaluate_predictions,
    load_go_term_sets,
    metrics_to_summary_row,
)
from src.utils.config import load_pair_config
from src.utils.io import ensure_dir
from src.utils.logging import configure_logging
import logging


LOGGER = logging.getLogger(__name__)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BLASTP baseline on an existing pilot subset.")
    parser.add_argument("--pair-name", default="human_yeast")
    parser.add_argument("--species-config", default="configs/species_pairs.yaml")
    parser.add_argument("--experiment-config", default="configs/experiment.yaml")
    parser.add_argument("--subset-json", default=None, help="Path to a saved pilot subset JSON file.")
    parser.add_argument("--results-dir", default=None, help="Override benchmark results directory.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--max-target-seqs", type=int, default=2000)
    parser.add_argument("--blast-bin-dir", default=None, help="Optional directory containing blastp and makeblastdb.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    set_global_seed(args.seed)

    if args.blast_bin_dir:
        blast_bin_dir = Path(args.blast_bin_dir)
        if not blast_bin_dir.is_absolute():
            blast_bin_dir = PROJECT_ROOT / blast_bin_dir
        os.environ["PATH"] = f"{blast_bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"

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
    blast_dir = ensure_dir(results_dir / "blast_baseline")
    work_dir = ensure_dir(blast_dir / "work")

    proteins = pd.read_parquet(processed_dir / "proteins.parquet")
    relevance = build_relevance_table(processed_dir, subset)
    query_universe = build_query_universe(relevance, subset.source_accessions, subset.target_accessions)
    term_sets = load_go_term_sets(processed_dir)

    query_fasta = write_subset_fasta(
        proteins_df=proteins.loc[proteins["species_key"].astype(str) == source_key].copy(),
        accessions=query_universe,
        output_path=work_dir / f"{source_key}_queries.fasta",
    )
    target_fasta = write_subset_fasta(
        proteins_df=proteins.loc[proteins["species_key"].astype(str) == target_key].copy(),
        accessions=list(map(str, subset.target_accessions)),
        output_path=work_dir / f"{target_key}_targets.fasta",
    )

    db_prefix = work_dir / f"{target_key}_blast_db"
    blast_output = work_dir / "blastp_hits.tsv"

    LOGGER.info("Building BLAST database at %s", db_prefix)
    run_makeblastdb(target_fasta, db_prefix)
    LOGGER.info("Running BLASTP for %d queries vs %d targets", len(query_universe), len(subset.target_accessions))
    run_blastp(
        query_fasta=query_fasta,
        db_prefix=db_prefix,
        output_path=blast_output,
        max_target_seqs=args.max_target_seqs,
        num_threads=args.num_threads,
    )

    predictions = parse_blast_tabular(blast_output, top_k=args.top_k)
    predictions.to_parquet(blast_dir / f"forward_top_{args.top_k}.parquet", index=False)
    predictions.to_csv(blast_dir / f"forward_top_{args.top_k}.csv", index=False)

    metrics = evaluate_predictions(
        predictions_df=predictions,
        relevance_df=relevance,
        query_universe=query_universe,
        term_sets=term_sets,
        source_species_key=source_key,
        target_species_key=target_key,
    )

    summary_df = pd.DataFrame(
        [
            metrics_to_summary_row(
                method_name="blastp",
                metrics=metrics,
                extra_columns={
                    "max_target_seqs": args.max_target_seqs,
                    "num_threads": args.num_threads,
                },
            )
        ]
    )
    counts_df = build_prediction_count_table(
        predictions_df=predictions,
        query_universe=query_universe,
        method_name="blastp",
        extra_columns={
            "max_target_seqs": args.max_target_seqs,
            "num_threads": args.num_threads,
        },
    )

    summary_df.to_csv(blast_dir / "metrics_summary.csv", index=False)
    summary_df.to_parquet(blast_dir / "metrics_summary.parquet", index=False)
    counts_df.to_csv(blast_dir / "prediction_counts.csv", index=False)
    counts_df.to_parquet(blast_dir / "prediction_counts.parquet", index=False)

    with (blast_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "pair_name": cfg["pair_name"],
                "subset_json": str(subset_json.relative_to(PROJECT_ROOT)),
                "n_queries": len(query_universe),
                "n_targets": len(subset.target_accessions),
                "top_k": args.top_k,
                "max_target_seqs": args.max_target_seqs,
                "num_threads": args.num_threads,
                "blast_bin_dir": str(blast_bin_dir.relative_to(PROJECT_ROOT)) if args.blast_bin_dir else None,
                "blastp": metrics,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            handle,
            indent=2,
        )

    LOGGER.info("Wrote BLAST baseline outputs to %s", blast_dir)


if __name__ == "__main__":
    main()
