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

from src.analysis.go_semantic_similarity import (
    build_go_semantic_model,
    build_go_term_sets,
    mean_go_semantic_at_k,
)
from src.analysis.sequence_identity import select_best_reciprocal_variant
from src.retrieval.benchmark_utils import build_query_universe, build_relevance_table
from src.data.pilot_subset import load_pilot_subset
from src.utils.config import load_pair_config
from src.utils.io import ensure_dir
from src.utils.logging import configure_logging
import logging


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score GO semantic similarity for benchmark methods.")
    parser.add_argument("--pair-name", default="human_yeast")
    parser.add_argument("--species-config", default="configs/species_pairs.yaml")
    parser.add_argument("--experiment-config", default="configs/experiment.yaml")
    parser.add_argument("--subset-json", default=None, help="Path to a saved pilot subset JSON file.")
    parser.add_argument("--results-dir", default=None, help="Override benchmark results directory.")
    parser.add_argument("--metric", default="resnik", choices=["resnik", "lin"])
    parser.add_argument("--obo-path", default="data/go.obo")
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
    jaccard_ks = [int(value) for value in cfg.get("benchmark", {}).get("go_jaccard_k_values", [1, 5, 10])]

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
    output_dir = ensure_dir(results_dir / "go_semantic_analysis")

    go_annotations_df = pd.read_parquet(processed_dir / "go_annotations.parquet")
    term_sets = build_go_term_sets(go_annotations_df)
    model = build_go_semantic_model(go_annotations_df, PROJECT_ROOT / args.obo_path, metric=args.metric)

    relevance_df = build_relevance_table(processed_dir, subset)
    proteins_df = pd.read_parquet(processed_dir / "proteins.parquet")
    query_ids = proteins_df.loc[proteins_df["species_key"].astype(str) == source_key, "uniprot_accession"].astype(str).tolist()
    target_ids = proteins_df.loc[proteins_df["species_key"].astype(str) == target_key, "uniprot_accession"].astype(str).tolist()
    query_universe = build_query_universe(relevance_df, query_ids, target_ids)

    methods: dict[str, Path] = {
        "cosine": results_dir / "forward_top_10.parquet",
        "blastp": results_dir / "blast_baseline" / "forward_top_10.parquet",
    }
    reciprocal_metrics_path = results_dir / "reciprocal_sweep" / "reciprocal_sweep_metrics.csv"
    if reciprocal_metrics_path.is_file():
        reciprocal_metrics_df = pd.read_csv(reciprocal_metrics_path)
        best_reciprocal = select_best_reciprocal_variant(reciprocal_metrics_df)
        methods["reciprocal"] = results_dir / "reciprocal_sweep" / f"{best_reciprocal['method']}_predictions.parquet"

    hybrid_predictions_dir = results_dir / "hybrid_benchmark" / "predictions"
    if hybrid_predictions_dir.is_dir():
        for prediction_path in sorted(hybrid_predictions_dir.glob("*.parquet")):
            methods[prediction_path.stem] = prediction_path

    rows: list[dict[str, object]] = []
    for method_name, prediction_path in methods.items():
        if not prediction_path.is_file():
            LOGGER.warning("Skipping missing prediction file for %s: %s", method_name, prediction_path)
            continue
        predictions_df = pd.read_parquet(prediction_path)
        row: dict[str, object] = {"method": method_name, "metric": args.metric}
        for k in jaccard_ks:
            row[f"go_{args.metric}@{k}"] = mean_go_semantic_at_k(
                predictions_df=predictions_df,
                query_species_key=source_key,
                target_species_key=target_key,
                term_sets=term_sets,
                model=model,
                k=k,
                query_universe=query_universe,
            )
        rows.append(row)

    summary_df = pd.DataFrame(rows).sort_values("method").reset_index(drop=True)
    save_table(summary_df, output_dir / f"go_{args.metric}_summary")

    with (output_dir / "go_semantic_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "pair_name": cfg["pair_name"],
                "metric": args.metric,
                "subset_json": str(subset_json.relative_to(PROJECT_ROOT)),
                "results_dir": str(results_dir.relative_to(PROJECT_ROOT)),
                "obo_path": args.obo_path,
                "methods": list(summary_df["method"].tolist()),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            handle,
            indent=2,
        )

    LOGGER.info("Wrote GO semantic evaluation outputs to %s", output_dir)


if __name__ == "__main__":
    main()
