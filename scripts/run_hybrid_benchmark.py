from __future__ import annotations

import argparse
import json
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

from src.baselines.blast_baseline import parse_blast_tabular
from src.data.pilot_subset import load_pilot_subset
from src.retrieval.benchmark_utils import (
    build_prediction_count_table,
    build_query_universe,
    build_relevance_table,
    evaluate_predictions,
    load_embedding_bundle,
    load_go_term_sets,
    metrics_to_summary_row,
)
from src.retrieval.cosine_retrieval import l2_normalize
from src.retrieval.hybrid import (
    blast_rerank_with_cosine,
    build_top_k_from_similarity,
    parse_float_list,
    parse_int_list,
    rank_fuse_predictions,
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
    parser = argparse.ArgumentParser(description="Run hybrid BLAST+ESM retrieval methods on an existing benchmark.")
    parser.add_argument("--pair-name", default="human_yeast")
    parser.add_argument("--species-config", default="configs/species_pairs.yaml")
    parser.add_argument("--experiment-config", default="configs/experiment.yaml")
    parser.add_argument("--embed-dir", default=None, help="Override embedding bundle directory.")
    parser.add_argument("--subset-json", default=None, help="Path to a saved pilot subset JSON file.")
    parser.add_argument("--results-dir", default=None, help="Override benchmark results directory.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--blast-depth", type=int, default=50)
    parser.add_argument("--cosine-depth", type=int, default=50)
    parser.add_argument("--fusion-alphas", default="0.7,0.8,0.9")
    parser.add_argument("--rerank-depths", default="20,50")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    set_global_seed(args.seed)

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
    hybrid_dir = ensure_dir(results_dir / "hybrid_benchmark")
    predictions_dir = ensure_dir(hybrid_dir / "predictions")

    emb_cfg = cfg.get("embeddings", {})
    embed_dir = (
        Path(args.embed_dir)
        if args.embed_dir
        else (PROJECT_ROOT / cfg["output_dir"] / emb_cfg.get("subdir", "embeddings/esm2_mean") / subset_json.stem)
    )
    if not embed_dir.is_absolute():
        embed_dir = PROJECT_ROOT / embed_dir

    source_embeddings, target_embeddings, source_ids, target_ids = load_embedding_bundle(embed_dir, source_key, target_key)
    relevance = build_relevance_table(processed_dir, subset)
    query_universe = build_query_universe(relevance, source_ids, target_ids)
    term_sets = load_go_term_sets(processed_dir)

    source_index_lookup = {accession: idx for idx, accession in enumerate(source_ids)}
    target_index_lookup = {accession: idx for idx, accession in enumerate(target_ids)}
    query_indices = np.array([source_index_lookup[query_id] for query_id in query_universe], dtype=np.int32)
    similarity_eval = l2_normalize(source_embeddings)[query_indices] @ l2_normalize(target_embeddings).T

    blast_output = results_dir / "blast_baseline" / "work" / "blastp_hits.tsv"
    if not blast_output.is_file():
        raise FileNotFoundError(f"Missing BLAST raw hit file: {blast_output}")

    fusion_alphas = parse_float_list(args.fusion_alphas)
    rerank_depths = parse_int_list(args.rerank_depths)
    blast_depth = int(args.blast_depth)
    cosine_depth = int(args.cosine_depth)

    blast_depth_predictions = parse_blast_tabular(blast_output, top_k=max(blast_depth, max(rerank_depths, default=blast_depth)))
    cosine_depth_predictions = build_top_k_from_similarity(
        similarity_eval=similarity_eval,
        query_ids=query_universe,
        target_ids=target_ids,
        top_k=cosine_depth,
    )

    summary_rows: list[dict[str, object]] = []
    count_tables: list[pd.DataFrame] = []

    for alpha in fusion_alphas:
        method_name = f"rank_fusion_alpha{str(alpha).replace('.', 'p')}"
        LOGGER.info("Evaluating %s", method_name)
        predictions = rank_fuse_predictions(
            blast_predictions_df=blast_depth_predictions.loc[blast_depth_predictions["rank"] <= blast_depth].copy(),
            cosine_predictions_df=cosine_depth_predictions.loc[cosine_depth_predictions["rank"] <= cosine_depth].copy(),
            query_universe=query_universe,
            alpha=float(alpha),
            blast_depth=blast_depth,
            cosine_depth=cosine_depth,
            out_top_k=args.top_k,
        )
        predictions.to_parquet(predictions_dir / f"{method_name}.parquet", index=False)
        predictions.to_csv(predictions_dir / f"{method_name}.csv", index=False)
        metrics = evaluate_predictions(
            predictions_df=predictions,
            relevance_df=relevance,
            query_universe=query_universe,
            term_sets=term_sets,
            source_species_key=source_key,
            target_species_key=target_key,
        )
        summary_rows.append(
            metrics_to_summary_row(
                method_name=method_name,
                metrics=metrics,
                extra_columns={
                    "method_group": "hybrid_rank_fusion",
                    "alpha": float(alpha),
                    "blast_depth": blast_depth,
                    "cosine_depth": cosine_depth,
                },
            )
        )
        count_tables.append(
            build_prediction_count_table(
                predictions_df=predictions,
                query_universe=query_universe,
                method_name=method_name,
                extra_columns={
                    "method_group": "hybrid_rank_fusion",
                    "alpha": float(alpha),
                },
            )
        )

    for top_n in rerank_depths:
        method_name = f"blast_top{top_n}_rerank_cosine"
        LOGGER.info("Evaluating %s", method_name)
        predictions = blast_rerank_with_cosine(
            blast_predictions_df=blast_depth_predictions,
            similarity_eval=similarity_eval,
            query_ids=query_universe,
            target_index_lookup=target_index_lookup,
            top_n=int(top_n),
            out_top_k=args.top_k,
        )
        predictions.to_parquet(predictions_dir / f"{method_name}.parquet", index=False)
        predictions.to_csv(predictions_dir / f"{method_name}.csv", index=False)
        metrics = evaluate_predictions(
            predictions_df=predictions,
            relevance_df=relevance,
            query_universe=query_universe,
            term_sets=term_sets,
            source_species_key=source_key,
            target_species_key=target_key,
        )
        summary_rows.append(
            metrics_to_summary_row(
                method_name=method_name,
                metrics=metrics,
                extra_columns={
                    "method_group": "hybrid_blast_rerank",
                    "rerank_top_n": int(top_n),
                    "blast_depth": blast_depth,
                },
            )
        )
        count_tables.append(
            build_prediction_count_table(
                predictions_df=predictions,
                query_universe=query_universe,
                method_name=method_name,
                extra_columns={
                    "method_group": "hybrid_blast_rerank",
                    "rerank_top_n": int(top_n),
                },
            )
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(["method_group", "method"]).reset_index(drop=True)
    counts_df = pd.concat(count_tables, ignore_index=True)
    summary_df.to_csv(hybrid_dir / "metrics_summary.csv", index=False)
    summary_df.to_parquet(hybrid_dir / "metrics_summary.parquet", index=False)
    counts_df.to_csv(hybrid_dir / "prediction_counts.csv", index=False)
    counts_df.to_parquet(hybrid_dir / "prediction_counts.parquet", index=False)

    with (hybrid_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "pair_name": cfg["pair_name"],
                "results_dir": str(results_dir.relative_to(PROJECT_ROOT)),
                "embed_dir": str(embed_dir.relative_to(PROJECT_ROOT)),
                "subset_json": str(subset_json.relative_to(PROJECT_ROOT)),
                "blast_output": str(blast_output.relative_to(PROJECT_ROOT)),
                "n_queries": len(query_universe),
                "n_targets": len(target_ids),
                "top_k": args.top_k,
                "blast_depth": blast_depth,
                "cosine_depth": cosine_depth,
                "fusion_alphas": fusion_alphas,
                "rerank_depths": rerank_depths,
                "results": summary_rows,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            handle,
            indent=2,
        )

    LOGGER.info("Wrote hybrid benchmark outputs to %s", hybrid_dir)


if __name__ == "__main__":
    main()
