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
from src.retrieval.reciprocal_ranks import build_yeast_to_human_ranks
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


def build_reciprocal_predictions(
    similarity_eval: np.ndarray,
    eval_queries: list[str],
    query_index_lookup: dict[str, int],
    target_ids: list[str],
    query_norm_all: np.ndarray,
    target_norm_all: np.ndarray,
    forward_pool: int,
    reciprocal_k: int,
    out_top_k: int,
) -> pd.DataFrame:
    n_queries, n_targets = similarity_eval.shape
    pool = min(forward_pool, n_targets)
    partition = np.argpartition(-similarity_eval, kth=np.arange(pool), axis=1)[:, :pool]
    partition_scores = np.take_along_axis(similarity_eval, partition, axis=1)
    rerank_order = np.argsort(-partition_scores, axis=1)
    top_target_indices = np.take_along_axis(partition, rerank_order, axis=1)
    top_scores = np.take_along_axis(partition_scores, rerank_order, axis=1)

    unique_targets = set(int(x) for x in np.unique(top_target_indices).tolist())
    target_to_query_rank = build_yeast_to_human_ranks(unique_targets, target_norm_all, query_norm_all)

    rows: list[dict[str, object]] = []
    for query_row, query_id in enumerate(eval_queries):
        full_query_index = query_index_lookup[query_id]
        candidates: list[tuple[int, float]] = []
        for candidate_offset in range(pool):
            target_index = int(top_target_indices[query_row, candidate_offset])
            score = float(top_scores[query_row, candidate_offset])
            reciprocal_rank = int(target_to_query_rank[target_index][full_query_index])
            if reciprocal_rank <= reciprocal_k:
                candidates.append((target_index, score))
        candidates.sort(key=lambda item: -item[1])
        for rank, (target_index, score) in enumerate(candidates[:out_top_k], start=1):
            rows.append(
                {
                    "query_id": query_id,
                    "target_id": target_ids[target_index],
                    "rank": rank,
                    "score": score,
                }
            )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate reciprocal sweep on an existing pilot embedding bundle.")
    parser.add_argument("--pair-name", default="human_yeast")
    parser.add_argument("--species-config", default="configs/species_pairs.yaml")
    parser.add_argument("--experiment-config", default="configs/experiment.yaml")
    parser.add_argument("--embed-dir", required=True)
    parser.add_argument("--subset-json", default=None, help="Path to a saved pilot subset JSON file.")
    parser.add_argument("--results-dir", default=None, help="Override benchmark results directory.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    set_global_seed(args.seed)

    cfg = load_pair_config(args.species_config, args.experiment_config, args.pair_name)
    processed_dir = PROJECT_ROOT / cfg["output_dir"]
    subset_json = (
        Path(args.subset_json)
        if args.subset_json
        else (PROJECT_ROOT / cfg["output_dir"] / "subsets" / "pilot_500_2000.json")
    )
    if not subset_json.is_absolute():
        subset_json = PROJECT_ROOT / subset_json

    results_dir = (
        Path(args.results_dir)
        if args.results_dir
        else (PROJECT_ROOT / cfg["output_dir"] / "benchmark_results" / subset_json.stem)
    )
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir
    sweep_dir = ensure_dir(results_dir / "reciprocal_sweep")

    embed_dir = Path(args.embed_dir)
    if not embed_dir.is_absolute():
        embed_dir = PROJECT_ROOT / embed_dir

    source_key = str(cfg["source_species"]["key"])
    target_key = str(cfg["target_species"]["key"])
    subset = load_pilot_subset(subset_json)

    source_embeddings, target_embeddings, source_ids, target_ids = load_embedding_bundle(embed_dir, source_key, target_key)
    relevance = build_relevance_table(processed_dir, subset)
    query_universe = build_query_universe(relevance, source_ids, target_ids)
    term_sets = load_go_term_sets(processed_dir)

    source_index = {accession: idx for idx, accession in enumerate(source_ids)}
    source_query_indices = np.array([source_index[query_id] for query_id in query_universe], dtype=np.int32)

    source_norm = l2_normalize(source_embeddings)
    target_norm = l2_normalize(target_embeddings)
    similarity_eval = source_norm[source_query_indices] @ target_norm.T

    reciprocal_values = [1, 5, 10, 20, 50]
    forward_pools = [20, 50, 100, 200]

    summary_rows: list[dict[str, object]] = []
    count_tables: list[pd.DataFrame] = []

    for forward_pool in forward_pools:
        for reciprocal_k in reciprocal_values:
            method_name = f"reciprocal_k{reciprocal_k}_pool{forward_pool}"
            LOGGER.info("Evaluating %s", method_name)
            predictions = build_reciprocal_predictions(
                similarity_eval=similarity_eval,
                eval_queries=query_universe,
                query_index_lookup=source_index,
                target_ids=target_ids,
                query_norm_all=source_norm,
                target_norm_all=target_norm,
                forward_pool=forward_pool,
                reciprocal_k=reciprocal_k,
                out_top_k=args.top_k,
            )
            predictions.to_parquet(sweep_dir / f"{method_name}_predictions.parquet", index=False)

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
                        "reciprocal_k": reciprocal_k,
                        "forward_pool": forward_pool,
                    },
                )
            )
            count_tables.append(
                build_prediction_count_table(
                    predictions_df=predictions,
                    query_universe=query_universe,
                    method_name=method_name,
                    extra_columns={
                        "reciprocal_k": reciprocal_k,
                        "forward_pool": forward_pool,
                    },
                )
            )

    summary_df = pd.DataFrame(summary_rows).sort_values(["forward_pool", "reciprocal_k"]).reset_index(drop=True)
    counts_df = pd.concat(count_tables, ignore_index=True)

    summary_df.to_csv(sweep_dir / "reciprocal_sweep_metrics.csv", index=False)
    summary_df.to_parquet(sweep_dir / "reciprocal_sweep_metrics.parquet", index=False)
    counts_df.to_csv(sweep_dir / "reciprocal_sweep_prediction_counts.csv", index=False)
    counts_df.to_parquet(sweep_dir / "reciprocal_sweep_prediction_counts.parquet", index=False)

    with (sweep_dir / "reciprocal_sweep_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "pair_name": cfg["pair_name"],
                "embed_dir": str(embed_dir.relative_to(PROJECT_ROOT)),
                "subset_json": str(subset_json.relative_to(PROJECT_ROOT)),
                "n_queries": len(query_universe),
                "n_targets": len(target_ids),
                "top_k": args.top_k,
                "results": summary_rows,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            handle,
            indent=2,
        )

    LOGGER.info("Wrote reciprocal sweep outputs to %s", sweep_dir)


if __name__ == "__main__":
    main()
