from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_pair_config
from src.utils.io import ensure_dir
from src.utils.logging import configure_logging
import logging


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate comparison tables and plots for the pilot benchmark.")
    parser.add_argument("--pair-name", default="human_yeast")
    parser.add_argument("--species-config", default="configs/species_pairs.yaml")
    parser.add_argument("--experiment-config", default="configs/experiment.yaml")
    parser.add_argument("--results-dir", default=None, help="Override benchmark results directory.")
    return parser.parse_args()


def load_cosine_metrics(results_dir: Path) -> pd.DataFrame:
    with (results_dir / "metrics.json").open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    cosine = payload["cosine_similarity"]
    return pd.DataFrame(
        [
            {
                "method": "cosine",
                "method_group": "cosine",
                "recall@1": cosine["recall_at_1"],
                "recall@5": cosine["recall_at_5"],
                "recall@10": cosine["recall_at_10"],
                "mrr": cosine["mrr"],
                "jaccard@1": cosine.get("mean_go_jaccard_at_1", 0.0),
                "jaccard@5": cosine.get("mean_go_jaccard_at_5", 0.0),
                "jaccard@10": cosine.get("mean_go_jaccard_at_10", 0.0),
                "query_coverage": 1.0,
                "mean_predictions_per_query": float(payload["top_k"]),
                "median_predictions_per_query": float(payload["top_k"]),
            }
        ]
    )


def load_reciprocal_metrics(results_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(results_dir / "reciprocal_sweep" / "reciprocal_sweep_metrics.csv")
    df["method_group"] = "reciprocal"
    return df


def load_blast_metrics(results_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(results_dir / "blast_baseline" / "metrics_summary.csv")
    df["method_group"] = "blastp"
    return df


def save_tables(analysis_dir: Path, coverage_df: pd.DataFrame, method_df: pd.DataFrame) -> None:
    coverage_df.to_csv(analysis_dir / "coverage_comparison.csv", index=False)
    coverage_df.to_parquet(analysis_dir / "coverage_comparison.parquet", index=False)
    method_df.to_csv(analysis_dir / "method_comparison.csv", index=False)
    method_df.to_parquet(analysis_dir / "method_comparison.parquet", index=False)


def plot_recall_and_mrr(method_df: pd.DataFrame, output_path: Path) -> None:
    plot_df = method_df.copy()
    plot_df["display_name"] = plot_df["method"]
    x = range(len(plot_df))
    width = 0.18

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar([i - 1.5 * width for i in x], plot_df["recall@1"], width=width, label="Recall@1")
    ax.bar([i - 0.5 * width for i in x], plot_df["recall@5"], width=width, label="Recall@5")
    ax.bar([i + 0.5 * width for i in x], plot_df["recall@10"], width=width, label="Recall@10")
    ax.bar([i + 1.5 * width for i in x], plot_df["mrr"], width=width, label="MRR")
    ax.set_xticks(list(x))
    ax.set_xticklabels(plot_df["display_name"], rotation=60, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Pilot benchmark retrieval comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_go_jaccard(method_df: pd.DataFrame, output_path: Path) -> None:
    plot_df = method_df.copy()
    x = range(len(plot_df))
    width = 0.24

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar([i - width for i in x], plot_df["jaccard@1"], width=width, label="GO Jaccard@1")
    ax.bar(list(x), plot_df["jaccard@5"], width=width, label="GO Jaccard@5")
    ax.bar([i + width for i in x], plot_df["jaccard@10"], width=width, label="GO Jaccard@10")
    ax.set_xticks(list(x))
    ax.set_xticklabels(plot_df["method"], rotation=60, ha="right")
    ax.set_ylim(bottom=0.0)
    ax.set_ylabel("Mean GO Jaccard")
    ax.set_title("Pilot benchmark GO similarity comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    configure_logging()

    cfg = load_pair_config(args.species_config, args.experiment_config, args.pair_name)
    results_dir = (
        Path(args.results_dir)
        if args.results_dir
        else (PROJECT_ROOT / cfg["output_dir"] / "benchmark_results" / "pilot_500_2000")
    )
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir
    analysis_dir = ensure_dir(results_dir / "analysis")

    cosine_df = load_cosine_metrics(results_dir)
    reciprocal_df = load_reciprocal_metrics(results_dir)
    blast_df = load_blast_metrics(results_dir)

    method_df = pd.concat([cosine_df, reciprocal_df, blast_df], ignore_index=True, sort=False)
    coverage_df = method_df[
        ["method", "method_group", "query_coverage", "mean_predictions_per_query", "median_predictions_per_query"]
    ].sort_values(["method_group", "method"])

    method_df = method_df.sort_values(["method_group", "method"]).reset_index(drop=True)
    save_tables(analysis_dir, coverage_df, method_df)
    plot_recall_and_mrr(method_df, analysis_dir / "recall_mrr_comparison.png")
    plot_go_jaccard(method_df, analysis_dir / "go_jaccard_comparison.png")

    LOGGER.info("Wrote analysis outputs to %s", analysis_dir)


if __name__ == "__main__":
    main()
