from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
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
    parser = argparse.ArgumentParser(description="Plot coverage versus performance tradeoffs.")
    parser.add_argument("--pair-name", default="human_yeast")
    parser.add_argument("--species-config", default="configs/species_pairs.yaml")
    parser.add_argument("--experiment-config", default="configs/experiment.yaml")
    parser.add_argument("--results-dir", default=None, help="Override benchmark results directory.")
    return parser.parse_args()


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
    output_dir = ensure_dir(results_dir / "coverage_tradeoff_analysis")

    frames: list[pd.DataFrame] = []
    analysis_method_path = results_dir / "analysis" / "method_comparison.csv"
    if analysis_method_path.is_file():
        df = pd.read_csv(analysis_method_path)
        df["source"] = "analysis"
        frames.append(df)
    hybrid_path = results_dir / "hybrid_benchmark" / "metrics_summary.csv"
    if hybrid_path.is_file():
        df = pd.read_csv(hybrid_path)
        df["source"] = "hybrid"
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No method comparison inputs found under {results_dir}")

    metrics_df = pd.concat(frames, ignore_index=True, sort=False)
    metrics_df["recall@10"] = pd.to_numeric(metrics_df["recall@10"], errors="coerce")
    metrics_df["query_coverage"] = pd.to_numeric(metrics_df["query_coverage"], errors="coerce")
    metrics_df["mrr"] = pd.to_numeric(metrics_df["mrr"], errors="coerce")
    metrics_df = metrics_df.dropna(subset=["recall@10", "query_coverage"]).sort_values(["query_coverage", "recall@10", "method"])
    metrics_df.to_csv(output_dir / "coverage_tradeoff_table.csv", index=False)
    metrics_df.to_parquet(output_dir / "coverage_tradeoff_table.parquet", index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(metrics_df["query_coverage"], metrics_df["recall@10"], s=60)
    for _, row in metrics_df.iterrows():
        ax.annotate(str(row["method"]), (float(row["query_coverage"]), float(row["recall@10"])), fontsize=8)
    ax.set_xlabel("Query coverage")
    ax.set_ylabel("Recall@10")
    ax.set_title(f"Coverage vs Recall@10 ({cfg['pair_name']})")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "coverage_vs_recall10.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(metrics_df["query_coverage"], metrics_df["mrr"], s=60)
    for _, row in metrics_df.iterrows():
        ax.annotate(str(row["method"]), (float(row["query_coverage"]), float(row["mrr"])), fontsize=8)
    ax.set_xlabel("Query coverage")
    ax.set_ylabel("MRR")
    ax.set_title(f"Coverage vs MRR ({cfg['pair_name']})")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "coverage_vs_mrr.png", dpi=200)
    plt.close(fig)

    with (output_dir / "coverage_tradeoff_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "pair_name": cfg["pair_name"],
                "results_dir": str(results_dir.relative_to(PROJECT_ROOT)),
                "n_methods": int(len(metrics_df)),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            handle,
            indent=2,
        )

    LOGGER.info("Wrote coverage tradeoff outputs to %s", output_dir)


if __name__ == "__main__":
    main()
