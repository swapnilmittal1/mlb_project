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

from src.analysis.sequence_identity import select_best_reciprocal_variant
from src.utils.config import load_pair_config
from src.utils.io import ensure_dir
from src.utils.logging import configure_logging
import logging


LOGGER = logging.getLogger(__name__)


DISTANCE_PROXY = {
    "mouse": 1,
    "zebrafish": 2,
    "yeast": 3,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate benchmark results across species pairs.")
    parser.add_argument("--pair-names", default="human_yeast,human_mouse")
    parser.add_argument("--species-config", default="configs/species_pairs.yaml")
    parser.add_argument("--experiment-config", default="configs/experiment.yaml")
    parser.add_argument("--output-dir", default="data/processed/cross_pair_analysis")
    return parser.parse_args()


def save_table(df: pd.DataFrame, output_prefix: Path) -> None:
    df.to_csv(output_prefix.with_suffix(".csv"), index=False)
    df.to_parquet(output_prefix.with_suffix(".parquet"), index=False)


def choose_best_hybrid(hybrid_df: pd.DataFrame) -> pd.Series | None:
    if hybrid_df.empty:
        return None
    return hybrid_df.sort_values(
        ["recall@10", "mrr", "recall@5", "recall@1", "query_coverage", "method"],
        ascending=[False, False, False, False, False, True],
    ).iloc[0]


def plot_metric_vs_distance(method_df: pd.DataFrame, metric_column: str, output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for method_name in method_df["method"].drop_duplicates().tolist():
        sub = method_df.loc[method_df["method"] == method_name].sort_values("distance_proxy")
        ax.plot(sub["distance_proxy"], sub[metric_column], marker="o", label=method_name)
    ax.set_xticks(sorted(method_df["distance_proxy"].drop_duplicates().tolist()))
    ax.set_xlabel("Phylogenetic distance proxy")
    ax.set_ylabel(metric_column)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    configure_logging()

    pair_names = [piece.strip() for piece in args.pair_names.split(",") if piece.strip()]
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir = ensure_dir(output_dir)

    method_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []

    for pair_name in pair_names:
        cfg = load_pair_config(args.species_config, args.experiment_config, pair_name)
        target_key = str(cfg["target_species"]["key"])
        results_dir = PROJECT_ROOT / cfg["output_dir"] / "benchmark_results" / "pilot_500_2000"
        analysis_path = results_dir / "analysis" / "method_comparison.csv"
        if not analysis_path.is_file():
            LOGGER.warning("Skipping %s because method comparison is missing: %s", pair_name, analysis_path)
            continue

        analysis_df = pd.read_csv(analysis_path)
        hybrid_path = results_dir / "hybrid_benchmark" / "metrics_summary.csv"
        hybrid_df = pd.read_csv(hybrid_path) if hybrid_path.is_file() else pd.DataFrame()
        semantic_path = results_dir / "go_semantic_analysis" / "go_resnik_summary.csv"
        semantic_df = pd.read_csv(semantic_path) if semantic_path.is_file() else pd.DataFrame(columns=["method"])

        cosine_row = analysis_df.loc[analysis_df["method"] == "cosine"].iloc[0]
        blast_row = analysis_df.loc[analysis_df["method"] == "blastp"].iloc[0]
        reciprocal_metrics = pd.read_csv(results_dir / "reciprocal_sweep" / "reciprocal_sweep_metrics.csv")
        best_reciprocal = select_best_reciprocal_variant(reciprocal_metrics)
        reciprocal_row = analysis_df.loc[analysis_df["method"] == best_reciprocal["method"]].iloc[0]
        best_hybrid_row = choose_best_hybrid(hybrid_df)

        selected_rows = [
            ("cosine", cosine_row),
            ("blastp", blast_row),
            ("reciprocal_best", reciprocal_row),
        ]
        if best_hybrid_row is not None:
            selected_rows.append(("hybrid_best", best_hybrid_row))

        for label, row in selected_rows:
            method_name_for_semantic = row["method"] if "method" in row else label
            semantic_row = semantic_df.loc[semantic_df["method"] == method_name_for_semantic]
            semantic_r10 = float(semantic_row["go_resnik@10"].iloc[0]) if not semantic_row.empty else None
            method_rows.append(
                {
                    "pair_name": pair_name,
                    "target_species": target_key,
                    "distance_proxy": DISTANCE_PROXY.get(target_key, 99),
                    "method": label,
                    "source_method_name": row["method"],
                    "recall@1": row["recall@1"],
                    "recall@5": row["recall@5"],
                    "recall@10": row["recall@10"],
                    "mrr": row["mrr"],
                    "jaccard@10": row["jaccard@10"],
                    "query_coverage": row["query_coverage"],
                    "go_resnik@10": semantic_r10,
                }
            )

        pair_rows.append(
            {
                "pair_name": pair_name,
                "target_species": target_key,
                "distance_proxy": DISTANCE_PROXY.get(target_key, 99),
                "blast_r10": blast_row["recall@10"],
                "cosine_r10": cosine_row["recall@10"],
                "best_reciprocal_r10": reciprocal_row["recall@10"],
                "best_hybrid_r10": None if best_hybrid_row is None else best_hybrid_row["recall@10"],
                "blast_jaccard10": blast_row["jaccard@10"],
                "cosine_jaccard10": cosine_row["jaccard@10"],
                "best_hybrid_jaccard10": None if best_hybrid_row is None else best_hybrid_row["jaccard@10"],
            }
        )

    method_df = pd.DataFrame(method_rows).sort_values(["distance_proxy", "pair_name", "method"]).reset_index(drop=True)
    pair_df = pd.DataFrame(pair_rows).sort_values(["distance_proxy", "pair_name"]).reset_index(drop=True)
    save_table(method_df, output_dir / "cross_pair_method_summary")
    save_table(pair_df, output_dir / "cross_pair_pair_summary")

    plot_metric_vs_distance(
        method_df=method_df.loc[method_df["method"].isin(["blastp", "cosine", "hybrid_best"])].copy(),
        metric_column="recall@10",
        output_path=output_dir / "performance_vs_distance_recall10.png",
        title="Recall@10 vs phylogenetic distance proxy",
    )
    if method_df["go_resnik@10"].notna().any():
        plot_metric_vs_distance(
            method_df=method_df.loc[method_df["method"].isin(["blastp", "cosine", "hybrid_best"])].copy(),
            metric_column="go_resnik@10",
            output_path=output_dir / "performance_vs_distance_go_resnik10.png",
            title="GO Resnik@10 vs phylogenetic distance proxy",
        )

    with (output_dir / "cross_pair_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "pair_names": pair_names,
                "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            handle,
            indent=2,
        )

    LOGGER.info("Wrote cross-pair analysis outputs to %s", output_dir)


if __name__ == "__main__":
    main()
