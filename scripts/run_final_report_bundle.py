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

from src.utils.io import ensure_dir
from src.utils.logging import configure_logging
import logging


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Assemble final report-ready tables and plots.")
    parser.add_argument("--cross-pair-dir", default="data/processed/cross_pair_analysis")
    parser.add_argument("--failure-review-dir", default="data/processed/failure_review")
    parser.add_argument("--runtime-csv", default=None, help="Optional measured runtime CSV to include.")
    parser.add_argument("--output-dir", default="data/processed/final_report_bundle")
    return parser.parse_args()


def save_table(df: pd.DataFrame, output_prefix: Path) -> None:
    df.to_csv(output_prefix.with_suffix(".csv"), index=False)
    df.to_parquet(output_prefix.with_suffix(".parquet"), index=False)


def plot_grouped_metric(method_df: pd.DataFrame, metric_column: str, output_path: Path, title: str) -> None:
    plot_df = method_df.copy()
    pairs = plot_df["pair_name"].drop_duplicates().tolist()
    methods = plot_df["method"].drop_duplicates().tolist()
    x = range(len(pairs))
    width = 0.8 / max(len(methods), 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    for method_idx, method_name in enumerate(methods):
        method_slice = (
            plot_df.loc[plot_df["method"] == method_name]
            .set_index("pair_name")
            .reindex(pairs)
        )
        offsets = [value - 0.4 + (method_idx + 0.5) * width for value in x]
        ax.bar(offsets, method_slice[metric_column].to_numpy(), width=width, label=method_name)

    ax.set_xticks(list(x))
    ax.set_xticklabels(pairs)
    ax.set_ylabel(metric_column)
    ax.set_title(title)
    ax.set_ylim(bottom=0.0)
    if metric_column in {"recall@1", "recall@5", "recall@10", "mrr"}:
        ax.set_ylim(top=1.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    configure_logging()

    cross_pair_dir = Path(args.cross_pair_dir)
    if not cross_pair_dir.is_absolute():
        cross_pair_dir = PROJECT_ROOT / cross_pair_dir
    failure_review_dir = Path(args.failure_review_dir)
    if not failure_review_dir.is_absolute():
        failure_review_dir = PROJECT_ROOT / failure_review_dir
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir = ensure_dir(output_dir)

    method_df = pd.read_csv(cross_pair_dir / "cross_pair_method_summary.csv")
    pair_df = pd.read_csv(cross_pair_dir / "cross_pair_pair_summary.csv")
    failure_summary_path = failure_review_dir / "manual_failure_review_summary.csv"
    failure_summary_df = pd.read_csv(failure_summary_path) if failure_summary_path.is_file() else pd.DataFrame()

    hybrid_delta_rows: list[dict[str, object]] = []
    for row in pair_df.itertuples(index=False):
        if pd.isna(row.best_hybrid_r10):
            continue
        hybrid_delta_rows.append(
            {
                "pair_name": row.pair_name,
                "hybrid_minus_blast_recall10": float(row.best_hybrid_r10) - float(row.blast_r10),
                "hybrid_minus_cosine_recall10": float(row.best_hybrid_r10) - float(row.cosine_r10),
                "hybrid_minus_blast_jaccard10": float(row.best_hybrid_jaccard10) - float(row.blast_jaccard10),
                "hybrid_minus_cosine_jaccard10": float(row.best_hybrid_jaccard10) - float(row.cosine_jaccard10),
            }
        )
    hybrid_delta_df = pd.DataFrame(hybrid_delta_rows)

    save_table(method_df, output_dir / "main_method_table")
    save_table(pair_df, output_dir / "pair_summary_table")
    save_table(hybrid_delta_df, output_dir / "hybrid_gain_table")
    if not failure_summary_df.empty:
        save_table(failure_summary_df, output_dir / "failure_mode_table")

    runtime_summary_df = pd.DataFrame()
    if args.runtime_csv:
        runtime_csv = Path(args.runtime_csv)
        if not runtime_csv.is_absolute():
            runtime_csv = PROJECT_ROOT / runtime_csv
        runtime_summary_df = pd.read_csv(runtime_csv)
        save_table(runtime_summary_df, output_dir / "runtime_summary")

    plot_grouped_metric(
        method_df=method_df.loc[method_df["method"].isin(["blastp", "cosine", "reciprocal_best", "hybrid_best"])].copy(),
        metric_column="recall@10",
        output_path=output_dir / "report_recall10_comparison.png",
        title="Recall@10 comparison across pairs",
    )
    plot_grouped_metric(
        method_df=method_df.loc[method_df["method"].isin(["blastp", "cosine", "reciprocal_best", "hybrid_best"])].copy(),
        metric_column="jaccard@10",
        output_path=output_dir / "report_jaccard10_comparison.png",
        title="GO Jaccard@10 comparison across pairs",
    )
    if method_df["go_resnik@10"].notna().any():
        plot_grouped_metric(
            method_df=method_df.loc[method_df["method"].isin(["blastp", "cosine", "hybrid_best"])].copy(),
            metric_column="go_resnik@10",
            output_path=output_dir / "report_go_resnik10_comparison.png",
            title="GO Resnik@10 comparison across pairs",
        )

    with (output_dir / "final_report_bundle_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "cross_pair_dir": str(cross_pair_dir.relative_to(PROJECT_ROOT)),
                "failure_review_dir": str(failure_review_dir.relative_to(PROJECT_ROOT)),
                "runtime_included": bool(args.runtime_csv),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            handle,
            indent=2,
        )

    LOGGER.info("Wrote final report bundle to %s", output_dir)


if __name__ == "__main__":
    main()
