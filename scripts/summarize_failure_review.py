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

from src.utils.io import ensure_dir
from src.utils.logging import configure_logging
import logging


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize a manual failure review sheet.")
    parser.add_argument(
        "--review-csv",
        default="data/processed/failure_review/manual_failure_review_curated.csv",
        help="Use manual_failure_review_curated.csv after running curate_failure_review_labels.py (or a hand-labeled export).",
    )
    parser.add_argument("--output-dir", default="data/processed/failure_review")
    return parser.parse_args()


def resolved_label(row: pd.Series) -> str:
    review_label = str(row.get("review_label", "")).strip()
    if review_label:
        return review_label
    return str(row.get("suggested_failure_mode", "unlabeled")).strip() or "unlabeled"


def main() -> None:
    args = parse_args()
    configure_logging()

    review_csv = Path(args.review_csv)
    if not review_csv.is_absolute():
        review_csv = PROJECT_ROOT / review_csv
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir = ensure_dir(output_dir)

    review_df = pd.read_csv(review_csv)
    review_df["resolved_failure_mode"] = review_df.apply(resolved_label, axis=1)

    summary_df = (
        review_df.groupby(["pair_name", "case_group", "resolved_failure_mode"])
        .size()
        .reset_index(name="case_count")
        .sort_values(["pair_name", "case_group", "case_count"], ascending=[True, True, False])
        .reset_index(drop=True)
    )
    summary_df.to_csv(output_dir / "manual_failure_review_summary.csv", index=False)
    summary_df.to_parquet(output_dir / "manual_failure_review_summary.parquet", index=False)

    with (output_dir / "manual_failure_review_summary_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "review_csv": str(review_csv.relative_to(PROJECT_ROOT)),
                "n_reviewed_rows": int(len(review_df)),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            handle,
            indent=2,
        )

    LOGGER.info("Wrote failure review summary outputs to %s", output_dir)


if __name__ == "__main__":
    main()
