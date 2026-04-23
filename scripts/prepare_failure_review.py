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

from src.utils.config import load_pair_config
from src.utils.io import ensure_dir
from src.utils.logging import configure_logging
import logging


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a manual failure review sheet from difficult cases.")
    parser.add_argument("--pair-names", default="human_yeast,human_mouse")
    parser.add_argument("--species-config", default="configs/species_pairs.yaml")
    parser.add_argument("--experiment-config", default="configs/experiment.yaml")
    parser.add_argument("--max-cases-per-group", type=int, default=25)
    parser.add_argument("--output-dir", default="data/processed/failure_review")
    return parser.parse_args()


def suggest_failure_mode(row: pd.Series) -> str:
    query_length = float(row.get("query_length", 0.0))
    target_length = float(row.get("target_length", 0.0))
    cosine_rank = row.get("cosine_rank_true_ortholog")
    blast_rank = row.get("blast_rank_true_ortholog")
    query_length_ratio = 0.0 if max(query_length, target_length) == 0 else abs(query_length - target_length) / max(query_length, target_length)

    if query_length > 1022 or target_length > 1022:
        return "truncation"
    if query_length_ratio >= 0.4:
        return "multi_domain_or_length_mismatch"
    if pd.notna(blast_rank) and pd.notna(cosine_rank) and float(blast_rank) == 1.0 and float(cosine_rank) > 5.0:
        return "embedding_miss_or_analog_confusion"
    if pd.notna(cosine_rank) and pd.notna(blast_rank) and float(cosine_rank) == 1.0 and float(blast_rank) > 5.0:
        return "sequence_identity_limit_or_remote_signal"
    return "paralog_or_functional_ambiguity"


def load_case_table(path: Path, pair_name: str, case_group: str) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        return df
    df["pair_name"] = pair_name
    df["case_group"] = case_group
    df["review_id"] = df["pair_name"].astype(str) + ":" + df["case_group"].astype(str) + ":" + df["query_uniprot_accession"].astype(str)
    df["suggested_failure_mode"] = df.apply(suggest_failure_mode, axis=1)
    df["review_label"] = ""
    df["review_notes"] = ""
    df["reviewer"] = ""
    df["review_complete"] = False
    return df


def main() -> None:
    args = parse_args()
    configure_logging()

    pair_names = [piece.strip() for piece in args.pair_names.split(",") if piece.strip()]
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir = ensure_dir(output_dir)

    case_frames: list[pd.DataFrame] = []
    for pair_name in pair_names:
        cfg = load_pair_config(args.species_config, args.experiment_config, pair_name)
        case_dir = PROJECT_ROOT / cfg["output_dir"] / "benchmark_results" / "pilot_500_2000" / "difficult_case_analysis"
        case_frames.extend(
            [
                load_case_table(case_dir / "difficult_cases_cosine_better.csv", pair_name, "cosine better"),
                load_case_table(case_dir / "difficult_cases_blast_better.csv", pair_name, "blast better"),
                load_case_table(case_dir / "difficult_cases_ties.csv", pair_name, "tie"),
            ]
        )

    all_cases = pd.concat([frame for frame in case_frames if not frame.empty], ignore_index=True)
    all_cases["priority_score"] = all_cases["go_jaccard_difference_cosine_minus_blast"].abs().fillna(0.0)
    selected = (
        all_cases.sort_values(["pair_name", "case_group", "priority_score"], ascending=[True, True, False])
        .groupby(["pair_name", "case_group"], group_keys=False)
        .head(args.max_cases_per_group)
        .reset_index(drop=True)
    )

    selected.to_csv(output_dir / "manual_failure_review_candidates.csv", index=False)
    selected.to_parquet(output_dir / "manual_failure_review_candidates.parquet", index=False)

    provisional_summary = (
        selected.groupby(["pair_name", "case_group", "suggested_failure_mode"])
        .size()
        .reset_index(name="case_count")
        .sort_values(["pair_name", "case_group", "case_count"], ascending=[True, True, False])
        .reset_index(drop=True)
    )
    provisional_summary.to_csv(output_dir / "manual_failure_review_provisional_summary.csv", index=False)
    provisional_summary.to_parquet(output_dir / "manual_failure_review_provisional_summary.parquet", index=False)

    with (output_dir / "manual_failure_review_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "pair_names": pair_names,
                "max_cases_per_group": args.max_cases_per_group,
                "n_candidates": int(len(selected)),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            handle,
            indent=2,
        )

    LOGGER.info("Wrote failure review candidate outputs to %s", output_dir)


if __name__ == "__main__":
    main()
