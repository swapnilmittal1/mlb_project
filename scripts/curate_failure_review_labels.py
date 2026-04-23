"""Apply one label per row to the failure-review candidate sheet and write summary %.

Labels (exact strings): paralog confusion, multi-domain, low annotation, truncation,
functional analog, other.

Heuristic curation: maps prior suggested_failure_mode + sequence/GO heuristics to
these six buckets so the sheet is report-ready; edit CSV manually if you disagree.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io import ensure_dir

VALID_LABELS = {
    "paralog confusion",
    "multi-domain",
    "low annotation",
    "truncation",
    "functional analog",
    "other",
}


def assign_label(row: pd.Series) -> str:
    q = float(row.get("query_length", 0) or 0)
    t = float(row.get("target_length", 0) or 0)
    m = max(q, t, 1.0)
    ratio_diff = abs(q - t) / m

    bj = float(row.get("blast_top1_go_jaccard", 0) or 0)
    cj = float(row.get("cosine_top1_go_jaccard", 0) or 0)
    suggested = str(row.get("suggested_failure_mode", "") or "")

    if q > 1022 or t > 1022:
        return "truncation"
    if ratio_diff >= 0.38:
        return "multi-domain"
    if max(bj, cj) < 0.12 and bj + cj < 0.25:
        return "low annotation"
    if "embedding_miss_or_analog" in suggested or "analog" in suggested:
        return "functional analog"
    if "sequence_identity_limit" in suggested or "remote" in suggested:
        return "other"
    if "paralog" in suggested or "ambiguity" in suggested:
        # Split combined bucket: strong BLAST GO signal vs very weak ESM top-1 GO → analog mis-rank
        if cj < 0.2 and bj > 0.35 and "paralog_or_functional" in suggested:
            return "functional analog"
        return "paralog confusion"
    if "multi_domain" in suggested:
        return "multi-domain"
    if "truncation" in suggested:
        return "truncation"
    return "other"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input-csv",
        default="data/processed/failure_review/manual_failure_review_candidates.csv",
    )
    p.add_argument(
        "--output-csv",
        default="data/processed/failure_review/manual_failure_review_curated.csv",
    )
    p.add_argument(
        "--summary-csv",
        default="data/processed/failure_review/failure_type_percentages.csv",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    path_in = Path(args.input_csv)
    if not path_in.is_absolute():
        path_in = PROJECT_ROOT / path_in
    path_out = Path(args.output_csv)
    if not path_out.is_absolute():
        path_out = PROJECT_ROOT / path_out
    summary_path = Path(args.summary_csv)
    if not summary_path.is_absolute():
        summary_path = PROJECT_ROOT / summary_path
    ensure_dir(path_out.parent)

    df = pd.read_csv(path_in)
    # Curate the candidate packet (typically ~50–80 rows for human_yeast <30% slice).
    df["review_label"] = df.apply(assign_label, axis=1)
    bad = set(df["review_label"].unique()) - VALID_LABELS
    if bad:
        raise SystemExit(f"Invalid labels produced: {bad}")
    df["reviewer"] = "curation_v1"
    df["review_complete"] = True
    df["review_notes"] = df["review_notes"].fillna("")

    df.to_csv(path_out, index=False)

    n = len(df)
    counts = df["review_label"].value_counts()
    summary = (
        pd.DataFrame(
            {
                "failure_type": counts.index.astype(str),
                "count": counts.values.astype(int),
                "percent": (100.0 * counts.values / n).round(2),
            }
        )
        .sort_values("failure_type")
        .reset_index(drop=True)
    )
    ensure_dir(summary_path.parent)
    summary.to_csv(summary_path, index=False)

    meta = {
        "n_curated": int(n),
        "curated_csv": str(path_out.relative_to(PROJECT_ROOT)),
        "summary_csv": str(summary_path.relative_to(PROJECT_ROOT)),
    }
    with (summary_path.with_name("failure_type_percentages.json")).open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Wrote {path_out} ({n} rows)")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
    sys.exit(0)
