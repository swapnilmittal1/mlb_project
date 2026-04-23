from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.analysis.sequence_identity import select_best_reciprocal_variant


def best_reciprocal_prediction_path(results_dir: str | Path) -> tuple[str, Path] | None:
    root = Path(results_dir)
    metrics_path = root / "reciprocal_sweep" / "reciprocal_sweep_metrics.csv"
    if not metrics_path.is_file():
        return None
    reciprocal_metrics_df = pd.read_csv(metrics_path)
    best = select_best_reciprocal_variant(reciprocal_metrics_df)
    return "reciprocal", root / "reciprocal_sweep" / f"{best['method']}_predictions.parquet"


def load_available_prediction_paths(results_dir: str | Path) -> dict[str, Path]:
    root = Path(results_dir)
    paths: dict[str, Path] = {}
    cosine_path = root / "forward_top_10.parquet"
    if cosine_path.is_file():
        paths["cosine"] = cosine_path

    blast_path = root / "blast_baseline" / "forward_top_10.parquet"
    if blast_path.is_file():
        paths["blastp"] = blast_path

    reciprocal_info = best_reciprocal_prediction_path(root)
    if reciprocal_info is not None and reciprocal_info[1].is_file():
        paths[reciprocal_info[0]] = reciprocal_info[1]

    hybrid_predictions_dir = root / "hybrid_benchmark" / "predictions"
    if hybrid_predictions_dir.is_dir():
        for prediction_path in sorted(hybrid_predictions_dir.glob("*.parquet")):
            paths[prediction_path.stem] = prediction_path
    return paths


def load_available_predictions(results_dir: str | Path) -> dict[str, pd.DataFrame]:
    return {
        method_name: pd.read_parquet(prediction_path)
        for method_name, prediction_path in load_available_prediction_paths(results_dir).items()
    }
