from __future__ import annotations

from pathlib import Path

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_table(df: pd.DataFrame, path: str | Path) -> None:
    output_path = Path(path)
    ensure_dir(output_path.parent)
    df.to_parquet(output_path, index=False)
