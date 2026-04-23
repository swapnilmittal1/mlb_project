from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {path}")
    return data


def load_pair_config(
    species_pairs_path: str | Path,
    experiment_path: str | Path,
    pair_name: str,
) -> dict[str, Any]:
    species_pairs = load_yaml(species_pairs_path)
    experiment = load_yaml(experiment_path)

    try:
        pair_cfg = species_pairs["species_pairs"][pair_name]
    except KeyError as exc:
        raise KeyError(f"Unknown species pair: {pair_name}") from exc

    defaults = experiment.get("defaults", {})
    merged = {
        "pair_name": pair_name,
        **defaults,
        **pair_cfg,
    }
    return merged
