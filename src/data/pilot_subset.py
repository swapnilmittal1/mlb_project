from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.utils.io import ensure_dir


@dataclass(frozen=True)
class PilotSubsetConfig:
    max_source_proteins: int = 1000
    max_target_proteins: int = 3000
    max_sequence_length: int | None = 1200
    seed: int = 42


@dataclass(frozen=True)
class PilotSubset:
    pair_name: str
    source_species_key: str
    target_species_key: str
    source_accessions: list[str]
    target_accessions: list[str]
    config: PilotSubsetConfig
    stats: dict[str, int]


def _filter_proteins_for_subset(
    proteins_df: pd.DataFrame,
    species_key: str,
    max_sequence_length: int | None,
) -> pd.DataFrame:
    filtered = proteins_df.loc[proteins_df["species_key"].eq(species_key)].copy()
    if max_sequence_length is not None:
        filtered = filtered.loc[filtered["sequence_length"] <= max_sequence_length].copy()
    return filtered


def _annotated_accessions(go_summary_df: pd.DataFrame, species_key: str) -> set[str]:
    annotated = go_summary_df.loc[
        go_summary_df["species_key"].eq(species_key) & go_summary_df["go_terms"].fillna(0).gt(0),
        "uniprot_accession",
    ]
    return set(annotated.astype(str).tolist())


def _sort_by_moderate_length(
    proteins_df: pd.DataFrame,
    accession_column: str = "uniprot_accession",
) -> pd.DataFrame:
    if proteins_df.empty:
        return proteins_df.copy()

    median_length = float(proteins_df["sequence_length"].median())
    ranked = proteins_df.assign(length_distance=(proteins_df["sequence_length"] - median_length).abs())
    ranked = ranked.sort_values(
        by=["length_distance", "sequence_length", accession_column],
        ascending=[True, True, True],
    )
    return ranked.reset_index(drop=True)


def build_pilot_subset(
    proteins_df: pd.DataFrame,
    ortholog_pairs_df: pd.DataFrame,
    go_summary_df: pd.DataFrame,
    pair_name: str,
    source_species_key: str,
    target_species_key: str,
    config: PilotSubsetConfig,
) -> PilotSubset:
    source_proteins = _filter_proteins_for_subset(
        proteins_df,
        species_key=source_species_key,
        max_sequence_length=config.max_sequence_length,
    )
    target_proteins = _filter_proteins_for_subset(
        proteins_df,
        species_key=target_species_key,
        max_sequence_length=config.max_sequence_length,
    )

    source_accessions_available = set(source_proteins["uniprot_accession"].astype(str).tolist())
    target_accessions_available = set(target_proteins["uniprot_accession"].astype(str).tolist())
    source_annotated = _annotated_accessions(go_summary_df, source_species_key)
    target_annotated = _annotated_accessions(go_summary_df, target_species_key)

    orthologs = ortholog_pairs_df.loc[
        ortholog_pairs_df["source_uniprot_accession"].astype(str).isin(source_accessions_available)
        & ortholog_pairs_df["target_uniprot_accession"].astype(str).isin(target_accessions_available)
    ].copy()
    orthologs = orthologs.loc[
        orthologs["source_uniprot_accession"].astype(str).isin(source_annotated)
        & orthologs["target_uniprot_accession"].astype(str).isin(target_annotated)
    ].copy()

    source_candidates = source_proteins.loc[
        source_proteins["uniprot_accession"].astype(str).isin(
            orthologs["source_uniprot_accession"].astype(str)
        )
    ].copy()
    source_candidates = _sort_by_moderate_length(source_candidates)
    source_accessions = source_candidates["uniprot_accession"].astype(str).head(
        config.max_source_proteins
    ).tolist()

    selected_orthologs = orthologs.loc[
        orthologs["source_uniprot_accession"].astype(str).isin(source_accessions)
    ].copy()
    target_positive_accessions = sorted(
        set(selected_orthologs["target_uniprot_accession"].astype(str).tolist())
    )

    target_candidates = target_proteins.loc[
        target_proteins["uniprot_accession"].astype(str).isin(target_annotated)
    ].copy()
    target_candidates = _sort_by_moderate_length(target_candidates)

    extras_budget = max(config.max_target_proteins - len(target_positive_accessions), 0)
    target_extra_candidates = target_candidates.loc[
        ~target_candidates["uniprot_accession"].astype(str).isin(target_positive_accessions)
    ].copy()

    rng = np.random.default_rng(config.seed)
    if extras_budget > 0 and not target_extra_candidates.empty:
        candidate_indices = np.arange(len(target_extra_candidates))
        chosen_indices = rng.choice(
            candidate_indices,
            size=min(extras_budget, len(candidate_indices)),
            replace=False,
        )
        target_extras = target_extra_candidates.iloc[np.sort(chosen_indices)]["uniprot_accession"].astype(str).tolist()
    else:
        target_extras = []

    target_accessions = target_positive_accessions + target_extras

    stats = {
        "source_candidates_with_go_and_ortholog": int(source_candidates["uniprot_accession"].nunique()),
        "selected_source_proteins": len(source_accessions),
        "selected_target_positive_proteins": len(target_positive_accessions),
        "selected_target_extra_proteins": len(target_extras),
        "selected_target_proteins_total": len(target_accessions),
        "ortholog_pairs_in_subset": int(
            selected_orthologs[
                selected_orthologs["target_uniprot_accession"].astype(str).isin(target_accessions)
            ].shape[0]
        ),
    }

    return PilotSubset(
        pair_name=pair_name,
        source_species_key=source_species_key,
        target_species_key=target_species_key,
        source_accessions=source_accessions,
        target_accessions=target_accessions,
        config=config,
        stats=stats,
    )


def write_pilot_subset(subset: PilotSubset, output_path: str | Path) -> None:
    output_file = Path(output_path)
    ensure_dir(output_file.parent)
    payload = {
        "pair_name": subset.pair_name,
        "source_species_key": subset.source_species_key,
        "target_species_key": subset.target_species_key,
        "source_accessions": subset.source_accessions,
        "target_accessions": subset.target_accessions,
        "config": asdict(subset.config),
        "stats": subset.stats,
    }
    with output_file.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_pilot_subset(path: str | Path) -> PilotSubset:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    return PilotSubset(
        pair_name=str(payload["pair_name"]),
        source_species_key=str(payload["source_species_key"]),
        target_species_key=str(payload["target_species_key"]),
        source_accessions=list(map(str, payload["source_accessions"])),
        target_accessions=list(map(str, payload["target_accessions"])),
        config=PilotSubsetConfig(**payload["config"]),
        stats={str(key): int(value) for key, value in payload["stats"].items()},
    )
