from __future__ import annotations

from pathlib import Path

import pandas as pd


GAF_COLUMNS = [
    "db",
    "db_object_id",
    "db_object_symbol",
    "qualifier",
    "go_id",
    "db_reference",
    "evidence_code",
    "with_or_from",
    "aspect",
    "db_object_name",
    "db_object_synonym",
    "db_object_type",
    "taxon",
    "annotation_date",
    "assigned_by",
    "annotation_extension",
    "gene_product_form_id",
]


def parse_goa_gaf(
    path: str | Path,
    species_key: str,
    exclude_not_qualifier: bool = True,
    evidence_exclude: list[str] | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep="\t",
        comment="!",
        header=None,
        names=GAF_COLUMNS,
        dtype=str,
        keep_default_na=False,
    )

    if df.empty:
        raise ValueError(f"No GOA rows parsed from {path}")

    df["species_key"] = species_key
    df["uniprot_accession"] = df["db_object_id"]
    df["has_not_qualifier"] = df["qualifier"].str.contains("NOT", na=False)
    df["taxon_id"] = (
        df["taxon"]
        .str.split("|")
        .str[0]
        .str.replace("taxon:", "", regex=False)
        .pipe(pd.to_numeric, errors="coerce")
        .astype("Int64")
    )

    if exclude_not_qualifier:
        df = df.loc[~df["has_not_qualifier"]].copy()

    if evidence_exclude:
        df = df.loc[~df["evidence_code"].isin(evidence_exclude)].copy()

    selected_columns = [
        "species_key",
        "uniprot_accession",
        "db_object_symbol",
        "qualifier",
        "go_id",
        "evidence_code",
        "aspect",
        "taxon_id",
        "annotation_date",
        "assigned_by",
        "db_object_name",
    ]
    df = df[selected_columns].drop_duplicates().reset_index(drop=True)
    return df


def build_go_summary(go_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        go_df.groupby(["species_key", "uniprot_accession"], dropna=False)
        .agg(
            go_terms=("go_id", "nunique"),
            go_terms_mf=("go_id", lambda values: values[go_df.loc[values.index, "aspect"] == "F"].nunique()),
            go_terms_bp=("go_id", lambda values: values[go_df.loc[values.index, "aspect"] == "P"].nunique()),
            go_terms_cc=("go_id", lambda values: values[go_df.loc[values.index, "aspect"] == "C"].nunique()),
        )
        .reset_index()
    )
    return summary
