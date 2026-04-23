from __future__ import annotations

import pandas as pd


def filter_proteins(
    proteins_df: pd.DataFrame,
    min_sequence_length: int = 30,
    exclude_fragments: bool = True,
) -> pd.DataFrame:
    filtered = proteins_df.loc[proteins_df["sequence_length"] >= min_sequence_length].copy()
    if exclude_fragments and "is_fragment" in filtered.columns:
        filtered = filtered.loc[~filtered["is_fragment"]].copy()
    return filtered.reset_index(drop=True)


def attach_go_counts(proteins_df: pd.DataFrame, go_summary_df: pd.DataFrame) -> pd.DataFrame:
    merged = proteins_df.merge(
        go_summary_df,
        on=["species_key", "uniprot_accession"],
        how="left",
    )
    count_columns = ["go_terms", "go_terms_mf", "go_terms_bp", "go_terms_cc"]
    for column in count_columns:
        if column in merged.columns:
            merged[column] = merged[column].fillna(0).astype(int)
    return merged


def build_ortholog_pairs(
    mapped_oma_pairs_df: pd.DataFrame,
    source_proteins_df: pd.DataFrame,
    target_proteins_df: pd.DataFrame,
) -> pd.DataFrame:
    source_meta = source_proteins_df.add_prefix("source_")
    target_meta = target_proteins_df.add_prefix("target_")

    pairs = mapped_oma_pairs_df.loc[
        mapped_oma_pairs_df["source_mapping_status"].eq("mapped")
        & mapped_oma_pairs_df["target_mapping_status"].eq("mapped")
    ].copy()

    pairs = pairs.merge(
        source_meta,
        left_on="source_uniprot_accession",
        right_on="source_uniprot_accession",
        how="inner",
    ).merge(
        target_meta,
        left_on="target_uniprot_accession",
        right_on="target_uniprot_accession",
        how="inner",
    )

    pairs = pairs.rename(
        columns={
            "OMAid_1": "source_oma_id",
            "OMAid_2": "target_oma_id",
            "RelType": "relation_type",
            "OmaGroup": "oma_group",
        }
    )

    selected_columns = [
        "source_oma_id",
        "target_oma_id",
        "source_uniprot_accession",
        "target_uniprot_accession",
        "relation_type",
        "oma_group",
        "source_gene_name",
        "target_gene_name",
        "source_protein_name",
        "target_protein_name",
        "source_sequence_length",
        "target_sequence_length",
        "source_go_terms",
        "target_go_terms",
    ]
    selected_columns = [column for column in selected_columns if column in pairs.columns]
    return pairs[selected_columns].drop_duplicates().reset_index(drop=True)


def build_eval_queries(
    ortholog_pairs_df: pd.DataFrame,
    query_column: str,
    target_column: str,
) -> pd.DataFrame:
    query_df = (
        ortholog_pairs_df.groupby(query_column, dropna=False)
        .agg(num_relevant_targets=(target_column, "nunique"))
        .reset_index()
    )
    return query_df
