from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.retrieval.go_jaccard import build_go_term_sets_by_species, go_jaccard


CASE_GROUP_ORDER = ["cosine better", "blast better", "tie"]


def load_top1_lookup(predictions_df: pd.DataFrame) -> pd.DataFrame:
    top1_df = predictions_df.loc[predictions_df["rank"] == 1].copy()
    return top1_df[["query_id", "target_id"]].rename(columns={"target_id": "top1_target_id"})


def build_protein_metadata_lookup(
    proteins_df: pd.DataFrame,
    species_key: str,
) -> pd.DataFrame:
    subset = proteins_df.loc[proteins_df["species_key"].astype(str) == str(species_key)].copy()
    subset["uniprot_accession"] = subset["uniprot_accession"].astype(str)
    columns = [
        "uniprot_accession",
        "protein_name",
        "gene_name",
        "entry_name",
        "sequence_length",
    ]
    return subset[columns].drop_duplicates(subset=["uniprot_accession"]).reset_index(drop=True)


def _rank_sort_value(value: Any) -> float:
    if pd.isna(value):
        return float("inf")
    return float(value)


def select_case_row_for_query(
    query_rows: pd.DataFrame,
    case_group: str,
    blast_best_rank: float | None,
    cosine_best_rank: float | None,
) -> pd.Series:
    work = query_rows.copy()
    work["blast_rank_sort"] = work["blastp_rank"].apply(_rank_sort_value)
    work["cosine_rank_sort"] = work["cosine_rank"].apply(_rank_sort_value)

    if case_group == "cosine better" and np.isfinite(cosine_best_rank):
        candidates = work.loc[work["cosine_rank_sort"] == float(cosine_best_rank)].copy()
        if not candidates.empty:
            return candidates.sort_values(
                ["cosine_rank_sort", "blast_rank_sort", "sequence_identity", "target_uniprot_accession"],
                ascending=[True, True, False, True],
            ).iloc[0]

    if case_group == "blast better" and np.isfinite(blast_best_rank):
        candidates = work.loc[work["blast_rank_sort"] == float(blast_best_rank)].copy()
        if not candidates.empty:
            return candidates.sort_values(
                ["blast_rank_sort", "cosine_rank_sort", "sequence_identity", "target_uniprot_accession"],
                ascending=[True, True, False, True],
            ).iloc[0]

    if case_group == "tie":
        if np.isfinite(blast_best_rank) and np.isfinite(cosine_best_rank):
            candidates = work.loc[
                (work["blast_rank_sort"] == float(blast_best_rank))
                & (work["cosine_rank_sort"] == float(cosine_best_rank))
            ].copy()
            if not candidates.empty:
                return candidates.sort_values(
                    ["blast_rank_sort", "sequence_identity", "target_uniprot_accession"],
                    ascending=[True, False, True],
                ).iloc[0]
        return work.sort_values(
            ["blast_rank_sort", "cosine_rank_sort", "sequence_identity", "target_uniprot_accession"],
            ascending=[True, True, False, True],
        ).iloc[0]

    return work.sort_values(
        ["sequence_identity", "target_uniprot_accession"],
        ascending=[False, True],
    ).iloc[0]


def compute_query_top1_jaccard(
    query_id: str,
    top1_target_id: str | None,
    term_sets: dict[tuple[str, str], frozenset[str]],
    query_species_key: str,
    target_species_key: str,
) -> float:
    if top1_target_id is None or pd.isna(top1_target_id):
        return 0.0
    query_terms = set(term_sets.get((query_species_key, str(query_id)), frozenset()))
    target_terms = set(term_sets.get((target_species_key, str(top1_target_id)), frozenset()))
    return float(go_jaccard(query_terms, target_terms))


def build_case_study_table(
    per_query_df: pd.DataFrame,
    pair_ranks_df: pd.DataFrame,
    proteins_df: pd.DataFrame,
    go_annotations_df: pd.DataFrame,
    cosine_predictions_df: pd.DataFrame,
    blast_predictions_df: pd.DataFrame,
    source_species_key: str,
    target_species_key: str,
) -> pd.DataFrame:
    term_sets = build_go_term_sets_by_species(go_annotations_df)
    cosine_top1 = load_top1_lookup(cosine_predictions_df).rename(columns={"top1_target_id": "cosine_top1_accession"})
    blast_top1 = load_top1_lookup(blast_predictions_df).rename(columns={"top1_target_id": "blast_top1_accession"})

    query_meta = build_protein_metadata_lookup(proteins_df, source_species_key).rename(
        columns={
            "uniprot_accession": "query_uniprot_accession",
            "protein_name": "query_protein_name",
            "gene_name": "query_gene_name",
            "entry_name": "query_entry_name",
            "sequence_length": "query_length_meta",
        }
    )
    target_meta = build_protein_metadata_lookup(proteins_df, target_species_key).rename(
        columns={
            "uniprot_accession": "target_uniprot_accession",
            "protein_name": "target_protein_name",
            "gene_name": "target_gene_name",
            "entry_name": "target_entry_name",
            "sequence_length": "target_length_meta",
        }
    )

    rows: list[dict[str, Any]] = []
    eligible = per_query_df.loc[
        (per_query_df["identity_bin"].astype(str) == "<30%")
        & (per_query_df["blast_vs_cosine"].astype(str).isin(CASE_GROUP_ORDER))
    ].copy()

    preferred_columns = [
        "case_group",
        "query_uniprot_accession",
        "target_ortholog_accession",
        "query_protein_name",
        "target_protein_name",
        "query_gene_name",
        "target_gene_name",
        "query_entry_name",
        "target_entry_name",
        "sequence_identity",
        "blast_rank_true_ortholog",
        "cosine_rank_true_ortholog",
        "blast_top1_accession",
        "cosine_top1_accession",
        "blast_top1_go_jaccard",
        "cosine_top1_go_jaccard",
        "go_jaccard_difference_cosine_minus_blast",
        "query_length",
        "target_length",
    ]
    if eligible.empty:
        return pd.DataFrame(columns=preferred_columns)

    for query_row in eligible.itertuples(index=False):
        query_id = str(query_row.query_uniprot_accession)
        query_pairs = pair_ranks_df.loc[
            (pair_ranks_df["query_uniprot_accession"].astype(str) == query_id)
            & (pair_ranks_df["identity_bin"].astype(str) == "<30%")
        ].copy()
        selected = select_case_row_for_query(
            query_rows=query_pairs,
            case_group=str(query_row.blast_vs_cosine),
            blast_best_rank=query_row.blast_best_rank,
            cosine_best_rank=query_row.cosine_best_rank,
        )
        rows.append(
            {
                "case_group": str(query_row.blast_vs_cosine),
                "query_uniprot_accession": query_id,
                "target_ortholog_accession": str(selected["target_uniprot_accession"]),
                "sequence_identity": float(selected["sequence_identity"]),
                "query_length": int(selected["query_length"]),
                "target_length": int(selected["target_length"]),
                "blast_rank_true_ortholog": None
                if pd.isna(selected["blastp_rank"])
                else int(selected["blastp_rank"]),
                "cosine_rank_true_ortholog": None
                if pd.isna(selected["cosine_rank"])
                else int(selected["cosine_rank"]),
            }
        )

    case_df = pd.DataFrame(rows)
    case_df = case_df.merge(query_meta, on="query_uniprot_accession", how="left")
    case_df = case_df.merge(target_meta, left_on="target_ortholog_accession", right_on="target_uniprot_accession", how="left")
    case_df = case_df.drop(columns=["target_uniprot_accession"])
    case_df = case_df.merge(
        blast_top1.rename(columns={"query_id": "query_uniprot_accession"}),
        on="query_uniprot_accession",
        how="left",
    )
    case_df = case_df.merge(
        cosine_top1.rename(columns={"query_id": "query_uniprot_accession"}),
        on="query_uniprot_accession",
        how="left",
    )

    case_df["blast_top1_go_jaccard"] = case_df.apply(
        lambda row: compute_query_top1_jaccard(
            query_id=str(row["query_uniprot_accession"]),
            top1_target_id=row["blast_top1_accession"],
            term_sets=term_sets,
            query_species_key=source_species_key,
            target_species_key=target_species_key,
        ),
        axis=1,
    )
    case_df["cosine_top1_go_jaccard"] = case_df.apply(
        lambda row: compute_query_top1_jaccard(
            query_id=str(row["query_uniprot_accession"]),
            top1_target_id=row["cosine_top1_accession"],
            term_sets=term_sets,
            query_species_key=source_species_key,
            target_species_key=target_species_key,
        ),
        axis=1,
    )
    case_df["go_jaccard_difference_cosine_minus_blast"] = (
        case_df["cosine_top1_go_jaccard"] - case_df["blast_top1_go_jaccard"]
    )

    return case_df[preferred_columns].sort_values(
        ["case_group", "go_jaccard_difference_cosine_minus_blast", "query_uniprot_accession"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def build_case_summary_table(case_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for case_group in CASE_GROUP_ORDER:
        subset = case_df.loc[case_df["case_group"] == case_group].copy()
        rows.append(
            {
                "case_group": case_group,
                "n_queries": int(len(subset)),
                "mean_sequence_identity": float(subset["sequence_identity"].mean()) if not subset.empty else 0.0,
                "mean_query_length": float(subset["query_length"].mean()) if not subset.empty else 0.0,
                "mean_target_length": float(subset["target_length"].mean()) if not subset.empty else 0.0,
                "mean_blast_rank_true_ortholog": float(subset["blast_rank_true_ortholog"].dropna().mean())
                if subset["blast_rank_true_ortholog"].notna().any()
                else np.nan,
                "mean_cosine_rank_true_ortholog": float(subset["cosine_rank_true_ortholog"].dropna().mean())
                if subset["cosine_rank_true_ortholog"].notna().any()
                else np.nan,
                "mean_blast_top1_go_jaccard": float(subset["blast_top1_go_jaccard"].mean()) if not subset.empty else 0.0,
                "mean_cosine_top1_go_jaccard": float(subset["cosine_top1_go_jaccard"].mean()) if not subset.empty else 0.0,
                "mean_go_jaccard_difference_cosine_minus_blast": float(
                    subset["go_jaccard_difference_cosine_minus_blast"].mean()
                )
                if not subset.empty
                else 0.0,
            }
        )
    return pd.DataFrame(rows)


def build_disagreement_go_summary(case_df: pd.DataFrame) -> pd.DataFrame:
    disagreement = case_df.loc[case_df["case_group"].isin(["cosine better", "blast better"])].copy()
    rows: list[dict[str, Any]] = []
    for label, subset in [
        ("cosine better", disagreement.loc[disagreement["case_group"] == "cosine better"].copy()),
        ("blast better", disagreement.loc[disagreement["case_group"] == "blast better"].copy()),
        ("all disagreements", disagreement),
    ]:
        rows.append(
            {
                "group": label,
                "n_queries": int(len(subset)),
                "mean_blast_top1_go_jaccard": float(subset["blast_top1_go_jaccard"].mean()) if not subset.empty else 0.0,
                "mean_cosine_top1_go_jaccard": float(subset["cosine_top1_go_jaccard"].mean()) if not subset.empty else 0.0,
                "median_blast_top1_go_jaccard": float(subset["blast_top1_go_jaccard"].median()) if not subset.empty else 0.0,
                "median_cosine_top1_go_jaccard": float(subset["cosine_top1_go_jaccard"].median()) if not subset.empty else 0.0,
                "mean_go_jaccard_difference_cosine_minus_blast": float(
                    subset["go_jaccard_difference_cosine_minus_blast"].mean()
                )
                if not subset.empty
                else 0.0,
            }
        )
    return pd.DataFrame(rows)


def save_case_tables(case_df: pd.DataFrame, output_dir: Path) -> None:
    mapping = {
        "cosine better": "difficult_cases_cosine_better",
        "blast better": "difficult_cases_blast_better",
        "tie": "difficult_cases_ties",
    }
    for case_group, stem in mapping.items():
        subset = case_df.loc[case_df["case_group"] == case_group].copy()
        subset.to_csv(output_dir / f"{stem}.csv", index=False)
        subset.to_parquet(output_dir / f"{stem}.parquet", index=False)
