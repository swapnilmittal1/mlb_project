from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.build_eval_pairs import attach_go_counts, build_eval_queries, build_ortholog_pairs, filter_proteins
from src.data.map_oma_ids import OmaApiConfig, apply_oma_mappings, load_oma_pairs, map_oma_ids_to_uniprot
from src.data.parse_fasta import parse_uniprot_fasta
from src.data.preprocess_annotations import build_go_summary, parse_goa_gaf
from src.utils.config import load_pair_config
from src.utils.io import ensure_dir, write_table
from src.utils.logging import configure_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the UniProt-centric data pipeline.")
    parser.add_argument("--pair-name", default="human_yeast")
    parser.add_argument("--species-config", default="configs/species_pairs.yaml")
    parser.add_argument("--experiment-config", default="configs/experiment.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()

    cfg = load_pair_config(args.species_config, args.experiment_config, args.pair_name)
    output_dir = ensure_dir(PROJECT_ROOT / cfg["output_dir"])
    cache_dir = ensure_dir(PROJECT_ROOT / cfg["cache_dir"])

    source_cfg = cfg["source_species"]
    target_cfg = cfg["target_species"]

    source_proteins = parse_uniprot_fasta(PROJECT_ROOT / source_cfg["fasta_path"], source_cfg["key"])
    target_proteins = parse_uniprot_fasta(PROJECT_ROOT / target_cfg["fasta_path"], target_cfg["key"])

    source_proteins = filter_proteins(
        source_proteins,
        min_sequence_length=cfg["min_sequence_length"],
        exclude_fragments=cfg["exclude_fragments"],
    )
    target_proteins = filter_proteins(
        target_proteins,
        min_sequence_length=cfg["min_sequence_length"],
        exclude_fragments=cfg["exclude_fragments"],
    )

    source_go = parse_goa_gaf(
        PROJECT_ROOT / source_cfg["goa_path"],
        species_key=source_cfg["key"],
        exclude_not_qualifier=cfg["exclude_not_qualifier"],
        evidence_exclude=cfg["go_evidence_exclude"],
    )
    target_go = parse_goa_gaf(
        PROJECT_ROOT / target_cfg["goa_path"],
        species_key=target_cfg["key"],
        exclude_not_qualifier=cfg["exclude_not_qualifier"],
        evidence_exclude=cfg["go_evidence_exclude"],
    )
    go_annotations = pd.concat([source_go, target_go], ignore_index=True)
    go_summary = build_go_summary(go_annotations)

    source_proteins = attach_go_counts(source_proteins, go_summary)
    target_proteins = attach_go_counts(target_proteins, go_summary)

    oma_pairs = load_oma_pairs(PROJECT_ROOT / cfg["orthologs"]["pairs_path"])
    all_oma_ids = pd.unique(pd.concat([oma_pairs["OMAid_1"], oma_pairs["OMAid_2"]], ignore_index=True)).tolist()
    mapping_df = map_oma_ids_to_uniprot(
        oma_ids=all_oma_ids,
        cache_path=cache_dir / "oma_id_mapping.parquet",
        api_config=OmaApiConfig(**cfg["oma_api"]),
        proteome_accessions=set(source_proteins["uniprot_accession"]).union(target_proteins["uniprot_accession"]),
    )
    write_table(mapping_df, cache_dir / "oma_id_mapping.parquet")
    mapped_pairs = apply_oma_mappings(oma_pairs, mapping_df)

    ortholog_pairs = build_ortholog_pairs(mapped_pairs, source_proteins, target_proteins)
    eval_queries = build_eval_queries(
        ortholog_pairs,
        query_column="source_uniprot_accession",
        target_column="target_uniprot_accession",
    )

    proteins = pd.concat([source_proteins, target_proteins], ignore_index=True)

    write_table(proteins, output_dir / "proteins.parquet")
    write_table(go_annotations, output_dir / "go_annotations.parquet")
    write_table(go_summary, output_dir / "go_summary.parquet")
    write_table(mapping_df, output_dir / "oma_id_mapping.parquet")
    write_table(mapped_pairs, output_dir / "oma_pairs_mapped.parquet")
    write_table(ortholog_pairs, output_dir / "ortholog_pairs.parquet")
    write_table(eval_queries, output_dir / "eval_queries.parquet")

    summary = pd.DataFrame(
        [
            {"table": "proteins", "rows": len(proteins)},
            {"table": "go_annotations", "rows": len(go_annotations)},
            {"table": "go_summary", "rows": len(go_summary)},
            {"table": "oma_id_mapping", "rows": len(mapping_df)},
            {"table": "oma_pairs_mapped", "rows": len(mapped_pairs)},
            {"table": "ortholog_pairs", "rows": len(ortholog_pairs)},
            {"table": "eval_queries", "rows": len(eval_queries)},
        ]
    )
    write_table(summary, output_dir / "dataset_summary.parquet")


if __name__ == "__main__":
    main()
