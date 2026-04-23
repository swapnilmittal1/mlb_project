from __future__ import annotations

from pathlib import Path
import subprocess

import pandas as pd

from src.utils.io import ensure_dir


BLAST_OUTFMT = "6 qseqid sseqid bitscore evalue pident length qlen slen"
BLAST_COLUMNS = ["query_id", "target_id", "bitscore", "evalue", "pident", "align_len", "qlen", "slen"]


def write_subset_fasta(
    proteins_df: pd.DataFrame,
    accessions: list[str],
    output_path: str | Path,
) -> Path:
    output_file = Path(output_path)
    ensure_dir(output_file.parent)

    subset = proteins_df.loc[proteins_df["uniprot_accession"].astype(str).isin(accessions)].copy()
    subset["uniprot_accession"] = subset["uniprot_accession"].astype(str)
    subset = subset.drop_duplicates(subset=["uniprot_accession"]).set_index("uniprot_accession")

    with output_file.open("w", encoding="utf-8") as handle:
        for accession in accessions:
            sequence = str(subset.loc[str(accession), "sequence"])
            handle.write(f">{accession}\n{sequence}\n")

    return output_file


def run_makeblastdb(
    fasta_path: str | Path,
    db_prefix: str | Path,
) -> None:
    subprocess.run(
        [
            "makeblastdb",
            "-in",
            str(fasta_path),
            "-dbtype",
            "prot",
            "-out",
            str(db_prefix),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def run_blastp(
    query_fasta: str | Path,
    db_prefix: str | Path,
    output_path: str | Path,
    max_target_seqs: int,
    num_threads: int = 1,
) -> None:
    subprocess.run(
        [
            "blastp",
            "-query",
            str(query_fasta),
            "-db",
            str(db_prefix),
            "-out",
            str(output_path),
            "-outfmt",
            BLAST_OUTFMT,
            "-max_target_seqs",
            str(max_target_seqs),
            "-num_threads",
            str(num_threads),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def parse_blast_tabular(
    blast_output_path: str | Path,
    top_k: int,
) -> pd.DataFrame:
    blast_output = Path(blast_output_path)
    if not blast_output.exists() or blast_output.stat().st_size == 0:
        return pd.DataFrame(columns=["query_id", "target_id", "rank", "score", "bitscore", "evalue", "pident"])

    df = pd.read_csv(
        blast_output,
        sep="\t",
        header=None,
        names=BLAST_COLUMNS,
    )
    if df.empty:
        return pd.DataFrame(columns=["query_id", "target_id", "rank", "score", "bitscore", "evalue", "pident"])

    df["query_id"] = df["query_id"].astype(str)
    df["target_id"] = df["target_id"].astype(str)
    df["bitscore"] = pd.to_numeric(df["bitscore"], errors="coerce")
    df["evalue"] = pd.to_numeric(df["evalue"], errors="coerce")
    df["pident"] = pd.to_numeric(df["pident"], errors="coerce")

    df = df.sort_values(
        by=["query_id", "bitscore", "evalue", "pident", "target_id"],
        ascending=[True, False, True, False, True],
    ).copy()
    df["rank"] = df.groupby("query_id").cumcount() + 1
    df = df.loc[df["rank"] <= top_k].copy()
    df["score"] = df["bitscore"].astype(float)
    return df[["query_id", "target_id", "rank", "score", "bitscore", "evalue", "pident"]].reset_index(drop=True)
