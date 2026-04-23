from __future__ import annotations

from pathlib import Path
import re

import pandas as pd
from Bio import SeqIO


HEADER_FIELD_PATTERN = re.compile(r"([A-Z]{2})=([^=]+?)(?=\s[A-Z]{2}=|$)")


def _parse_header(description: str) -> dict[str, str | None]:
    header = description
    prefix, _, remainder = header.partition(" ")
    prefix_parts = prefix.split("|")

    db = prefix_parts[0] if len(prefix_parts) > 0 else None
    accession = prefix_parts[1] if len(prefix_parts) > 1 else None
    entry_name = prefix_parts[2] if len(prefix_parts) > 2 else None

    fields = {key: value.strip() for key, value in HEADER_FIELD_PATTERN.findall(remainder)}
    protein_name = remainder.split(" OS=")[0].strip() if " OS=" in remainder else remainder.strip()

    return {
        "db": db,
        "uniprot_accession": accession,
        "entry_name": entry_name,
        "protein_name": protein_name,
        "organism_name": fields.get("OS"),
        "taxon_id": fields.get("OX"),
        "gene_name": fields.get("GN"),
        "protein_existence": fields.get("PE"),
        "sequence_version": fields.get("SV"),
        "is_fragment": "fragment" in protein_name.lower(),
    }


def parse_uniprot_fasta(path: str | Path, species_key: str) -> pd.DataFrame:
    records: list[dict[str, object]] = []

    for record in SeqIO.parse(str(path), "fasta"):
        parsed = _parse_header(record.description)
        sequence = str(record.seq)
        records.append(
            {
                "species_key": species_key,
                **parsed,
                "sequence": sequence,
                "sequence_length": len(sequence),
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"No FASTA records parsed from {path}")

    df["taxon_id"] = pd.to_numeric(df["taxon_id"], errors="coerce").astype("Int64")
    df["sequence_length"] = df["sequence_length"].astype(int)
    df = df.drop_duplicates(subset=["uniprot_accession"], keep="first").reset_index(drop=True)
    return df
