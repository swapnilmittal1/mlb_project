from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import gzip
import logging
from pathlib import Path
import re
import time

import pandas as pd
import requests
from tqdm import tqdm

from src.utils.io import ensure_dir, write_table


LOGGER = logging.getLogger(__name__)
UNIPROT_ACCESSION_PATTERN = re.compile(r"^[A-NR-Z][0-9][A-Z0-9]{3}[0-9]$|^[OPQ][0-9][A-Z0-9]{3}[0-9]$|^[A-Z0-9]{10}$")


@dataclass(frozen=True)
class OmaApiConfig:
    base_url: str
    bulk_uniprot_url: str | None = None
    fallback_to_api: bool = False
    timeout_seconds: int = 30
    sleep_seconds: float = 0.0
    save_every: int = 100
    max_workers: int = 12
    max_retries: int = 3
    retry_backoff_seconds: float = 1.5


def load_oma_pairs(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str)
    expected = {"OMAid_1", "OMAid_2", "RelType", "OmaGroup"}
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Missing expected OMA columns: {sorted(missing)}")
    return df


def _looks_like_uniprot_accession(value: str) -> bool:
    return bool(UNIPROT_ACCESSION_PATTERN.match(value))


def _pick_uniprot_accession(
    xrefs: list[dict[str, str]],
    proteome_accessions: set[str] | None,
) -> tuple[str | None, str | None, str | None]:
    ranked: list[tuple[int, str, str, str]] = []

    for row in xrefs:
        source = row.get("source", "")
        xref = row.get("xref", "")
        seq_match = row.get("seq_match", "")

        if "UniProtKB" not in source:
            continue
        if not _looks_like_uniprot_accession(xref):
            continue

        score = 0
        if seq_match == "exact":
            score += 10
        elif seq_match == "modified":
            score += 3

        if source == "UniProtKB/SwissProt":
            score += 5
        elif source == "UniProtKB/TrEMBL":
            score += 2

        if proteome_accessions and xref in proteome_accessions:
            score += 20

        ranked.append((score, xref, source, seq_match))

    if not ranked:
        return None, None, None

    ranked.sort(reverse=True)
    _, accession, source, seq_match = ranked[0]
    return accession, source, seq_match


def fetch_oma_xrefs(session: requests.Session, oma_id: str, api_config: OmaApiConfig) -> list[dict[str, str]]:
    last_error: Exception | None = None

    for attempt in range(api_config.max_retries + 1):
        try:
            response = session.get(
                f"{api_config.base_url}/{oma_id}/xref/",
                timeout=api_config.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list):
                raise ValueError(f"Unexpected OMA xref payload for {oma_id}")
            return payload
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt >= api_config.max_retries:
                break
            sleep_seconds = api_config.retry_backoff_seconds * (attempt + 1)
            time.sleep(sleep_seconds)

    if last_error is None:
        raise RuntimeError(f"Failed to fetch OMA xrefs for {oma_id}")
    raise last_error


def _map_single_oma_id(
    oma_id: str,
    api_config: OmaApiConfig,
    proteome_accessions: set[str] | None,
) -> dict[str, str | None]:
    with requests.Session() as session:
        xrefs = fetch_oma_xrefs(session, oma_id, api_config)

    accession, source, seq_match = _pick_uniprot_accession(xrefs, proteome_accessions)
    status = "mapped" if accession else "unmapped"

    if api_config.sleep_seconds > 0:
        time.sleep(api_config.sleep_seconds)

    return {
        "oma_id": oma_id,
        "uniprot_accession": accession,
        "xref_source": source,
        "xref_seq_match": seq_match,
        "mapping_status": status,
    }


def load_cached_mappings(cache_path: str | Path) -> pd.DataFrame:
    cache_file = Path(cache_path)
    if not cache_file.exists():
        return pd.DataFrame(
            columns=[
                "oma_id",
                "uniprot_accession",
                "xref_source",
                "xref_seq_match",
                "mapping_status",
            ]
        )
    return pd.read_parquet(cache_file)


def ensure_bulk_uniprot_mapping(
    destination_path: str | Path,
    source_url: str,
) -> Path:
    destination = Path(destination_path)
    ensure_dir(destination.parent)
    if destination.exists():
        return destination

    response = requests.get(source_url, timeout=120)
    response.raise_for_status()
    destination.write_bytes(response.content)
    return destination


def load_bulk_uniprot_mapping(mapping_path: str | Path) -> pd.DataFrame:
    with gzip.open(mapping_path, "rt", encoding="utf-8") as handle:
        df = pd.read_csv(
            handle,
            sep="\t",
            comment="#",
            names=["oma_id", "uniprot_accession"],
            dtype=str,
        )
    return df.dropna(subset=["oma_id", "uniprot_accession"]).reset_index(drop=True)


def map_oma_ids_from_bulk_mapping(
    oma_ids: list[str],
    bulk_mapping_df: pd.DataFrame,
    proteome_accessions: set[str] | None = None,
) -> pd.DataFrame:
    grouped = (
        bulk_mapping_df.groupby("oma_id", dropna=False)["uniprot_accession"]
        .agg(lambda values: sorted({str(value) for value in values if pd.notna(value)}))
        .to_dict()
    )

    rows: list[dict[str, str | None]] = []
    for oma_id in oma_ids:
        candidates = grouped.get(str(oma_id), [])
        if proteome_accessions:
            candidates = [accession for accession in candidates if accession in proteome_accessions]
        accession = candidates[0] if candidates else None
        rows.append(
            {
                "oma_id": str(oma_id),
                "uniprot_accession": accession,
                "xref_source": "OMA bulk mapping" if accession else None,
                "xref_seq_match": "bulk" if accession else None,
                "mapping_status": "mapped" if accession else "unmapped",
            }
        )
    return pd.DataFrame(rows)


def map_oma_ids_to_uniprot(
    oma_ids: list[str],
    cache_path: str | Path,
    api_config: OmaApiConfig,
    proteome_accessions: set[str] | None = None,
) -> pd.DataFrame:
    ensure_dir(Path(cache_path).parent)
    cached = load_cached_mappings(cache_path)
    successful_cache = cached.loc[~cached["mapping_status"].isin(["error"])].copy()
    cached_ids = set(successful_cache["oma_id"].astype(str).tolist())
    missing_ids = [oma_id for oma_id in oma_ids if oma_id not in cached_ids]

    if not missing_ids:
        return successful_cache.reset_index(drop=True)

    bulk_rows = pd.DataFrame(columns=successful_cache.columns)
    remaining_ids = list(missing_ids)
    if api_config.bulk_uniprot_url:
        bulk_mapping_path = Path(cache_path).with_name("oma_uniprot.txt.gz")
        ensure_bulk_uniprot_mapping(bulk_mapping_path, api_config.bulk_uniprot_url)
        bulk_mapping_df = load_bulk_uniprot_mapping(bulk_mapping_path)
        bulk_rows = map_oma_ids_from_bulk_mapping(remaining_ids, bulk_mapping_df, proteome_accessions)
        remaining_ids = bulk_rows.loc[bulk_rows["mapping_status"] != "mapped", "oma_id"].astype(str).tolist()
        LOGGER.info(
            "Mapped %s/%s OMA IDs from bulk OMA-UniProt table",
            int((bulk_rows["mapping_status"] == "mapped").sum()),
            len(missing_ids),
        )

    if not remaining_ids or not api_config.fallback_to_api:
        updated = pd.concat([successful_cache, bulk_rows], ignore_index=True)
        updated = updated.drop_duplicates(subset=["oma_id"], keep="last").reset_index(drop=True)
        write_table(updated, cache_path)
        return updated

    LOGGER.info("Mapping %s new OMA IDs via API", len(remaining_ids))
    new_rows: list[dict[str, str | None]] = []

    with ThreadPoolExecutor(max_workers=api_config.max_workers) as executor:
        future_to_oma_id = {
            executor.submit(_map_single_oma_id, oma_id, api_config, proteome_accessions): oma_id
            for oma_id in remaining_ids
        }

        for index, future in enumerate(tqdm(as_completed(future_to_oma_id), total=len(future_to_oma_id), desc="OMA->UniProt")):
            oma_id = future_to_oma_id[future]
            try:
                new_rows.append(future.result())
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("Failed to map %s: %s", oma_id, exc)
                new_rows.append(
                    {
                        "oma_id": oma_id,
                        "uniprot_accession": None,
                        "xref_source": None,
                        "xref_seq_match": None,
                        "mapping_status": "error",
                    }
                )

            if (index + 1) % api_config.save_every == 0:
                updated = pd.concat([successful_cache, bulk_rows, pd.DataFrame(new_rows)], ignore_index=True)
                updated = updated.drop_duplicates(subset=["oma_id"], keep="last")
                write_table(updated, cache_path)

    updated = pd.concat([successful_cache, bulk_rows, pd.DataFrame(new_rows)], ignore_index=True)
    updated = updated.drop_duplicates(subset=["oma_id"], keep="last").reset_index(drop=True)
    write_table(updated, cache_path)
    return updated


def apply_oma_mappings(
    oma_pairs_df: pd.DataFrame,
    mapping_df: pd.DataFrame,
    source_column: str = "OMAid_1",
    target_column: str = "OMAid_2",
) -> pd.DataFrame:
    source_mapping = mapping_df.rename(
        columns={
            "oma_id": source_column,
            "uniprot_accession": "source_uniprot_accession",
            "xref_source": "source_xref_source",
            "xref_seq_match": "source_xref_seq_match",
            "mapping_status": "source_mapping_status",
        }
    )
    target_mapping = mapping_df.rename(
        columns={
            "oma_id": target_column,
            "uniprot_accession": "target_uniprot_accession",
            "xref_source": "target_xref_source",
            "xref_seq_match": "target_xref_seq_match",
            "mapping_status": "target_mapping_status",
        }
    )

    mapped = oma_pairs_df.merge(source_mapping, on=source_column, how="left").merge(
        target_mapping,
        on=target_column,
        how="left",
    )
    return mapped
