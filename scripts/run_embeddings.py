from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.pilot_subset import (
    PilotSubsetConfig,
    build_pilot_subset,
    load_pilot_subset,
    write_pilot_subset,
)
from src.embeddings.esm2_embed import ESM2EmbeddingConfig, extract_esm2_mean_embeddings
from src.utils.config import load_pair_config
from src.utils.io import ensure_dir
from src.utils.logging import configure_logging
import logging

LOGGER = logging.getLogger(__name__)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract ESM-2 mean-pooled embeddings per species.")
    p.add_argument("--pair-name", default="human_yeast")
    p.add_argument("--species-config", default="configs/species_pairs.yaml")
    p.add_argument("--experiment-config", default="configs/experiment.yaml")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, help="cuda, mps, cpu, or auto")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--model-name", default=None)
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--output-tag", default=None, help="Optional subdirectory under the embedding output directory")
    p.add_argument("--subset-json", default=None, help="Path to a saved pilot subset JSON file")
    p.add_argument("--pilot-subset", action="store_true", help="Build and use a deterministic pilot subset")
    p.add_argument("--pilot-source-max", type=int, default=500)
    p.add_argument("--pilot-target-max", type=int, default=2000)
    p.add_argument("--pilot-max-sequence-length", type=int, default=1200)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    set_global_seed(args.seed)

    cfg = load_pair_config(args.species_config, args.experiment_config, args.pair_name)
    emb_cfg = cfg.get("embeddings", {})
    if args.batch_size is not None:
        emb_cfg = {**emb_cfg, "batch_size": args.batch_size}
    if args.model_name is not None:
        emb_cfg = {**emb_cfg, "model_name": args.model_name}
    if args.max_length is not None:
        emb_cfg = {**emb_cfg, "max_length": args.max_length}

    out_base = PROJECT_ROOT / cfg["output_dir"] / emb_cfg.get("subdir", "embeddings/esm2_mean")
    if args.output_tag:
        out_base = out_base / args.output_tag
    out_base = ensure_dir(out_base)
    proteins_path = PROJECT_ROOT / cfg["output_dir"] / "proteins.parquet"
    if not proteins_path.is_file():
        raise FileNotFoundError(f"Missing processed proteins: {proteins_path}")

    df = pd.read_parquet(proteins_path)
    source_key = str(cfg["source_species"]["key"])
    target_key = str(cfg["target_species"]["key"])

    subset_path: Path | None = None
    if args.subset_json:
        subset_path = Path(args.subset_json)
        subset = load_pilot_subset(subset_path)
    elif args.pilot_subset:
        ortholog_pairs = pd.read_parquet(PROJECT_ROOT / cfg["output_dir"] / "ortholog_pairs.parquet")
        go_summary = pd.read_parquet(PROJECT_ROOT / cfg["output_dir"] / "go_summary.parquet")
        subset = build_pilot_subset(
            proteins_df=df,
            ortholog_pairs_df=ortholog_pairs,
            go_summary_df=go_summary,
            pair_name=cfg["pair_name"],
            source_species_key=source_key,
            target_species_key=target_key,
            config=PilotSubsetConfig(
                max_source_proteins=args.pilot_source_max,
                max_target_proteins=args.pilot_target_max,
                max_sequence_length=args.pilot_max_sequence_length,
                seed=args.seed,
            ),
        )
        subset_dir = ensure_dir(PROJECT_ROOT / cfg["output_dir"] / "subsets")
        subset_name = args.output_tag or "pilot_subset"
        subset_path = subset_dir / f"{subset_name}.json"
        write_pilot_subset(subset, subset_path)
        LOGGER.info("Wrote pilot subset definition to %s", subset_path)
    else:
        subset = None

    esm_cfg = ESM2EmbeddingConfig(
        model_name=str(emb_cfg.get("model_name", "facebook/esm2_t33_650M_UR50D")),
        batch_size=int(emb_cfg.get("batch_size", 4)),
        max_length=int(emb_cfg.get("max_length", 1022)),
        device=args.device,
        half_precision=bool(emb_cfg.get("half_precision", False)),
    )

    manifest: dict = {
        "pair_name": cfg["pair_name"],
        "model_name": esm_cfg.model_name,
        "pooling": "mean",
        "max_length": esm_cfg.max_length,
        "batch_size": esm_cfg.batch_size,
        "seed": args.seed,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "proteins_source": str(proteins_path.relative_to(PROJECT_ROOT)),
    }
    if subset_path is not None:
        manifest["subset_json"] = str(subset_path.relative_to(PROJECT_ROOT))
        manifest["subset_stats"] = subset.stats

    for species_key in (source_key, target_key):
        sub = df.loc[df["species_key"] == species_key].copy()
        if subset is not None:
            allowed_accessions = (
                set(subset.source_accessions)
                if species_key == source_key
                else set(subset.target_accessions)
            )
            sub = sub.loc[sub["uniprot_accession"].astype(str).isin(allowed_accessions)].copy()
        acc = sub["uniprot_accession"].astype(str).tolist()
        seq = sub["sequence"].astype(str).tolist()
        LOGGER.info("Embedding %s: %s proteins", species_key, len(acc))

        result = extract_esm2_mean_embeddings(
            sequences=seq,
            accessions=acc,
            config=esm_cfg,
        )

        meta = pd.DataFrame(
            {
                "uniprot_accession": result.accessions,
                "row_index": np.arange(len(result.accessions), dtype=np.int32),
            }
        )
        np.save(out_base / f"{species_key}_esm2_mean.npy", result.embeddings)
        meta.to_parquet(out_base / f"{species_key}_rows.parquet", index=False)
        with (out_base / f"{species_key}_failed.json").open("w", encoding="utf-8") as f:
            json.dump(result.failed, f, indent=2)

        manifest[species_key] = {
            "n_input": len(acc),
            "n_embedded": int(result.embeddings.shape[0]),
            "n_failed": len(result.failed),
            "embedding_dim": int(result.embeddings.shape[1]) if result.embeddings.size else 0,
            "array_path": str((out_base / f"{species_key}_esm2_mean.npy").relative_to(PROJECT_ROOT)),
            "rows_path": str((out_base / f"{species_key}_rows.parquet").relative_to(PROJECT_ROOT)),
        }

    with (out_base / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    LOGGER.info("Wrote embedding bundle to %s", out_base)


if __name__ == "__main__":
    main()
