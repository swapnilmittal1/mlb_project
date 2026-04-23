from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.pilot_subset import load_pilot_subset
from src.retrieval.cosine_retrieval import l2_normalize, retrieve_top_k
from src.retrieval.go_jaccard import build_go_term_sets_by_species, mean_go_jaccard_at_k
from src.retrieval.metrics import mrr_with_universe, recall_at_k_with_universe
from src.retrieval.reciprocal_ranks import build_yeast_to_human_ranks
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


def _load_embedding_bundle(
    emb_dir: Path, source_key: str, target_key: str
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], dict[str, Any]]:
    h_path = emb_dir / f"{source_key}_esm2_mean.npy"
    y_path = emb_dir / f"{target_key}_esm2_mean.npy"
    h_rows = emb_dir / f"{source_key}_rows.parquet"
    y_rows = emb_dir / f"{target_key}_rows.parquet"
    if not h_path.is_file() or not y_path.is_file():
        raise FileNotFoundError(f"Missing ESM-2 arrays under {emb_dir}")
    h_emb = np.load(h_path, mmap_mode="r")
    y_emb = np.load(y_path, mmap_mode="r")
    h_df = pd.read_parquet(h_rows)
    y_df = pd.read_parquet(y_rows)
    h_ids = h_df["uniprot_accession"].astype(str).tolist()
    y_ids = y_df["uniprot_accession"].astype(str).tolist()
    meta: dict[str, Any] = {
        f"{source_key}_shape": h_emb.shape,
        f"{target_key}_shape": y_emb.shape,
    }
    return np.asarray(h_emb, dtype=np.float32), np.asarray(y_emb, dtype=np.float32), h_ids, y_ids, meta


def build_reciprocal_top_predictions(
    similarity_eval: np.ndarray,
    eval_queries: list[str],
    h_acc_to_idx: dict[str, int],
    y_id_list: list[str],
    h_norm: np.ndarray,
    y_norm: np.ndarray,
    top_pool: int,
    reciprocal_k: int,
    out_top: int,
) -> pd.DataFrame:
    n_q, n_y = similarity_eval.shape
    k_pool = min(int(top_pool), n_y)
    part = np.argpartition(-similarity_eval, kth=np.arange(k_pool), axis=1)[:, :k_pool]
    part_scores = np.take_along_axis(similarity_eval, part, axis=1)
    order = np.argsort(-part_scores, axis=1)
    top_y_idx = np.take_along_axis(part, order, axis=1)
    top_scores = np.take_along_axis(part_scores, order, axis=1)
    u_y: set[int] = set(int(x) for x in np.unique(top_y_idx).tolist())
    y_to_h_rank = build_yeast_to_human_ranks(u_y, y_norm, h_norm)

    rows: list[dict[str, object]] = []
    for qi in range(n_q):
        h_acc = eval_queries[qi]
        h_row = h_acc_to_idx[h_acc]
        cands: list[tuple[int, float]] = []
        for j in range(k_pool):
            y_i = int(top_y_idx[qi, j])
            sc = float(top_scores[qi, j])
            hrank = int(y_to_h_rank[y_i][h_row])
            if hrank <= reciprocal_k:
                cands.append((y_i, sc))
        cands.sort(key=lambda t: -t[1])
        for new_rank, (y_i, sc) in enumerate(cands[:out_top], start=1):
            rows.append(
                {
                    "query_id": h_acc,
                    "target_id": y_id_list[y_i],
                    "rank": new_rank,
                    "score": sc,
                }
            )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cross-species ESM-2 retrieval benchmark (cosine + reciprocal).")
    p.add_argument("--pair-name", default="human_yeast")
    p.add_argument("--species-config", default="configs/species_pairs.yaml")
    p.add_argument("--experiment-config", default="configs/experiment.yaml")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--embed-dir", default=None, help="Override ESM-2 output directory")
    p.add_argument("--subset-json", default=None, help="Optional pilot subset JSON used to build embeddings")
    p.add_argument("--results-tag", default=None, help="Optional subdirectory under benchmark_results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    set_global_seed(args.seed)

    cfg = load_pair_config(args.species_config, args.experiment_config, args.pair_name)
    out_root = PROJECT_ROOT / cfg["output_dir"] / "benchmark_results"
    if args.results_tag:
        out_root = out_root / args.results_tag
    out_root = ensure_dir(out_root)
    emb_cfg = cfg.get("embeddings", {})
    emb_dir = (
        Path(args.embed_dir)
        if args.embed_dir
        else (PROJECT_ROOT / cfg["output_dir"] / emb_cfg.get("subdir", "embeddings/esm2_mean"))
    )
    if not emb_dir.is_absolute():
        emb_dir = PROJECT_ROOT / emb_dir
    bench_cfg = cfg.get("benchmark", {})
    top_k = int(bench_cfg.get("top_k", 10))
    reciprocal_k = int(bench_cfg.get("reciprocal_k", 10))
    pool = int(bench_cfg.get("eval_max_forward_candidates", 100))
    jaccard_ks: list[int] = [int(x) for x in bench_cfg.get("go_jaccard_k_values", [1, 5, 10])]

    source_key = str(cfg["source_species"]["key"])
    target_key = str(cfg["target_species"]["key"])
    subset_json_path = Path(args.subset_json) if args.subset_json else None
    if subset_json_path is not None and not subset_json_path.is_absolute():
        subset_json_path = PROJECT_ROOT / subset_json_path
    subset = load_pilot_subset(subset_json_path) if subset_json_path else None

    h_emb, y_emb, h_ids, y_ids, _emb_shape = _load_embedding_bundle(emb_dir, source_key, target_key)
    h_map = {a: i for i, a in enumerate(h_ids)}
    y_map = {a: i for i, a in enumerate(y_ids)}

    ortho = pd.read_parquet(PROJECT_ROOT / cfg["output_dir"] / "ortholog_pairs.parquet")
    rel = (
        ortho[["source_uniprot_accession", "target_uniprot_accession"]]
        .astype(str)
        .rename(
            columns={
                "source_uniprot_accession": "query_id",
                "target_uniprot_accession": "target_id",
            }
        )
    )
    if subset is not None:
        rel = rel.loc[
            rel["query_id"].astype(str).isin(subset.source_accessions)
            & rel["target_id"].astype(str).isin(subset.target_accessions)
        ].copy()

    with_targets = {
        h
        for h, t in zip(rel["query_id"].tolist(), rel["target_id"].tolist(), strict=True)
        if h in h_map and t in y_map
    }
    query_universe = sorted(with_targets, key=str)
    if not query_universe:
        raise RuntimeError("No ortholog query/target pairs with embeddings overlap.")

    h_idx = np.array([h_map[h] for h in query_universe], dtype=np.int32)
    h_eval = h_emb[h_idx]
    y_n = l2_normalize(y_emb)
    h_n = l2_normalize(h_emb)
    h_q = l2_normalize(h_eval)
    sim = h_q @ y_n.T

    forward = retrieve_top_k(
        h_eval,
        y_emb,
        query_universe,
        y_ids,
        top_k=top_k,
    )

    recip = build_reciprocal_top_predictions(
        sim,
        query_universe,
        h_map,
        y_ids,
        h_n,
        y_n,
        top_pool=pool,
        reciprocal_k=reciprocal_k,
        out_top=top_k,
    )

    go_anno = pd.read_parquet(PROJECT_ROOT / cfg["output_dir"] / "go_annotations.parquet")
    term_sets = build_go_term_sets_by_species(go_anno)
    jacc_forward = {
        f"mean_go_jaccard_at_{k}": mean_go_jaccard_at_k(
            forward,
            source_key,
            target_key,
            term_sets,
            k,
            query_universe=query_universe,
        )
        for k in jaccard_ks
    }
    jacc_recip = {
        f"mean_go_jaccard_at_{k}": mean_go_jaccard_at_k(
            recip,
            source_key,
            target_key,
            term_sets,
            k,
            query_universe=query_universe,
        )
        for k in jaccard_ks
    }

    rec_key = f"reciprocal_top_{reciprocal_k}"
    metrics: dict[str, Any] = {
        "pair_name": cfg["pair_name"],
        "embed_dir": str(emb_dir.relative_to(PROJECT_ROOT)),
        "seed": args.seed,
        "n_query_proteins": len(query_universe),
        "n_target_proteins": len(y_ids),
        "top_k": top_k,
        "reciprocal_k": reciprocal_k,
        "forward_pool_for_reciprocal": pool,
        "note_go_jaccard": (
            "GO term sets are from go_annotations.parquet. go_summary.parquet is count-only."
        ),
    }
    if subset is not None:
        metrics["subset_json"] = str(subset_json_path.relative_to(PROJECT_ROOT))
        metrics["subset_stats"] = subset.stats
    for name, p_df, jm in (
        ("cosine_similarity", forward, jacc_forward),
        (rec_key, recip, jacc_recip),
    ):
        mrec: dict[str, float] = {
            f"recall_at_{k}": float(
                recall_at_k_with_universe(
                    p_df, rel, k, query_universe=query_universe
                )
            )
            for k in (1, 5, 10)
        }
        mrec["mrr"] = float(mrr_with_universe(p_df, rel, query_universe=query_universe))
        for k2 in jaccard_ks:
            mrec[f"mean_go_jaccard_at_{k2}"] = float(
                jm.get(f"mean_go_jaccard_at_{k2}", 0.0)
            )
        metrics[str(name)] = mrec

    with (out_root / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                **metrics,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            f,
            indent=2,
        )

    forward.to_parquet(out_root / f"forward_top_{top_k}.parquet", index=False)
    forward.to_csv(out_root / f"forward_top_{top_k}.csv", index=False)
    recip.to_parquet(out_root / f"reciprocal_top_{top_k}.parquet", index=False)
    recip.to_csv(out_root / f"reciprocal_top_{top_k}.csv", index=False)

    table = pd.DataFrame(
        [
            {
                "method": "cosine",
                "recall@1": metrics["cosine_similarity"]["recall_at_1"],
                "recall@5": metrics["cosine_similarity"]["recall_at_5"],
                "recall@10": metrics["cosine_similarity"]["recall_at_10"],
                "mrr": metrics["cosine_similarity"]["mrr"],
                **{f"jaccard@{k}": jacc_forward.get(f"mean_go_jaccard_at_{k}", 0.0) for k in jaccard_ks},
            },
            {
                "method": f"reciprocal_k{reciprocal_k}",
                "recall@1": metrics[rec_key]["recall_at_1"],
                "recall@5": metrics[rec_key]["recall_at_5"],
                "recall@10": metrics[rec_key]["recall_at_10"],
                "mrr": metrics[rec_key]["mrr"],
                **{f"jaccard@{k}": jacc_recip.get(f"mean_go_jaccard_at_{k}", 0.0) for k in jaccard_ks},
            },
        ]
    )
    table.to_csv(out_root / "metrics_summary.csv", index=False)
    table.to_parquet(out_root / "metrics_summary.parquet", index=False)
    LOGGER.info("Wrote benchmark outputs to %s", out_root)


if __name__ == "__main__":
    main()
