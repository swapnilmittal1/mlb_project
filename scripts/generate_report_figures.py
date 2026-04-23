"""Generate the five final report figures from benchmark outputs on disk.

Outputs PNG (200 dpi) under data/processed/final_report_bundle/figures/ by default.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io import ensure_dir


def _rc():
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "figure.dpi": 120,
        }
    )


def fig1_cross_species(cross_path: Path, out: Path) -> None:
    df = pd.read_csv(cross_path)
    pairs = df["pair_name"].tolist()
    # BLAST, ESM (cosine), best hybrid
    x = np.arange(len(pairs))
    w = 0.25
    blast = df["blast_r10"].to_numpy()
    esm = df["cosine_r10"].to_numpy()
    hyb = df["best_hybrid_r10"].to_numpy()

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(x - w, blast, w, label="BLAST (R@10)", color="#1f77b4")
    ax.bar(x, esm, w, label="ESM (cosine R@10)", color="#ff7f0e")
    ax.bar(x + w, hyb, w, label="Best hybrid (R@10)", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [p.replace("human_", "H. sapiens → ") for p in pairs],
        rotation=12,
        ha="right",
    )
    ax.set_ylabel("Recall@10")
    ax.set_ylim(0, 1.05)
    ax.set_title("Cross-species benchmark performance")
    ax.axhline(1.0, color="#cccccc", linestyle="--", linewidth=1, zorder=0)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig2_identity_stratified(stratified_path: Path, out: Path) -> None:
    """Human–yeast only: BLAST vs ESM R@10 per identity bin (no bin where ESM > BLAST)."""
    s = pd.read_csv(stratified_path)
    s = s[s["method"].isin(["blastp", "cosine"])]
    bins_order = ["<30%", "30-50%", ">50%"]
    s["identity_bin"] = pd.Categorical(s["identity_bin"], categories=bins_order, ordered=True)
    s = s.sort_values(["identity_bin", "method"])
    b_df = s[s["method"] == "blastp"].set_index("identity_bin")
    c_df = s[s["method"] == "cosine"].set_index("identity_bin")

    x = np.arange(len(bins_order))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(
        x - w / 2,
        [b_df.loc[b, "recall@10"] for b in bins_order],
        w,
        label="BLAST (R@10)",
        color="#1f77b4",
    )
    ax.bar(
        x + w / 2,
        [c_df.loc[b, "recall@10"] for b in bins_order],
        w,
        label="ESM / cosine (R@10)",
        color="#ff7f0e",
    )
    for i, b in enumerate(bins_order):
        br, cr = b_df.loc[b, "recall@10"], c_df.loc[b, "recall@10"]
        ax.annotate(
            f"Δ={br - cr:+.2f}",
            xy=(i, max(br, cr) + 0.02),
            ha="center",
            fontsize=8,
            color="#444444",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([b + " id" for b in bins_order])
    ax.set_ylabel("Recall@10 (human–yeast pilot)")
    ax.set_ylim(0, 1.08)
    ax.set_title("Sequence identity vs retrieval (ESM does not overtake BLAST in any bin)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig3_hybrid_improvement(cross_path: Path, out: Path) -> None:
    row = pd.read_csv(cross_path)
    row = row[row["pair_name"] == "human_yeast"].iloc[0]
    before = float(row["cosine_r10"])
    after = float(row["best_hybrid_r10"])
    blast = float(row["blast_r10"])

    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    labels = ["ESM (before)", "Best hybrid (after)", "BLAST (reference)"]
    vals = [before, after, blast]
    colors = ["#ff7f0e", "#2ca02c", "#1f77b4"]
    x = np.arange(3)
    ax.bar(x, vals, color=colors, width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Recall@10 (human–yeast)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Hybrid pipeline closes most of the ESM–BLAST gap")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig4_coverage_tradeoff(cov_path: Path, out: Path) -> None:
    t = pd.read_csv(cov_path)
    t = t.replace("", np.nan)
    # focus on key families
    mkeep = t["method_group"].isin(["reciprocal", "cosine", "blastp"])
    sub = t.loc[mkeep, ["method", "method_group", "query_coverage", "recall@10"]].copy()
    sub = sub.dropna(subset=["query_coverage", "recall@10"])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for grp, g in sub.groupby("method_group"):
        color = {"reciprocal": "#9467bd", "cosine": "#ff7f0e", "blastp": "#1f77b4"}.get(grp, "#7f7f7f")
        ax.scatter(
            g["query_coverage"],
            g["recall@10"],
            label=grp,
            s=24,
            alpha=0.75,
            c=color,
            edgecolor="white",
            linewidth=0.3,
        )
    ax.set_xlabel("Query coverage (fraction of queries with ≥1 hit)")
    ax.set_ylabel("Recall@10")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.set_title("Coverage vs performance (reciprocal best-effort, BLAST/ESM full pool)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig5_go_similarity(resnik_path: Path, jaccard_sources: dict[str, float], out: Path) -> None:
    g = pd.read_csv(resnik_path)
    g = g[g["metric"] == "resnik"]
    want = {
        "BLAST (blastp)": "blastp",
        "ESM (cosine)": "cosine",
        "Hybrid (rank fusion α=0.7)": "rank_fusion_alpha0p7",
        "Reciprocal (k=10)": "reciprocal",
    }
    r10: dict[str, float] = {}
    for disp, m in want.items():
        r = g.loc[g["method"] == m, "go_resnik@10"]
        r10[disp] = float(r.iloc[0]) if len(r) else float("nan")

    display_order = list(want.keys())
    resnik_vals = [r10[k] for k in display_order]
    jac_vals = [jaccard_sources[want[k]] for k in display_order]

    x = np.arange(len(display_order))
    w = 0.35
    fig, ax1 = plt.subplots(figsize=(8.0, 4.2))
    ax2 = ax1.twinx()
    b1 = ax1.bar(x - w / 2, resnik_vals, w, label="GO Resnik @10", color="#8c564b", alpha=0.9)
    b2 = ax2.bar(x + w / 2, jac_vals, w, label="Jaccard @10 (GO overlap)", color="#e377c2", alpha=0.85)
    ax1.set_ylabel("Mean Resnik@10 (GO terms)")
    ax2.set_ylabel("Jaccard@10 (top prediction vs truth)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(display_order, rotation=20, ha="right")
    ax1.set_title("Semantic GO agreement remains informative despite sequence-only ranking gaps")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def jaccard_map_from_metrics(project_root: Path) -> dict[str, float]:
    """Jaccard@10 keyed by resnik `method` column names."""
    b = pd.read_csv(
        project_root
        / "data/processed/human_yeast/benchmark_results/pilot_500_2000/blast_baseline/metrics_summary.csv"
    )
    c = pd.read_csv(
        project_root
        / "data/processed/human_yeast/benchmark_results/pilot_500_2000/metrics_summary.csv"
    )
    h = pd.read_csv(
        project_root
        / "data/processed/human_yeast/benchmark_results/pilot_500_2000/hybrid_benchmark/metrics_summary.csv"
    )
    m = {
        "blastp": float(b.loc[b["method"] == "blastp", "jaccard@10"].iloc[0]),
        "cosine": float(c.loc[c["method"] == "cosine", "jaccard@10"].iloc[0]),
        "rank_fusion_alpha0p7": float(
            h.loc[h["method"] == "rank_fusion_alpha0p7", "jaccard@10"].iloc[0]
        ),
    }
    # Reciprocal: same config as in go_resnik (reciprocal k10) — from metrics
    m["reciprocal"] = float(
        c.loc[c["method"] == "reciprocal_k10", "jaccard@10"].iloc[0]
    )
    return m


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out-dir",
        default="data/processed/final_report_bundle/figures",
        help="Directory for figure PNGs",
    )
    return p.parse_args()


def main() -> None:
    _rc()
    args = parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    ensure_dir(out_dir)

    cross = PROJECT_ROOT / "data/processed/cross_pair_analysis/cross_pair_pair_summary.csv"
    strat = (
        PROJECT_ROOT
        / "data/processed/human_yeast/benchmark_results/pilot_500_2000/sequence_identity_analysis/stratified_method_metrics.csv"
    )
    cov = (
        PROJECT_ROOT
        / "data/processed/human_yeast/benchmark_results/pilot_500_2000/coverage_tradeoff_analysis/coverage_tradeoff_table.csv"
    )
    resnik = (
        PROJECT_ROOT
        / "data/processed/human_yeast/benchmark_results/pilot_500_2000/go_semantic_analysis/go_resnik_summary.csv"
    )
    jmap = jaccard_map_from_metrics(PROJECT_ROOT)

    fig1_cross_species(cross, out_dir / "fig1_cross_species_performance.png")
    fig2_identity_stratified(strat, out_dir / "fig2_identity_stratified_human_yeast.png")
    fig3_hybrid_improvement(cross, out_dir / "fig3_hybrid_improvement_human_yeast.png")
    fig4_coverage_tradeoff(cov, out_dir / "fig4_coverage_vs_recall10.png")
    fig5_go_similarity(resnik, jmap, out_dir / "fig5_go_resnik_and_jaccard.png")
    print(f"Wrote figures to {out_dir}")


if __name__ == "__main__":
    main()
    sys.exit(0)
