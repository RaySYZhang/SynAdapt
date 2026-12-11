#!/usr/bin/env python3
"""Post-hoc Biological & Pharmacological Discussion Analysis Suite for SynAdapt.

Strictly read-only on existing 3-seed evaluation outputs (`predictions_test.csv.gz`).
Zero model retraining, zero GPU requirement, zero external dataset downloads.

Analyses implemented:
  B1: Cancer Tissue-Lineage & Unseen Cell-Line Stratification (Biological FiLM Attribution)
  B2: Context-Dependent Synergy/Antagonism Polarity Reversal Across Unseen Cell Lines
  B3: Wet-Lab Screening Enrichment Translation, Top Unseen Case Studies & DrugComb Gray-Zone Recovery
  B4: Drug-Level Orthogonal LLM Semantic Gain Profile & Uncertainty-Guided Wet-Lab Abstention (Risk-Coverage)
"""

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bio_metrics_utils import average_precision_np, roc_auc_np, top_k_enrichment, top_n_hits
from tissue_mapping import map_cell_to_tissue

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

DATASET_LABELS = {
    "almanac_cosmic": "ALMANAC-COSMIC",
    "oneil_cosmic": "ONEIL-COSMIC",
    "drugcomb": "DrugComb",
    "drugcomb": "DrugComb",
}


def detect_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def load_dataset_predictions(run_dir: Path, ds_folder: str) -> pd.DataFrame:
    """Load all unit predictions_test.csv.gz for a dataset into one annotated DataFrame."""
    pattern = str(run_dir / ds_folder / "units" / "*" / "*" / "predictions_test.csv.gz")
    files = sorted(glob.glob(pattern))
    if not files:
        return pd.DataFrame()
    frames = []
    for fp in files:
        p = Path(fp)
        seed = p.parent.name
        split = p.parent.parent.name
        mode = "cell" if split.startswith("cell") else "drug"
        df = pd.read_csv(fp, low_memory=False)
        df["split"] = split
        df["seed"] = int(seed) if seed.isdigit() else seed
        df["eval_mode"] = mode
        df["dataset"] = DATASET_LABELS.get(ds_folder, ds_folder)
        frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    # Normalize optional arm column aliases
    col_full = detect_col(full, ["prob_synadapt_full", "prob_synadapt_full"])
    col_nollm = detect_col(full, ["prob_synadapt_no_llm", "prob_synadapt_no_llm"])
    col_shuf = detect_col(full, ["prob_synadapt_shuffle_llm", "prob_synadapt_shuffle_llm"])
    col_dir = detect_col(full, ["prob_synadapt_direct", "prob_synadapt_direct"])
    if col_full and "prob_full" not in full.columns:
        full["prob_full"] = full[col_full]
    if col_nollm and "prob_no_llm" not in full.columns:
        full["prob_no_llm"] = full[col_nollm]
    if col_shuf and "prob_shuffle_llm" not in full.columns:
        full["prob_shuffle_llm"] = full[col_shuf]
    if col_dir and "prob_direct" not in full.columns:
        full["prob_direct"] = full[col_dir]
    # Canonical unordered drug pair key
    d1 = full["drug1_key"].astype(str)
    d2 = full["drug2_key"].astype(str)
    full["pair_key"] = np.where(d1 <= d2, d1 + " + " + d2, d2 + " + " + d1)
    full["tissue"] = full["cell_line"].astype(str).map(map_cell_to_tissue)
    return full


# ---------------------------------------------------------------------------
# B1: Tissue-Lineage & Unseen Cell-Line Stratification
# ---------------------------------------------------------------------------
def run_exp_b1_tissue_stratification(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cell_df = df[(df["eval_mode"] == "cell") & (df["class_mask"] > 0.5)].copy()
    if cell_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Average predictions per (dataset, cell_line, row_id) across seeds for clean cell-level scoring,
    # and also compute per-seed metrics then average across seeds (aligned with formal protocol)
    cell_rows = []
    for (ds, cell, tissue), g in cell_df.groupby(["dataset", "cell_line", "tissue"]):
        ap_syn_list, ap_base_list, auroc_syn_list, ef5_syn_list, ef5_base_list = [], [], [], [], []
        for seed, gs in g.groupby("seed"):
            y = gs["label"].to_numpy(dtype=np.int64)
            if y.sum() == 0 or y.sum() == len(y):
                continue
            s_syn = gs["score"].to_numpy(dtype=np.float64)
            s_base = gs["base_score"].to_numpy(dtype=np.float64)
            ap_syn_list.append(average_precision_np(y, s_syn))
            ap_base_list.append(average_precision_np(y, s_base))
            auroc_syn_list.append(roc_auc_np(y, s_syn))
            ef5_syn_list.append(top_k_enrichment(y, s_syn, 0.05)["enrichment_factor"])
            ef5_base_list.append(top_k_enrichment(y, s_base, 0.05)["enrichment_factor"])
        if not ap_syn_list:
            continue
        n_samples = int(len(g) / max(1, g["seed"].nunique()))
        pos_rate = float(g["label"].mean())
        cell_rows.append({
            "dataset": ds,
            "cell_line": cell,
            "tissue": tissue,
            "n_samples_per_seed": n_samples,
            "pos_rate": round(pos_rate, 5),
            "synadapt_ap": round(float(np.mean(ap_syn_list)), 4),
            "base_ap": round(float(np.mean(ap_base_list)), 4),
            "delta_ap_vs_base": round(float(np.mean(ap_syn_list) - np.mean(ap_base_list)), 4),
            "synadapt_auroc": round(float(np.mean(auroc_syn_list)), 4),
            "synadapt_ef5": round(float(np.mean(ef5_syn_list)), 2),
            "base_ef5": round(float(np.mean(ef5_base_list)), 2),
            "mean_beta_regime": round(float(g["beta_regime_full"].mean()), 4) if "beta_regime_full" in g else np.nan,
            "mean_w_M": round(float(g["w_M_full"].mean()), 4) if "w_M_full" in g else np.nan,
            "mean_w_L": round(float(g["w_L_full"].mean()), 4) if "w_L_full" in g else np.nan,
        })
    per_cell = pd.DataFrame(cell_rows).sort_values(["dataset", "delta_ap_vs_base"], ascending=[True, False])

    if per_cell.empty:
        return per_cell, pd.DataFrame()

    per_tissue = (
        per_cell.groupby(["dataset", "tissue"], as_index=False)
        .agg(
            n_cell_lines=("cell_line", "nunique"),
            mean_pos_rate=("pos_rate", "mean"),
            mean_synadapt_ap=("synadapt_ap", "mean"),
            mean_base_ap=("base_ap", "mean"),
            mean_delta_ap=("delta_ap_vs_base", "mean"),
            win_rate_vs_base=("delta_ap_vs_base", lambda s: float((s > 0).mean())),
            mean_synadapt_ef5=("synadapt_ef5", "mean"),
            mean_beta_regime=("mean_beta_regime", "mean"),
        )
        .sort_values(["dataset", "mean_delta_ap"], ascending=[True, False])
    )
    for c in ["mean_pos_rate", "mean_synadapt_ap", "mean_base_ap", "mean_delta_ap", "win_rate_vs_base", "mean_beta_regime"]:
        per_tissue[c] = per_tissue[c].round(4)
    per_tissue["mean_synadapt_ef5"] = per_tissue["mean_synadapt_ef5"].round(2)
    return per_cell, per_tissue


# ---------------------------------------------------------------------------
# B2: Context-Dependent Synergy/Antagonism Polarity Reversal Across Cell Lines
# ---------------------------------------------------------------------------
def run_exp_b2_context_reversal(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Identify drug pairs that flip between strong synergy and non-synergy across unseen cell lines,
    and quantify how much better SynAdapt (with Bilinear FiLM) resolves cell-context reversal vs BaseTower."""
    cell_df = df[(df["eval_mode"] == "cell") & (df["class_mask"] > 0.5)].copy()
    if cell_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Aggregate 3-seed mean predictions per (dataset, pair_key, cell_line)
    agg = (
        cell_df.groupby(["dataset", "pair_key", "cell_line", "tissue"], as_index=False)
        .agg(
            label=("label", "first"),
            loewe=("loewe", "mean"),
            score=("score", "mean"),
            base_score=("base_score", "mean"),
            beta_regime=("beta_regime_full", "mean") if "beta_regime_full" in cell_df else ("score", "mean"),
            epistemic_sd=("epistemic_sd_full", "mean") if "epistemic_sd_full" in cell_df else ("score", "std"),
        )
    )

    pair_rows = []
    for (ds, pair), g in agg.groupby(["dataset", "pair_key"]):
        n_cells = len(g)
        n_pos = int(g["label"].sum())
        n_neg = n_cells - n_pos
        # Context-dependent pair: tested in >= 8 unseen cell lines, with both synergistic (>=2) and non-synergistic (>=2) outcomes
        if n_cells < 8 or n_pos < 2 or n_neg < 2:
            continue
        y = g["label"].to_numpy(dtype=np.int64)
        s_syn = g["score"].to_numpy(dtype=np.float64)
        s_base = g["base_score"].to_numpy(dtype=np.float64)
        auc_syn = roc_auc_np(y, s_syn)
        auc_base = roc_auc_np(y, s_base)
        ap_syn = average_precision_np(y, s_syn)
        ap_base = average_precision_np(y, s_base)
        loewe_span = float(g["loewe"].max() - g["loewe"].min())
        top_pos_cell = g.loc[g["loewe"].idxmax(), "cell_line"]
        top_pos_tissue = g.loc[g["loewe"].idxmax(), "tissue"]
        top_neg_cell = g.loc[g["loewe"].idxmin(), "cell_line"]
        top_neg_tissue = g.loc[g["loewe"].idxmin(), "tissue"]
        pair_rows.append({
            "dataset": ds,
            "pair_key": pair,
            "n_unseen_cells": n_cells,
            "n_synergistic_cells": n_pos,
            "n_nonsynergistic_cells": n_neg,
            "synergy_score_span": round(loewe_span, 2),
            "synadapt_pair_auroc": round(auc_syn, 4),
            "base_pair_auroc": round(auc_base, 4),
            "delta_auroc": round(auc_syn - auc_base, 4),
            "synadapt_pair_ap": round(ap_syn, 4),
            "base_pair_ap": round(ap_base, 4),
            "delta_ap": round(ap_syn - ap_base, 4),
            "max_synergy_cell": f"{top_pos_cell} ({top_pos_tissue})",
            "min_synergy_cell": f"{top_neg_cell} ({top_neg_tissue})",
            "max_loewe": round(float(g["loewe"].max()), 2),
            "min_loewe": round(float(g["loewe"].min()), 2),
        })

    pair_df = pd.DataFrame(pair_rows)
    if pair_df.empty:
        return pair_df, pd.DataFrame()
    pair_df = pair_df.sort_values(["dataset", "delta_ap"], ascending=[True, False])

    summary_df = (
        pair_df.groupby("dataset", as_index=False)
        .agg(
            n_context_dependent_pairs=("pair_key", "count"),
            mean_synadapt_pair_auroc=("synadapt_pair_auroc", "mean"),
            mean_base_pair_auroc=("base_pair_auroc", "mean"),
            mean_delta_auroc=("delta_auroc", "mean"),
            mean_synadapt_pair_ap=("synadapt_pair_ap", "mean"),
            mean_base_pair_ap=("base_pair_ap", "mean"),
            mean_delta_ap=("delta_ap", "mean"),
            pct_pairs_synadapt_wins_ap=("delta_ap", lambda s: float((s > 0).mean())),
        )
    )
    for c in summary_df.columns:
        if c not in ("dataset", "n_context_dependent_pairs"):
            summary_df[c] = summary_df[c].round(4)
    return pair_df, summary_df


# ---------------------------------------------------------------------------
# B3: Wet-Lab Enrichment Translation, Top Unseen Cases & DrugComb Gray-Zone Recovery
# ---------------------------------------------------------------------------
def run_exp_b3_enrichment_and_cases(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # 3A: Enrichment factor & Hit-Rate translation table across datasets and eval modes
    enrich_rows = []
    for (ds, mode), g in df[df["class_mask"] > 0.5].groupby(["dataset", "eval_mode"]):
        for frac in [0.01, 0.02, 0.05, 0.10]:
            syn_hr, syn_ef, syn_rec, base_hr, base_ef = [], [], [], [], []
            for (split, seed), gu in g.groupby(["split", "seed"]):
                y = gu["label"].to_numpy(dtype=np.int64)
                if y.sum() == 0:
                    continue
                r_syn = top_k_enrichment(y, gu["score"].to_numpy(dtype=np.float64), frac)
                r_base = top_k_enrichment(y, gu["base_score"].to_numpy(dtype=np.float64), frac)
                syn_hr.append(r_syn["hit_rate"])
                syn_ef.append(r_syn["enrichment_factor"])
                syn_rec.append(r_syn["recall"])
                base_hr.append(r_base["hit_rate"])
                base_ef.append(r_base["enrichment_factor"])
            if not syn_hr:
                continue
            enrich_rows.append({
                "dataset": ds,
                "eval_mode": "Cell-OOD" if mode == "cell" else "Drug-OOD",
                "top_pct": f"Top-{int(frac*100)}%",
                "baseline_prevalence": round(float(g["label"].mean()), 4),
                "synadapt_hit_rate": round(float(np.mean(syn_hr)), 4),
                "base_hit_rate": round(float(np.mean(base_hr)), 4),
                "synadapt_enrichment_factor": round(float(np.mean(syn_ef)), 2),
                "base_enrichment_factor": round(float(np.mean(base_ef)), 2),
                "synadapt_recall": round(float(np.mean(syn_rec)), 4),
            })
    enrich_df = pd.DataFrame(enrich_rows)

    # 3B: Top-20 High-Confidence Unseen Synergistic Cases & "Rescue Cases" (SynAdapt high, BaseTower missed)
    case_rows = []
    for (ds, mode), g in df[df["class_mask"] > 0.5].groupby(["dataset", "eval_mode"]):
        agg = (
            g.groupby(["dataset", "eval_mode", "pair_key", "cell_line", "tissue"], as_index=False)
            .agg(
                label=("label", "first"),
                loewe=("loewe", "mean"),
                drug_ood_mode=("drug_ood_mode", "first") if "drug_ood_mode" in g else ("eval_mode", "first"),
                score=("score", "mean"),
                base_score=("base_score", "mean"),
                regression_score=("regression_score", "mean") if "regression_score" in g else ("loewe", "mean"),
                w_M=("w_M_full", "mean") if "w_M_full" in g else ("score", "mean"),
                w_L=("w_L_full", "mean") if "w_L_full" in g else ("score", "mean"),
                beta_regime=("beta_regime_full", "mean") if "beta_regime_full" in g else ("score", "mean"),
                epistemic_sd=("epistemic_sd_full", "mean") if "epistemic_sd_full" in g else ("score", "std"),
            )
        )
        agg["score_gain_vs_base"] = agg["score"] - agg["base_score"]
        # Top-15 highest-confidence true-positive unseen synergies
        tp = agg[agg["label"] == 1].sort_values("score", ascending=False).head(15).copy()
        tp["case_category"] = "Top_HighConf_TrueSynergy"
        # Top-10 rescue cases (true positive where SynAdapt dramatically rescues BaseTower)
        rescue = agg[agg["label"] == 1].sort_values("score_gain_vs_base", ascending=False).head(10).copy()
        rescue["case_category"] = "Top_Rescue_vs_BaseTower"
        case_rows.append(pd.concat([tp, rescue], ignore_index=True))
    cases_df = pd.concat(case_rows, ignore_index=True) if case_rows else pd.DataFrame()
    if not cases_df.empty:
        for c in ["loewe", "score", "base_score", "regression_score", "w_M", "w_L", "beta_regime", "epistemic_sd", "score_gain_vs_base"]:
            if c in cases_df.columns:
                cases_df[c] = cases_df[c].round(4)

    # 3C: DrugComb 67.4% Masked Gray-Zone High-Confidence Repurposing / Rescue Candidates
    gray = df[(df["class_mask"] <= 0.5)].copy()
    gray_df = pd.DataFrame()
    if not gray.empty:
        g_agg = (
            gray.groupby(["dataset", "eval_mode", "pair_key", "cell_line", "tissue"], as_index=False)
            .agg(
                observed_loewe=("loewe", "mean"),
                synadapt_prob=("score", "mean"),
                base_prob=("base_score", "mean"),
                pred_reg_score=("regression_score", "mean") if "regression_score" in gray else ("loewe", "mean"),
                epistemic_sd=("epistemic_sd_full", "mean") if "epistemic_sd_full" in gray else ("score", "std"),
                beta_regime=("beta_regime_full", "mean") if "beta_regime_full" in gray else ("score", "mean"),
            )
        )
        # Filter to low-uncertainty (below median epistemic_sd) and rank by synadapt_prob
        med_sd = float(g_agg["epistemic_sd"].median()) if len(g_agg) else 1.0
        g_low_unc = g_agg[g_agg["epistemic_sd"] <= med_sd].sort_values("synadapt_prob", ascending=False).head(30).copy()
        for c in ["observed_loewe", "synadapt_prob", "base_prob", "pred_reg_score", "epistemic_sd", "beta_regime"]:
            g_low_unc[c] = g_low_unc[c].round(4)
        gray_df = g_low_unc

    return enrich_df, cases_df, gray_df


# ---------------------------------------------------------------------------
# B4: Drug-Level Orthogonal LLM Semantic Gain & Uncertainty Risk-Coverage Curve
# ---------------------------------------------------------------------------
def run_exp_b4_llm_and_uncertainty(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # 4A: Drug-level orthogonal LLM semantic gain on Drug-OOD splits
    llm_rows = []
    has_llm_cols = all(c in df.columns for c in ["prob_full", "prob_no_llm", "prob_shuffle_llm"])
    drug_df = df[(df["eval_mode"] == "drug") & (df["class_mask"] > 0.5)].copy()
    if has_llm_cols and not drug_df.empty:
        # Stack drug1_key and drug2_key so every drug's unseen Drug-OOD instances are evaluated
        d1 = drug_df.rename(columns={"drug1_key": "focus_drug"})
        d2 = drug_df.rename(columns={"drug2_key": "focus_drug"})
        stacked = pd.concat([d1, d2], ignore_index=True)
        for (ds, drug), g in stacked.groupby(["dataset", "focus_drug"]):
            y = g["label"].to_numpy(dtype=np.int64)
            if len(y) < 30 or y.sum() < 3 or y.sum() == len(y):
                continue
            ap_full = average_precision_np(y, g["prob_full"].to_numpy(dtype=np.float64))
            ap_nollm = average_precision_np(y, g["prob_no_llm"].to_numpy(dtype=np.float64))
            ap_shuf = average_precision_np(y, g["prob_shuffle_llm"].to_numpy(dtype=np.float64))
            llm_rows.append({
                "dataset": ds,
                "drug_key": drug,
                "n_eval_rows": len(y),
                "n_pos_rows": int(y.sum()),
                "ap_full": round(ap_full, 4),
                "ap_no_llm": round(ap_nollm, 4),
                "ap_shuffle_llm": round(ap_shuf, 4),
                "delta_vs_no_llm": round(ap_full - ap_nollm, 4),
                "delta_vs_shuffle": round(ap_full - ap_shuf, 4),
                "true_semantic_gain": bool((ap_full > ap_nollm) and (ap_full > ap_shuf)),
                "mean_w_L": round(float(g["w_L_full"].mean()), 4) if "w_L_full" in g else np.nan,
                "mean_w_M": round(float(g["w_M_full"].mean()), 4) if "w_M_full" in g else np.nan,
            })
    llm_drug_df = pd.DataFrame(llm_rows)
    if not llm_drug_df.empty:
        llm_drug_df = llm_drug_df.sort_values(["dataset", "delta_vs_no_llm"], ascending=[True, False])

    # 4B: Uncertainty-Guided Wet-Lab Abstention (Risk-Coverage Curve)
    rc_rows = []
    if "epistemic_sd_full" in df.columns:
        valid = df[df["class_mask"] > 0.5].copy()
        for (ds, mode), g in valid.groupby(["dataset", "eval_mode"]):
            for cov in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
                ap_list, p5_list, ef5_list = [], [], []
                for (split, seed), gu in g.groupby(["split", "seed"]):
                    cutoff = np.quantile(gu["epistemic_sd_full"].to_numpy(dtype=np.float64), cov)
                    sub = gu[gu["epistemic_sd_full"] <= cutoff]
                    y = sub["label"].to_numpy(dtype=np.int64)
                    if len(y) < 10 or y.sum() == 0 or y.sum() == len(y):
                        continue
                    s = sub["score"].to_numpy(dtype=np.float64)
                    ap_list.append(average_precision_np(y, s))
                    e5 = top_k_enrichment(y, s, 0.05)
                    p5_list.append(e5["hit_rate"])
                    ef5_list.append(e5["enrichment_factor"])
                if not ap_list:
                    continue
                rc_rows.append({
                    "dataset": ds,
                    "eval_mode": "Cell-OOD" if mode == "cell" else "Drug-OOD",
                    "coverage": cov,
                    "abstained_pct": int(round((1.0 - cov) * 100)),
                    "mean_ap": round(float(np.mean(ap_list)), 4),
                    "mean_p5": round(float(np.mean(p5_list)), 4),
                    "mean_ef5": round(float(np.mean(ef5_list)), 2),
                })
    rc_df = pd.DataFrame(rc_rows)
    return llm_drug_df, rc_df


# ---------------------------------------------------------------------------
# Publication-Grade Preview Figures
# ---------------------------------------------------------------------------
def plot_bio_figures(per_tissue: pd.DataFrame, pair_summary: pd.DataFrame, rc_df: pd.DataFrame, out_dir: Path):
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig S1: Tissue-Lineage Delta AP vs BaseTower
    if not per_tissue.empty:
        datasets = list(per_tissue["dataset"].unique())
        fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4.6), squeeze=False)
        for ax, ds in zip(axes[0], datasets):
            sub = per_tissue[per_tissue["dataset"] == ds].sort_values("mean_delta_ap", ascending=True)
            colors = ["#2563EB" if v >= 0 else "#94A3B8" for v in sub["mean_delta_ap"]]
            ax.barh(sub["tissue"], sub["mean_delta_ap"], color=colors, edgecolor="#1E293B", linewidth=0.5, height=0.65)
            ax.axvline(0, color="#0F172A", linewidth=0.8)
            ax.set_title(f"{ds}\nCell-OOD $\\Delta$AP (SynAdapt vs. BaseTower)", fontsize=10, fontweight="bold")
            ax.set_xlabel("Mean $\\Delta$AP Across Unseen Cell Lines", fontsize=9)
            for i, (val, n_c) in enumerate(zip(sub["mean_delta_ap"], sub["n_cell_lines"])):
                offset = 0.002 if val >= 0 else -0.002
                ha = "left" if val >= 0 else "right"
                ax.text(val + offset, i, f"{val:+.3f} (n={n_c})", va="center", ha=ha, fontsize=7.5)
        plt.tight_layout()
        fig.savefig(fig_dir / "fig_bio_B1_tissue_stratification.png", bbox_inches="tight")
        plt.close(fig)

    # Fig S2: Risk-Coverage Curve (Uncertainty-Guided Abstention)
    if not rc_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        palette = {"ALMANAC-COSMIC": "#2563EB", "ONEIL-COSMIC": "#0D9488", "DrugComb": "#D97706"}
        for ax, mode in zip(axes, ["Cell-OOD", "Drug-OOD"]):
            sub_m = rc_df[rc_df["eval_mode"] == mode]
            for ds, g in sub_m.groupby("dataset"):
                g = g.sort_values("coverage", ascending=False)
                ax.plot(g["coverage"] * 100, g["mean_ap"], marker="o", linewidth=2.0,
                        label=ds, color=palette.get(ds, "#334155"))
            ax.invert_xaxis()
            ax.set_title(f"{mode}: Uncertainty-Guided Abstention ($\\sigma_{{epi}}$)", fontsize=10.5, fontweight="bold")
            ax.set_xlabel("Retained Prediction Coverage (%)", fontsize=9.5)
            ax.set_ylabel("Average Precision (AP)", fontsize=9.5)
            ax.legend(frameon=True, fontsize=8.5)
        plt.tight_layout()
        fig.savefig(fig_dir / "fig_bio_B4_uncertainty_risk_coverage.png", bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Markdown Executive Summary for Manuscript Integration
# ---------------------------------------------------------------------------
def write_markdown_summary(
    out_dir: Path,
    per_cell: pd.DataFrame,
    per_tissue: pd.DataFrame,
    pair_summary: pd.DataFrame,
    enrich_df: pd.DataFrame,
    cases_df: pd.DataFrame,
    gray_df: pd.DataFrame,
    llm_drug_df: pd.DataFrame,
    rc_df: pd.DataFrame,
):
    lines = ["# SynAdapt 生物与药理讨论补充实验自动汇总报告", ""]

    lines.append("## B1. 跨癌种谱系与未见细胞系分层增益（药理环境适配归因）")
    if not per_tissue.empty:
        lines.append(per_tissue.to_markdown(index=False))
        overall_win = float((per_cell["delta_ap_vs_base"] > 0).mean()) if not per_cell.empty else 0.0
        lines.append(f"\n- 全部未见细胞系层面，SynAdapt 超越冻结基础塔的胜率：**{overall_win*100:.1f}%**（共 {len(per_cell)} 株-队列评估）。\n")
    else:
        lines.append("- 未检测到有效 Cell-OOD 预测数据。\n")

    lines.append("## B2. 同一药对跨肿瘤微环境“协同/拮抗极性反转”分辨力")
    if not pair_summary.empty:
        lines.append(pair_summary.to_markdown(index=False))
        lines.append("")
    else:
        lines.append("- 未检测到满足反转门槛（>=8 株未见细胞、正负各 >=2）的药对。\n")

    lines.append("## B3. 湿实验早期富集倍数与高置信未见协同组合")
    if not enrich_df.empty:
        lines.append(enrich_df[enrich_df["top_pct"].isin(["Top-1%", "Top-5%"])].to_markdown(index=False))
        lines.append("")
    if not cases_df.empty:
        lines.append("### Top 高置信真阳性未见组合预览（每库前 5 条，完整列表见 `B3_top_unseen_cases.csv`）")
        preview = cases_df[cases_df["case_category"] == "Top_HighConf_TrueSynergy"].groupby(["dataset", "eval_mode"]).head(3)
        cols = [c for c in ["dataset", "eval_mode", "pair_key", "cell_line", "tissue", "loewe", "score", "base_score", "epistemic_sd"] if c in preview.columns]
        lines.append(preview[cols].to_markdown(index=False))
        lines.append("")
    if not gray_df.empty:
        lines.append(f"### DrugComb 67.4% 掩码灰区低不确定性高潜能候选（共导出 {len(gray_df)} 条至 `B3_drugcomb_grayzone_candidates.csv`）")
        lines.append(gray_df.head(10).to_markdown(index=False))
        lines.append("")

    lines.append("## B4. 药物级正交 LLM 语义增量与认知不确定性湿实验风控")
    if not llm_drug_df.empty:
        for ds, g in llm_drug_df.groupby("dataset"):
            n_true = int(g["true_semantic_gain"].sum())
            lines.append(f"- **{ds}**：评估 {len(g)} 种药物，其中 **{n_true} 种（{n_true/len(g)*100:.1f}%）** 同时满足 `Full > No_LLM` 且 `Full > Shuffle_LLM`（正交文本净正向增益）。")
        lines.append("")
    if not rc_df.empty:
        lines.append("### 认知不确定性 ($\\sigma_{\\text{epi}}$) 拒识 Risk-Coverage 曲线汇总（100% vs. 70% vs. 50% 覆盖率）")
        sub_rc = rc_df[rc_df["coverage"].isin([1.0, 0.7, 0.5])]
        lines.append(sub_rc.to_markdown(index=False))
        lines.append("")

    (out_dir / "BIO_DISCUSSION_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="SynAdapt Biological & Pharmacological Discussion Analysis (Read-Only CPU)")
    parser.add_argument("--run-dir", required=True, help="Path to completed SynAdapt formal run directory containing dataset folders")
    parser.add_argument("--out-dir", required=True, help="Output directory for CSV tables, Markdown summary, and figures")
    parser.add_argument("--datasets", default="almanac_cosmic,oneil_cosmic,drugcomb,drugcomb",
                        help="Comma-separated dataset folder names to scan")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    found_ds = []
    for ds_folder in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        if (run_dir / ds_folder / "units").exists():
            df_ds = load_dataset_predictions(run_dir, ds_folder)
            if not df_ds.empty:
                frames.append(df_ds)
                found_ds.append((ds_folder, len(df_ds)))
                print(f"[LOAD] {ds_folder}: {len(df_ds):,} test prediction rows loaded.")

    if not frames:
        raise FileNotFoundError(f"No predictions_test.csv.gz found under {run_dir}. Check --run-dir path.")

    full_df = pd.concat(frames, ignore_index=True)

    # Run B1 - B4
    per_cell, per_tissue = run_exp_b1_tissue_stratification(full_df)
    pair_df, pair_summary = run_exp_b2_context_reversal(full_df)
    enrich_df, cases_df, gray_df = run_exp_b3_enrichment_and_cases(full_df)
    llm_drug_df, rc_df = run_exp_b4_llm_and_uncertainty(full_df)

    # Save CSVs
    if not per_cell.empty:
        per_cell.to_csv(out_dir / "B1_per_cell_line_stratification.csv", index=False)
    if not per_tissue.empty:
        per_tissue.to_csv(out_dir / "B1_per_tissue_lineage_summary.csv", index=False)
    if not pair_df.empty:
        pair_df.to_csv(out_dir / "B2_context_reversal_pairs.csv", index=False)
    if not pair_summary.empty:
        pair_summary.to_csv(out_dir / "B2_context_reversal_summary.csv", index=False)
    if not enrich_df.empty:
        enrich_df.to_csv(out_dir / "B3_wetlab_enrichment_translation.csv", index=False)
    if not cases_df.empty:
        cases_df.to_csv(out_dir / "B3_top_unseen_cases.csv", index=False)
    if not gray_df.empty:
        gray_df.to_csv(out_dir / "B3_drugcomb_grayzone_candidates.csv", index=False)
    if not llm_drug_df.empty:
        llm_drug_df.to_csv(out_dir / "B4_drug_level_llm_semantic_gain.csv", index=False)
    if not rc_df.empty:
        rc_df.to_csv(out_dir / "B4_uncertainty_risk_coverage.csv", index=False)

    # Generate figures & Markdown summary
    plot_bio_figures(per_tissue, pair_summary, rc_df, out_dir)
    write_markdown_summary(out_dir, per_cell, per_tissue, pair_summary, enrich_df, cases_df, gray_df, llm_drug_df, rc_df)

    meta = {
        "run_dir": str(run_dir),
        "datasets_loaded": [{"folder": f, "rows": n} for f, n in found_ds],
        "status": "COMPLETED",
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Biological & pharmacological discussion analysis written to {out_dir}")


if __name__ == "__main__":
    main()
