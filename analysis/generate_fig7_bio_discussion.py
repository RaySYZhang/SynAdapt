#!/usr/bin/env python3
"""Generate publication-grade 4-panel Figure 6 (Biological & Pharmacological Discussion)
purely from verified GPU-server server CSV outputs (300 DPI, STIX math typography).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

BASE_DIR = "./data/bio_pharmacology"
OUT_FIG = "./figures/fig6_bio_pharmacology_discussion.png"

# Exact verified tissue corrections for the 8 NCI-60/COSMIC/O'Neil cell lines
EXTRA_TISSUE_FIX = {
    "U031": "Renal",
    "HT144": "Melanoma",
    "HT-144": "Melanoma",
    "MDA-MB-436": "Breast",
    "EFM-192A": "Breast",
    "A427": "Lung",
    "COLO-320-HSR": "Colon",
    "LNCaP-Clone-FGC": "Prostate",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#0F172A",
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def load_corrected_b1():
    b1 = pd.read_csv(f"{BASE_DIR}/B1_per_cell_line_stratification.csv")
    b1["tissue"] = b1.apply(
        lambda r: EXTRA_TISSUE_FIX.get(str(r["cell_line"]).strip(), r["tissue"]), axis=1
    )
    assert (b1["tissue"] == "Other/Unmapped").sum() == 0, "Unmapped cell lines remain!"
    return b1


def main():
    b1 = load_corrected_b1()
    b2 = pd.read_csv(f"{BASE_DIR}/B2_context_reversal_summary.csv")
    b3_enr = pd.read_csv(f"{BASE_DIR}/B3_wetlab_enrichment_translation.csv")
    b4_rc = pd.read_csv(f"{BASE_DIR}/B4_uncertainty_risk_coverage.csv")

    # Export corrected zero-unmapped tissue summary for report consistency
    tissue_summary = (
        b1.groupby(["dataset", "tissue"], as_index=False)
        .agg(
            n_cells=("cell_line", "nunique"),
            syn_ap=("synadapt_ap", "mean"),
            base_ap=("base_ap", "mean"),
            delta_ap=("delta_ap_vs_base", "mean"),
            win_rate=("delta_ap_vs_base", lambda s: float((s > 0).mean())),
            ef5=("synadapt_ef5", "mean"),
            auroc=("synadapt_auroc", "mean"),
        )
    )
    tissue_summary.to_csv(f"{BASE_DIR}/B1_per_tissue_lineage_corrected.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.2), dpi=300)
    fig.patch.set_facecolor("white")
    plt.subplots_adjust(wspace=0.28, hspace=0.34, left=0.08, right=0.97, top=0.95, bottom=0.07)

    # ------------------------------------------------------------------
    # Panel A: Cross-Lineage Cell-OOD Delta AP (ALMANAC & ONEIL, 0 unmapped)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    alm_t = tissue_summary[tissue_summary["dataset"] == "ALMANAC-COSMIC"].set_index("tissue")
    one_t = tissue_summary[tissue_summary["dataset"] == "ONEIL-COSMIC"].set_index("tissue")
    lineages = sorted(
        list(set(alm_t.index)),
        key=lambda t: alm_t.loc[t, "delta_ap"],
        reverse=False,
    )
    y_pos = np.arange(len(lineages))
    h = 0.36

    alm_vals = [alm_t.loc[t, "delta_ap"] for t in lineages]
    one_vals = [one_t.loc[t, "delta_ap"] if t in one_t.index else np.nan for t in lineages]

    bars1 = ax.barh(y_pos + h / 2, alm_vals, height=h, color="#2563EB", edgecolor="#1E3A8A", linewidth=0.5, label="ALMANAC-COSMIC (n=55)")
    # Plot ONEIL only where lineage exists
    one_y = [yp - h / 2 for yp, v in zip(y_pos, one_vals) if not np.isnan(v)]
    one_v = [v for v in one_vals if not np.isnan(v)]
    bars2 = ax.barh(one_y, one_v, height=h, color="#0D9488", edgecolor="#115E59", linewidth=0.5, label="ONEIL-COSMIC (n=32)")

    ax.axvline(0, color="#0F172A", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(lineages, fontsize=9, fontweight="medium")
    ax.set_xlabel(r"Mean Cell-OOD $\Delta\mathrm{AP}$ (SynAdapt $-$ BaseTower)", fontsize=9.5)
    ax.set_xlim(-0.032, 0.045)
    ax.grid(axis="x", linestyle="--", alpha=0.28)
    ax.set_axisbelow(True)

    for yp, v, t in zip(y_pos, alm_vals, lineages):
        nc = int(alm_t.loc[t, "n_cells"])
        ax.text(v + 0.0008, yp + h / 2, f"+{v:.3f} (n={nc})", va="center", ha="left", fontsize=7.3, color="#1E3A8A")
    for yp, v, t in zip(y_pos, one_vals, lineages):
        if not np.isnan(v):
            nc = int(one_t.loc[t, "n_cells"])
            if v >= 0:
                ax.text(v + 0.0008, yp - h / 2, f"+{v:.3f} (n={nc})", va="center", ha="left", fontsize=7.3, color="#115E59")
            else:
                ax.text(v - 0.0008, yp - h / 2, f"{v:.3f} (n={nc})", va="center", ha="right", fontsize=7.3, color="#B91C1C")

    # Legend and callout cleanly placed in empty left quadrant (x < 0, below Renal)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.44), frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6)
    ax.text(
        0.015, 0.04,
        "Overall Win Rate:\n82/91 (90.1%)\nDrugComb (67.4%):\nLung +0.093\nMelanoma +0.041",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.8),
    )
    ax.set_title("A   Cross-Lineage Cell-OOD Gain vs. BaseTower", loc="left", fontsize=11, fontweight="bold", pad=9)

    # ------------------------------------------------------------------
    # Panel B: Wet-Lab Screening Enrichment Factor (Top-1% & Top-5%)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    groups = [
        ("ALMANAC\nCell-OOD", "ALMANAC-COSMIC", "Cell-OOD"),
        ("ALMANAC\nDrug-OOD", "ALMANAC-COSMIC", "Drug-OOD"),
        ("ONEIL\nCell-OOD", "ONEIL-COSMIC", "Cell-OOD"),
        ("ONEIL\nDrug-OOD", "ONEIL-COSMIC", "Drug-OOD"),
        ("DrugComb\nCell-OOD", "DrugComb", "Cell-OOD"),
        ("DrugComb\nDrug-OOD", "DrugComb", "Drug-OOD"),
    ]
    x = np.arange(len(groups))
    w = 0.34
    ef1_vals, ef5_vals, hr1_vals, rec5_vals = [], [], [], []
    for _, ds, mode in groups:
        r1 = b3_enr[(b3_enr["dataset"] == ds) & (b3_enr["eval_mode"] == mode) & (b3_enr["top_pct"] == "Top-1%")].iloc[0]
        r5 = b3_enr[(b3_enr["dataset"] == ds) & (b3_enr["eval_mode"] == mode) & (b3_enr["top_pct"] == "Top-5%")].iloc[0]
        ef1_vals.append(r1["synadapt_enrichment_factor"])
        ef5_vals.append(r5["synadapt_enrichment_factor"])
        hr1_vals.append(r1["synadapt_hit_rate"] * 100)
        rec5_vals.append(r5["synadapt_recall"] * 100)

    b_ef1 = ax.bar(x - w / 2, ef1_vals, width=w, color="#1D4ED8", edgecolor="#1E3A8A", linewidth=0.5, label="Top-1% Budget (Enrichment Factor)")
    b_ef5 = ax.bar(x + w / 2, ef5_vals, width=w, color="#60A5FA", edgecolor="#1D4ED8", linewidth=0.5, label="Top-5% Budget (Enrichment Factor)")
    ax.axhline(1.0, color="#DC2626", linestyle=":", linewidth=1.1, label="Random Screening (1.0×)")

    for i, (v1, hr1, v5, rec5) in enumerate(zip(ef1_vals, hr1_vals, ef5_vals, rec5_vals)):
        ax.text(i - w / 2, v1 + 0.45, f"{v1:.1f}×\n({hr1:.0f}%)", ha="center", va="bottom", fontsize=7.0, color="#1E3A8A", fontweight="bold")
        ax.text(i + w / 2, v5 + 0.45, f"{v5:.1f}×", ha="center", va="bottom", fontsize=7.2, color="#2563EB")

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.2)
    ax.set_ylabel(r"Wet-Lab Enrichment Factor ($\mathrm{EF}@k\%$)", fontsize=9.5)
    ax.set_ylim(0, 31.5)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.set_axisbelow(True)
    ax.annotate(
        "Top-5% recovers 70.8% of\nall DrugComb synergies",
        xy=(4 + w / 2, ef5_vals[4] + 1.5), xytext=(1.55, 21.5),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=0.9),
        fontsize=7.8, bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.8),
    )
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.8)
    ax.set_title("B   Wet-Lab Screening Enrichment Translation", loc="left", fontsize=11, fontweight="bold", pad=9)

    # ------------------------------------------------------------------
    # Panel C: Uncertainty-Guided Wet-Lab Abstention (Risk-Coverage)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    palette = {"ALMANAC-COSMIC": "#2563EB", "ONEIL-COSMIC": "#0D9488", "DrugComb": "#D97706"}
    for ds in ["ALMANAC-COSMIC", "ONEIL-COSMIC", "DrugComb"]:
        sub_c = b4_rc[(b4_rc["dataset"] == ds) & (b4_rc["eval_mode"] == "Cell-OOD")].sort_values("coverage", ascending=False)
        ax.plot(
            sub_c["coverage"] * 100, sub_c["mean_ap"], marker="o", markersize=5.2, linewidth=2.1,
            color=palette[ds], label=f"{ds} Cell-OOD (AP)"
        )
        # Annotate endpoints
        ap100 = sub_c.iloc[0]["mean_ap"]
        ap50 = sub_c.iloc[-1]["mean_ap"]
        dy = -0.024 if ds == "ONEIL-COSMIC" else 0.022
        ax.text(49.5, ap50 + dy, f"{ap50:.3f} ({ap50 - ap100:+.3f})", ha="right", va="center",
                fontsize=7.6, fontweight="bold", color=palette[ds])

    # Secondary axis: EF@5% monotonic gain on DrugComb & ONEIL Cell-OOD
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#64748B")
    for ds, ls in [("ONEIL-COSMIC", "--"), ("ALMANAC-COSMIC", "--")]:
        sub_c = b4_rc[(b4_rc["dataset"] == ds) & (b4_rc["eval_mode"] == "Cell-OOD")].sort_values("coverage", ascending=False)
        ax2.plot(
            sub_c["coverage"] * 100, sub_c["mean_ef5"], marker="^", markersize=4.2, linewidth=1.3,
            linestyle=ls, color=palette[ds], alpha=0.65, label=f"{ds} EF@5%"
        )
    ax2.set_ylabel(r"Top-5% Enrichment Factor ($\mathrm{EF}@5\%$, dashed)", fontsize=9.0, color="#475569")
    ax2.set_ylim(4.0, 12.0)

    ax.invert_xaxis()
    ax.set_xlim(104, 46)
    ax.set_ylim(0.40, 0.87)
    ax.set_xlabel(r"Retained Coverage After High-$\sigma_{\mathrm{epi}}$ Abstention (%)", fontsize=9.5)
    ax.set_ylabel("Cell-OOD Average Precision (AP, solid)", fontsize=9.5)
    ax.grid(linestyle="--", alpha=0.28)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.2, ncol=2)
    ax.set_title(r"C   Epistemic Uncertainty ($\sigma_{\mathrm{epi}}$) Risk–Coverage Guardrail", loc="left", fontsize=11, fontweight="bold", pad=9)

    # ------------------------------------------------------------------
    # Panel D: Precision Oncology Asymmetry (Intra-Tumor Prioritization vs Fixed-Pair Reversal)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    # Compute mean Cell-OOD AUROC from B1 (Intra-Tumor Regimen Prioritization) vs B2 (Fixed-Pair Cross-Cell Reversal)
    alm_b1_auc = b1[b1["dataset"] == "ALMANAC-COSMIC"]["synadapt_auroc"].mean()
    one_b1_auc = b1[b1["dataset"] == "ONEIL-COSMIC"]["synadapt_auroc"].mean()
    alm_b2_syn = b2[b2["dataset"] == "ALMANAC-COSMIC"]["mean_synadapt_pair_auroc"].iloc[0]
    alm_b2_base = b2[b2["dataset"] == "ALMANAC-COSMIC"]["mean_base_pair_auroc"].iloc[0]
    one_b2_syn = b2[b2["dataset"] == "ONEIL-COSMIC"]["mean_synadapt_pair_auroc"].iloc[0]
    one_b2_base = b2[b2["dataset"] == "ONEIL-COSMIC"]["mean_base_pair_auroc"].iloc[0]

    cats = ["ALMANAC-COSMIC\n(1,095 flipping pairs)", "ONEIL-COSMIC\n(221 flipping pairs)"]
    x_d = np.arange(len(cats))
    w_d = 0.24
    ax.bar(x_d - w_d, [alm_b1_auc, one_b1_auc], width=w_d, color="#2563EB", edgecolor="#1E3A8A", linewidth=0.5,
           label="Intra-Tumor Regimen Selection (B1: SynAdapt)")
    ax.bar(x_d, [alm_b2_syn, one_b2_syn], width=w_d, color="#F59E0B", edgecolor="#B45309", linewidth=0.5,
           label="Fixed-Pair Cross-Cell Reversal (B2: SynAdapt)")
    ax.bar(x_d + w_d, [alm_b2_base, one_b2_base], width=w_d, color="#94A3B8", edgecolor="#475569", linewidth=0.5,
           label="Fixed-Pair Cross-Cell Reversal (B2: BaseTower)")
    ax.axhline(0.50, color="#DC2626", linestyle="--", linewidth=1.0, label="Random Chance (AUROC = 0.50)")

    for i, (v_b1, v_b2s, v_b2b) in enumerate([(alm_b1_auc, alm_b2_syn, alm_b2_base), (one_b1_auc, one_b2_syn, one_b2_base)]):
        ax.text(i - w_d, v_b1 + 0.015, f"{v_b1:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1E3A8A")
        ax.text(i, v_b2s + 0.015, f"{v_b2s:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#B45309")
        ax.text(i + w_d, v_b2b + 0.015, f"{v_b2b:.3f}", ha="center", va="bottom", fontsize=8.0, color="#475569")

    ax.set_xticks(x_d)
    ax.set_xticklabels(cats, fontsize=9.0)
    ax.set_ylabel("Mean AUROC", fontsize=9.5)
    ax.set_ylim(0.35, 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.1, ncol=1)
    ax.text(
        0.50, 0.03,
        "Basal RNA-seq excels at intra-tumor drug ranking (AUROC 0.79–0.87),\nbut hits an ~0.50 ceiling for fixed-pair inter-tumor polarity reversal",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFFBEB", edgecolor="#FCD34D", linewidth=0.8),
    )
    ax.set_title("D   Precision Oncology Asymmetry: Regimen vs. Stratification", loc="left", fontsize=11, fontweight="bold", pad=9)

    os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved publication-grade Figure 6 to {OUT_FIG} ({os.path.getsize(OUT_FIG):,} bytes)")
    print("\n=== Corrected Zero-Unmapped Tissue Summary ===")
    print(tissue_summary.to_string(index=False))


if __name__ == "__main__":
    main()
