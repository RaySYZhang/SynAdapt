# -*- coding: utf-8 -*-
"""
Generate publication-grade 300 DPI vector-style figures (Fig 3, Fig 4, Fig 5)
for SynAdapt manuscript directly from verified 3-seed formal evaluation data.
Aligned with EnDeep4mC / Env-Syn / Bioinformatics Morandi scientific palette.
"""

import os
import io
import zipfile
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT_DIR = "/working_dir/c_cf874b42861d5182/artifacts/file_generation/ttl=63d/intermediate/figures"
os.makedirs(OUT_DIR, exist_ok=True)

# Global Bioinformatics / Genome Research typography & style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#1E293B",
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Cohesive Morandi / EnDeep4mC + Env-Syn palette
PALETTE_MODELS = {
    "DeepSynergy": "#B8C4D0",
    "MatchMaker": "#7EA6CE",
    "Env-Syn": "#82B366",
    "MoCo": "#D6B656",
    "HIG-Syn": "#C9A0DC",
    "CoSynLLM": "#E09F7D",
    "SynAdapt": "#1E5AA8",
}

MODELS_ORDER = ["DeepSynergy", "MatchMaker", "Env-Syn", "MoCo", "HIG-Syn", "CoSynLLM", "SynAdapt"]

# Verified 3-seed AP data (Cell-OOD, Drug-Overall, Drug-Single, Drug-Double)
MAIN_AP = {
    "ALMANAC-COSMIC (0% Masked)": {
        "DeepSynergy": [0.4271, 0.2541, 0.2649, 0.1759],
        "MatchMaker":  [0.4374, 0.2446, 0.2556, 0.1623],
        "Env-Syn":     [0.4246, 0.2859, 0.2932, 0.2297],
        "MoCo":        [0.4076, 0.2429, 0.2507, 0.1913],
        "HIG-Syn":     [0.3848, 0.2236, 0.2339, 0.1497],
        "CoSynLLM":    [0.4381, 0.2558, 0.2676, 0.1655],
        "SynAdapt":    [0.4598, 0.2902, 0.2970, 0.2341],
    },
    "ONEIL-COSMIC (Compact Cohort)": {
        "DeepSynergy": [0.3976, 0.2866, 0.3086, 0.1054],
        "MatchMaker":  [0.4371, 0.2908, 0.3141, 0.1008],
        "Env-Syn":     [0.4356, 0.2434, 0.2625, 0.1089],
        "MoCo":        [0.4410, 0.2311, 0.2481, 0.1116],
        "HIG-Syn":     [0.3854, 0.1542, 0.1725, 0.0992],
        "CoSynLLM":    [0.4319, 0.2847, 0.3074, 0.0931],
        "SynAdapt":    [0.4608, 0.2919, 0.3136, 0.0991],
    },
    "DrugComb (67.4% Masked)": {
        "DeepSynergy": [0.5584, 0.2169, 0.2316, 0.0959],
        "MatchMaker":  [0.6079, 0.2494, 0.2658, 0.1405],
        "Env-Syn":     [0.5735, 0.2160, 0.2267, 0.1196],
        "MoCo":        [0.5864, 0.2140, 0.2308, 0.1341],
        "HIG-Syn":     [0.5548, 0.1639, 0.1722, 0.1257],
        "CoSynLLM":    [0.4734, 0.1761, 0.1835, 0.1374],
        "SynAdapt":    [0.6496, 0.2747, 0.2937, 0.1251],
    },
}


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.35, color="#94A3B8", zorder=0)
    ax.set_axisbelow(True)


def make_fig3():
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), gridspec_kw={"hspace": 0.34, "wspace": 0.22})
    metric_labels = ["Cell-OOD", "Drug Overall", "Drug Single", "Drug Double"]
    x = np.arange(len(metric_labels))
    n_m = len(MODELS_ORDER)
    width = 0.11

    panel_titles = [
        ("A  ALMANAC-COSMIC (0% Masked)", "ALMANAC-COSMIC (0% Masked)", (0.10, 0.52)),
        ("B  ONEIL-COSMIC (Compact Cohort)", "ONEIL-COSMIC (Compact Cohort)", (0.05, 0.52)),
        ("C  DrugComb (67.4% Masked)", "DrugComb (67.4% Masked)", (0.05, 0.72)),
    ]

    for idx, (ptitle, ds_key, ylim) in enumerate(panel_titles):
        ax = axes[idx // 2, idx % 2]
        style_ax(ax)
        for m_i, m in enumerate(MODELS_ORDER):
            vals = MAIN_AP[ds_key][m]
            offset = (m_i - (n_m - 1) / 2.0) * width
            edge = "#0F2F5E" if m == "SynAdapt" else "#FFFFFF"
            lw = 0.9 if m == "SynAdapt" else 0.4
            bars = ax.bar(
                x + offset, vals, width=width * 0.94,
                color=PALETTE_MODELS[m], edgecolor=edge, linewidth=lw,
                label=m if idx == 0 else None, zorder=3
            )
            if m == "SynAdapt":
                for b, v in zip(bars, vals):
                    ax.text(
                        b.get_x() + b.get_width() / 2.0, v + 0.008, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#1E5AA8"
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels, fontsize=8.8)
        ax.set_ylabel("Average Precision (AP)")
        ax.set_ylim(*ylim)
        ax.set_title(ptitle, loc="left", pad=8)

    # Panel D: Cross-Cohort Pareto Frontier (Mean Drug Overall AP vs Mean Cell-OOD AP)
    ax = axes[1, 1]
    style_ax(ax)
    ax.xaxis.grid(True, linestyle="--", alpha=0.35, color="#94A3B8", zorder=0)

    mean_drug = {}
    mean_cell = {}
    for m in MODELS_ORDER:
        mean_cell[m] = np.mean([MAIN_AP[k][m][0] for k in MAIN_AP])
        mean_drug[m] = np.mean([MAIN_AP[k][m][1] for k in MAIN_AP])

    # Label offsets tuned to avoid any overlap
    offsets = {
        "SynAdapt":    (-9, -4, "right"),
        "MatchMaker":  (-6, 7, "right"),
        "Env-Syn":     (7, -11, "left"),
        "MoCo":        (7, 5, "left"),
        "CoSynLLM":    (-7, -12, "right"),
        "DeepSynergy": (7, -4, "left"),
        "HIG-Syn":     (7, 4, "left"),
    }

    for m in MODELS_ORDER:
        s = 135 if m == "SynAdapt" else 72
        marker = "*" if m == "SynAdapt" else "o"
        ec = "#0F2F5E" if m == "SynAdapt" else "#334155"
        ax.scatter(
            mean_drug[m], mean_cell[m], s=s, c=PALETTE_MODELS[m],
            marker=marker, edgecolors=ec, linewidths=1.0, zorder=5
        )
        dx, dy, ha = offsets[m]
        fw = "bold" if m == "SynAdapt" else "normal"
        col = "#1E5AA8" if m == "SynAdapt" else "#334155"
        ax.annotate(
            m, (mean_drug[m], mean_cell[m]), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.3, fontweight=fw, color=col, ha=ha
        )

    # Dashed highlight box / Pareto guide around SynAdapt
    ax.axvline(mean_drug["MatchMaker"], color="#94A3B8", linestyle=":", linewidth=0.9, zorder=1)
    ax.axhline(mean_cell["MatchMaker"], color="#94A3B8", linestyle=":", linewidth=0.9, zorder=1)
    ax.fill_between([mean_drug["MatchMaker"], 0.305], mean_cell["MatchMaker"], 0.556,
                    color="#DBEAFE", alpha=0.28, zorder=1)
    ax.text(0.282, 0.549, "Pareto-Dominant Region", fontsize=7.6, color="#1E5AA8",
            ha="center", va="top", style="italic")

    ax.set_xlim(0.172, 0.304)
    ax.set_ylim(0.435, 0.554)
    ax.set_xlabel("3-Cohort Mean Drug-OOD Overall AP")
    ax.set_ylabel("3-Cohort Mean Cell-OOD AP")
    ax.set_title("D  Cross-Cohort Pareto Frontier", loc="left", pad=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99),
               ncol=7, fontsize=8.6, handlelength=1.4, columnspacing=1.2)
    fig.savefig(os.path.join(OUT_DIR, "fig3_benchmark_pareto.png"))
    plt.close(fig)


def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"wspace": 0.24, "width_ratios": [1.22, 1.0]})

    # Panel A: Stepwise Ablation on Cell-OOD AP and Drug-Overall AP across 3 cohorts
    style_ax(ax1)
    variants = ["Calibrated_Base", "Direct", "Full", "SynAdapt"]
    var_colors = ["#CBD5E1", "#82B366", "#6C9BD2", "#1E5AA8"]
    groups = [
        "ALMANAC\nCell", "ALMANAC\nDrug",
        "ONEIL\nCell", "ONEIL\nDrug",
        "DrugComb\nCell", "DrugComb\nDrug",
    ]
    data_a = {
        "Calibrated_Base": [0.4345, 0.2487, 0.4430, 0.2877, 0.5898, 0.2457],
        "Direct":          [0.4424, 0.2938, 0.4310, 0.2471, 0.5361, 0.2549],
        "Full":            [0.4600, 0.2923, 0.4654, 0.2849, 0.6496, 0.2638],
        "SynAdapt":        [0.4598, 0.2902, 0.4608, 0.2919, 0.6496, 0.2747],
    }
    x = np.arange(len(groups))
    w = 0.19
    for i, v in enumerate(variants):
        off = (i - 1.5) * w
        bars = ax1.bar(
            x + off, data_a[v], width=w * 0.92, color=var_colors[i],
            edgecolor="#0F2F5E" if v == "SynAdapt" else "#FFFFFF",
            linewidth=0.8 if v == "SynAdapt" else 0.4, label=v, zorder=3
        )
        if v == "SynAdapt":
            for b, val in zip(bars, data_a[v]):
                ax1.text(b.get_x() + b.get_width() / 2.0, val + 0.008, f"{val:.3f}",
                         ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1E5AA8")

    # Key delta annotations
    ax1.annotate("+0.0598 vs Base", xy=(4 + 1.5 * w, 0.674), xytext=(3.15, 0.712),
                 fontsize=7.6, fontweight="bold", color="#1E5AA8",
                 arrowprops=dict(arrowstyle="->", color="#1E5AA8", lw=0.9))
    ax1.annotate("+0.0415", xy=(1 + 1.5 * w, 0.316), xytext=(0.82, 0.365),
                 fontsize=7.6, fontweight="bold", color="#1E5AA8",
                 arrowprops=dict(arrowstyle="->", color="#1E5AA8", lw=0.9))

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.3)
    ax1.set_ylabel("Average Precision (AP)")
    ax1.set_ylim(0.18, 0.75)
    ax1.set_title("A  Stepwise Ablation Across Three Cohorts", loc="left", pad=8)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.0)

    # Panel B: Strict Semantic Permutation Test on ONEIL-COSMIC
    style_ax(ax2)
    views = ["Cell-OOD", "Drug\nOverall", "Drug\nSingle", "Drug\nDouble"]
    perm_vars = ["No_LLM", "Shuffle_LLM", "Full (Orthogonal LLM)"]
    perm_cols = ["#CBD5E1", "#E69138", "#1E5AA8"]
    perm_data = {
        "No_LLM":                [0.4648, 0.2818, 0.3033, 0.1031],
        "Shuffle_LLM":           [0.4610, 0.2844, 0.3059, 0.1078],
        "Full (Orthogonal LLM)": [0.4654, 0.2849, 0.3064, 0.1099],
    }
    x2 = np.arange(len(views))
    w2 = 0.24
    for i, pv in enumerate(perm_vars):
        off = (i - 1.0) * w2
        bars = ax2.bar(
            x2 + off, perm_data[pv], width=w2 * 0.92, color=perm_cols[i],
            edgecolor="#0F2F5E" if i == 2 else "#FFFFFF",
            linewidth=0.8 if i == 2 else 0.4, label=pv, zorder=3
        )
        if i == 2:
            for b, val in zip(bars, perm_data[pv]):
                ax2.text(b.get_x() + b.get_width() / 2.0, val + 0.008, f"{val:.4f}",
                         ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#1E5AA8")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(views, fontsize=8.6)
    ax2.set_ylabel("Average Precision (AP)")
    ax2.set_ylim(0.05, 0.53)
    ax2.set_title("B  Semantic Permutation Test (ONEIL-COSMIC)", loc="left", pad=8)
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.savefig(os.path.join(OUT_DIR, "fig4_ablation_permutation.png"))
    plt.close(fig)


def load_real_telemetry():
    rows_by_ds = {}
    for ds_key, label in [
        ("almanac_cosmic", "ALMANAC"),
        ("oneil_cosmic", "ONEIL"),
        ("drugcomb", "DrugComb"),
    ]:
        zp = f"/working_dir/c_cf874b42861d5182/user_uploaded_files/ttl=63d/user_uploaded/review_SynAdapt_{ds_key}_formal.zip"
        with zipfile.ZipFile(zp) as zf:
            text = zf.read("report/adaptation_telemetry.csv").decode("utf-8")
            reader = list(csv.DictReader(io.StringIO(text)))
            rows_by_ds[label] = reader
    return rows_by_ds


def make_fig5():
    telem = load_real_telemetry()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.6, 4.1), gridspec_kw={"wspace": 0.30})

    # Panel A: Chemical Modality Shift (w_M share in Cell-OOD vs Drug-OOD)
    style_ax(ax1)
    ds_labels = ["ALMANAC", "ONEIL", "DrugComb"]
    cell_wm = [0.4958, 0.5680, 0.4943]
    drug_wm = [0.5462, 0.5820, 0.5593]
    x = np.arange(len(ds_labels))
    w = 0.33
    b1 = ax1.bar(x - w / 2, cell_wm, width=w, color="#93B7D8", edgecolor="white", label="Cell-OOD ($w_M$)", zorder=3)
    b2 = ax1.bar(x + w / 2, drug_wm, width=w, color="#0D9488", edgecolor="#065F46", linewidth=0.8, label="Drug-OOD ($w_M$)", zorder=3)
    ax1.axhline(0.50, color="#64748B", linestyle="--", linewidth=0.9, zorder=2)
    for b, v in zip(b2, drug_wm):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.008, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F766E")
    ax1.text(0.5, 0.93, "45/45 Drug-OOD Units:\n$w_M > w_D$ (100%)", transform=ax1.transAxes,
             ha="center", va="top", fontsize=7.8, fontweight="bold", color="#0F766E",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#CCFBF1", edgecolor="#0D9488", lw=0.7))
    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_labels, fontsize=8.6)
    ax1.set_ylabel("MoLFormer-XL Simplex Weight ($w_M$)")
    ax1.set_ylim(0.40, 0.68)
    ax1.set_title("A  Chemical Modality Shift", loc="left", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.8, frameon=False)

    # Panel B: Real 78-unit distribution of w_L
    style_ax(ax2)
    wl_lists = [[float(r["mean_w_L"]) for r in telem[k]] for k in ds_labels]
    bp = ax2.boxplot(
        wl_lists, positions=x, widths=0.42, patch_artist=True, showfliers=False,
        medianprops=dict(color="#1E293B", linewidth=1.3),
        boxprops=dict(facecolor="#FEF3C7", edgecolor="#D97706", linewidth=0.9),
        whiskerprops=dict(color="#B45309", linewidth=0.9),
        capprops=dict(color="#B45309", linewidth=0.9),
        zorder=3
    )
    rng = np.random.default_rng(42)
    for i, vals in enumerate(wl_lists):
        jitter = rng.uniform(-0.11, 0.11, size=len(vals))
        ax2.scatter(np.full(len(vals), x[i]) + jitter, vals, s=16, color="#D97706",
                    alpha=0.72, edgecolors="white", linewidths=0.3, zorder=4)
    ax2.axhline(0.25, color="#B45309", linestyle="--", linewidth=0.9, label="Upper bound (0.25)")
    ax2.text(0.5, 0.93, "78/78 Units Active\n(Zero Gate Collapse)", transform=ax2.transAxes,
             ha="center", va="top", fontsize=7.8, fontweight="bold", color="#B45309",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF3C7", edgecolor="#D97706", lw=0.7))
    ax2.set_xticks(x)
    ax2.set_xticklabels(["ALMANAC\n(n=30)", "ONEIL\n(n=30)", "DrugComb\n(n=18)"], fontsize=8.3)
    ax2.set_ylabel("Bounded Orthogonal LLM Gate ($w_L$)")
    ax2.set_ylim(0.0, 0.285)
    ax2.set_title("B  Non-Dying LLM Gate Activity", loc="left", pad=8)

    # Panel C: CohortProfile Automatic Prior Response
    style_ax(ax3)
    # Drug-OOD means (where cross-cohort shift is clearest)
    aux_w = [0.1825, 0.3050, 0.4266]
    beta0 = [0.5680, 0.3720, 0.3288]
    beta_learned = [0.4688, 0.3588, 0.3171]
    ax3.plot(x, aux_w, marker="o", markersize=6.5, color="#D97706", linewidth=2.0, label="Auto Aux Weight ($\\lambda_{\\mathrm{aux}}$)", zorder=4)
    ax3.plot(x, beta0, marker="s", markersize=6.0, color="#7C3AED", linewidth=2.0, linestyle="--", label="Auto Regime Prior ($\\beta_0$)", zorder=4)
    ax3.plot(x, beta_learned, marker="^", markersize=6.5, color="#1E5AA8", linewidth=2.0, label="Learned Regime Gate ($\\beta$)", zorder=4)
    for i in range(3):
        ax3.text(x[i] + (0.14 if i == 0 else 0.0), aux_w[i] + 0.022, f"{aux_w[i]:.2f}", ha="center", fontsize=7.4, color="#B45309", fontweight="bold")
        ax3.text(x[i] + (0.14 if i == 0 else 0.0), beta0[i] + 0.022, f"{beta0[i]:.2f}", ha="center", fontsize=7.4, color="#6D28D9", fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(["ALMANAC\n(0% mask)", "ONEIL\n(38 drugs)", "DrugComb\n(67.4% mask)"], fontsize=8.1)
    ax3.set_ylabel("Adaptive Weight / Prior Value")
    ax3.set_ylim(0.10, 0.68)
    ax3.set_title("C  CohortProfile Auto-Adaptation", loc="left", pad=8)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=7.6, frameon=False)

    fig.savefig(os.path.join(OUT_DIR, "fig5_mechanism_telemetry.png"))
    plt.close(fig)


if __name__ == "__main__":
    make_fig3()
    make_fig4()
    make_fig5()
    print("GENERATED_FIGS_3_4_5_OK")
