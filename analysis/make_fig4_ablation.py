"""Generate upgraded pure-Python 3-panel Figure 4 (Ablation & Semantic Permutation) for SynAdapt v7."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm

# Publication typography & aesthetics (Bioinformatics / Nature style)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

# Exact verified 3-seed mean AP values from v6 Table 3 (100% verbatim)
VARIANTS = ["Calibrated_Base", "Direct", "No_LLM", "Shuffle_LLM", "Full", "SynAdapt"]
SHORT_LABELS = ["Base", "Direct", "No_LLM", "Shuffle", "Full", "SynAdapt"]

DATA = {
    "ALMANAC-COSMIC": {
        "Cell":   [0.4345, 0.4424, 0.4594, 0.4595, 0.4600, 0.4598],
        "Drug":   [0.2487, 0.2938, 0.2908, 0.2940, 0.2923, 0.2902],
        "Single": [0.2592, 0.3000, 0.2983, 0.3010, 0.2998, 0.2970],
        "Double": [0.1702, 0.2361, 0.2299, 0.2342, 0.2304, 0.2341],
    },
    "ONEIL-COSMIC": {
        "Cell":   [0.4430, 0.4310, 0.4648, 0.4610, 0.4654, 0.4608],
        "Drug":   [0.2877, 0.2471, 0.2818, 0.2844, 0.2849, 0.2919],
        "Single": [0.3105, 0.2659, 0.3033, 0.3059, 0.3064, 0.3136],
        "Double": [0.0962, 0.1045, 0.1031, 0.1078, 0.1099, 0.0991],
    },
    "DrugComb": {
        "Cell":   [0.5898, 0.5361, 0.6468, 0.6495, 0.6496, 0.6496],
        "Drug":   [0.2457, 0.2549, 0.2739, 0.2731, 0.2638, 0.2747],
        "Single": [0.2628, 0.2717, 0.2942, 0.2925, 0.2846, 0.2937],
        "Double": [0.1249, 0.1231, 0.1271, 0.1313, 0.1139, 0.1251],
    },
}

PALETTE = {
    "Calibrated_Base": "#8C96A5",
    "Direct":          "#E69F00",
    "No_LLM":          "#56B4E9",
    "Shuffle_LLM":     "#CC79A7",
    "Full":            "#009E73",
    "SynAdapt":        "#1B4F72",
}

fig = plt.figure(figsize=(13.6, 8.8), facecolor="white")
gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.05], width_ratios=[1.35, 1.0],
                       hspace=0.38, wspace=0.25)

# =====================================================================
# Panel A: Stepwise Architecture Progression (Cell-OOD & Drug-Overall AP)
# =====================================================================
ax_a = fig.add_subplot(gs[0, 0])
cohorts = ["ALMANAC-COSMIC", "ONEIL-COSMIC", "DrugComb"]
cohort_short = ["ALMANAC", "ONEIL", "DrugComb"]
show_vars = ["Calibrated_Base", "Direct", "Full", "SynAdapt"]
show_labels = ["Calibrated Base", "Direct (No Dual-Regime)", "Full (Unselected)", "SynAdapt (Final)"]

x = np.arange(len(cohorts) * 2)  # 3 Cell-OOD + 3 Drug-OOD
# Group positions with a clean gap between Cell-OOD and Drug-Overall OOD
x_pos = np.array([0.0, 1.0, 2.0, 3.4, 4.4, 5.4])
width = 0.19

for vi, (var, lbl) in enumerate(zip(show_vars, show_labels)):
    idx = VARIANTS.index(var)
    vals = [DATA[c]["Cell"][idx] for c in cohorts] + [DATA[c]["Drug"][idx] for c in cohorts]
    offset = (vi - 1.5) * width
    bars = ax_a.bar(x_pos + offset, vals, width=width * 0.92,
                    color=PALETTE[var], edgecolor="white", linewidth=0.6,
                    label=lbl, zorder=3)
    for bx, bv in zip(x_pos + offset, vals):
        if var in ("Direct", "SynAdapt"):
            ax_a.text(bx, bv + 0.008, f"{bv:.3f}", ha="center", va="bottom",
                      fontsize=6.8, fontweight="bold" if var == "SynAdapt" else "normal",
                      color="#1B4F72" if var == "SynAdapt" else "#9A6300", rotation=90)

ax_a.axvline(2.7, color="#CBD5E1", linestyle="--", linewidth=1.0, zorder=1)
ax_a.text(1.0, 0.768, "Cell-OOD AP", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1E293B")
ax_a.text(4.4, 0.768, "Drug-Overall OOD AP", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1E293B")
ax_a.set_xticks(x_pos)
ax_a.set_xticklabels(cohort_short + cohort_short, fontsize=8.8)
ax_a.set_ylim(0.15, 0.805)
ax_a.set_ylabel("Average Precision (AP ↑)", fontsize=9.8, fontweight="bold")
ax_a.grid(axis="y", alpha=0.25, linestyle="--", zorder=0)
ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0",
            fontsize=7.6, ncol=1, bbox_to_anchor=(0.99, 0.88))
ax_a.set_title("A   Stepwise Architectural Ablation across Three Cohorts", loc="left",
               fontsize=10.8, fontweight="bold", pad=10, color="#0F172A")

# =====================================================================
# Panel B: Strict Semantic Permutation Control (ONEIL-COSMIC & DrugComb)
# =====================================================================
ax_b = fig.add_subplot(gs[0, 1])
perm_groups = [
    ("ONEIL\nCell-OOD", "ONEIL-COSMIC", "Cell"),
    ("ONEIL\nDrug-All", "ONEIL-COSMIC", "Drug"),
    ("ONEIL\nSingle", "ONEIL-COSMIC", "Single"),
    ("ONEIL\nDouble", "ONEIL-COSMIC", "Double"),
    ("DrugComb\nCell-OOD", "DrugComb", "Cell"),
    ("DrugComb\nDrug-All", "DrugComb", "Drug"),
]
perm_vars = ["No_LLM", "Shuffle_LLM", "Full", "SynAdapt"]
perm_lbls = ["No_LLM", "Shuffle_LLM", "Full", "SynAdapt"]
y_idx = np.arange(len(perm_groups))
bar_h = 0.19

# Plot relative delta over No_LLM (in ΔAP × 10^3 for crisp visual contrast)
for vi, (var, lbl) in enumerate(zip(["Shuffle_LLM", "Full", "SynAdapt"], ["Shuffle_LLM", "Full", "SynAdapt"])):
    idx_v = VARIANTS.index(var)
    idx_ref = VARIANTS.index("No_LLM")
    deltas = [(DATA[c][v][idx_v] - DATA[c][v][idx_ref]) * 1000.0 for _, c, v in perm_groups]
    off = (vi - 1.0) * 0.24
    ax_b.barh(y_idx + off, deltas, height=0.22, color=PALETTE[var], edgecolor="white", linewidth=0.5,
              label=lbl, zorder=3)
    for yy, dv in zip(y_idx + off, deltas):
        ha = "left" if dv >= 0 else "right"
        pad = 0.35 if dv >= 0 else -0.35
        ax_b.text(dv + pad, yy, f"{dv:+.1f}", va="center", ha=ha, fontsize=6.9,
                  fontweight="bold" if var == "SynAdapt" else "normal",
                  color="#1B4F72" if var == "SynAdapt" else "#334155")

ax_b.axvline(0.0, color="#334155", linewidth=1.0, zorder=4)
ax_b.set_yticks(y_idx)
ax_b.set_yticklabels([g[0] for g in perm_groups], fontsize=8.3)
ax_b.invert_yaxis()
ax_b.set_xlim(-13.5, 14.5)
ax_b.set_xlabel(r"$\Delta\mathrm{AP}$ vs. No_LLM ($\times 10^{-3}$)", fontsize=9.5, fontweight="bold")
ax_b.grid(axis="x", alpha=0.25, linestyle="--", zorder=0)
ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8)
ax_b.set_title("B   Orthogonal LLM Semantic Permutation Control", loc="left",
               fontsize=10.8, fontweight="bold", pad=10, color="#0F172A")

# =====================================================================
# Panel C: Full 5-Variant × 12-View ΔAP over Calibrated_Base Heatmap
# =====================================================================
ax_c = fig.add_subplot(gs[1, :])
hm_vars = ["Direct", "No_LLM", "Shuffle_LLM", "Full", "SynAdapt"]
hm_row_labels = [
    "Direct (No Dual-Regime)",
    "No_LLM (Drop Orth. Text)",
    "Shuffle_LLM (Permuted Text)",
    "Full (Unselected Quad-Adapt)",
    "SynAdapt (Zero-Leakage Final)",
]
views = ["Cell", "Drug", "Single", "Double"]
cols = [(c, v) for c in cohorts for v in views]

mat_delta = np.zeros((len(hm_vars), len(cols)))
mat_abs = np.zeros((len(hm_vars), len(cols)))
col_max_all = []

for j, (c, v) in enumerate(cols):
    base_val = DATA[c][v][0]
    col_max_all.append(max(DATA[c][v]))
    for i, var in enumerate(hm_vars):
        val = DATA[c][v][VARIANTS.index(var)]
        mat_abs[i, j] = val
        mat_delta[i, j] = val - base_val

norm = TwoSlopeNorm(vmin=-0.06, vcenter=0.0, vmax=0.07)
im = ax_c.imshow(mat_delta, cmap="RdBu_r", norm=norm, aspect="auto")

# Subtle cell borders & cohort group dividers
ax_c.set_xticks(np.arange(len(cols)))
ax_c.set_xticklabels([v for _, v in cols], fontsize=8.8)
ax_c.set_yticks(np.arange(len(hm_vars)))
ax_c.set_yticklabels(hm_row_labels, fontsize=8.8)

for x_div in [3.5, 7.5]:
    ax_c.axvline(x_div, color="#0F172A", linewidth=1.6)
for y_div in np.arange(len(hm_vars) - 1) + 0.5:
    ax_c.axhline(y_div, color="white", linewidth=0.8)
for x_grid in np.arange(len(cols) - 1) + 0.5:
    if x_grid not in (3.5, 7.5):
        ax_c.axvline(x_grid, color="white", linewidth=0.6)

# Cohort headers above columns
for ci, cname in enumerate(cohorts):
    ax_c.text(ci * 4 + 1.5, -0.72, cname, ha="center", va="center",
              fontsize=9.6, fontweight="bold", color="#0F172A")

# Annotate every cell with exact AP and ΔAP, marking true column maximum with ★
for i in range(len(hm_vars)):
    for j in range(len(cols)):
        dval = mat_delta[i, j]
        aval = mat_abs[i, j]
        is_best = abs(aval - col_max_all[j]) < 1e-6
        txt_color = "white" if (dval > 0.036 or dval < -0.036) else "#0F172A"
        star = "★" if is_best else ""
        label_str = f"{aval:.4f}{star}\n({dval:+.4f})"
        ax_c.text(j, i, label_str, ha="center", va="center", fontsize=7.2,
                  fontweight="bold" if is_best else "normal", color=txt_color)

cbar = fig.colorbar(im, ax=ax_c, fraction=0.018, pad=0.015)
cbar.set_label(r"$\Delta\mathrm{AP}$ vs. Calibrated_Base", fontsize=8.8, fontweight="bold")
cbar.ax.tick_params(labelsize=8.0)

ax_c.set_title("C   Complete 3-Cohort × 4-OOD View Ablation Matrix (Exact AP and ΔAP vs. Calibrated_Base; ★ = True Column Best)",
               loc="left", fontsize=10.8, fontweight="bold", pad=28, color="#0F172A")
ax_c.spines["top"].set_visible(False)
ax_c.spines["right"].set_visible(False)

os.makedirs("./figures", exist_ok=True)
out_path = "./figures/fig4_ablation_comprehensive.png"
fig.savefig(out_path, bbox_inches="tight", dpi=300, facecolor="white")
plt.close(fig)
print("Saved:", out_path)
