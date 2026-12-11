"""Rebuild Main Figure 6 for v9 with exact flush alignment, 1:1 matched font sizes across Panels A-F,
ONEIL-COSMIC 4-stage t-SNE, and zero top suptitle."""
import os
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

RES_DIR = "./data/vis_and_extended_metrics"
OUT_DIR = "./figures"
os.makedirs(OUT_DIR, exist_ok=True)

df_alm = pd.read_csv(os.path.join(RES_DIR, "embedding_separability_almanac_cosmic_cell_0_s42.csv"))
df_one = pd.read_csv(os.path.join(RES_DIR, "embedding_separability_oneil_cosmic_cell_0_s42.csv"))
df_dc  = pd.read_csv(os.path.join(RES_DIR, "embedding_separability_drugcomb_cell_0_s42.csv"))

# Load ONEIL-COSMIC 4-stage t-SNE & tightly trim suptitle + outer whitespace
one_img = Image.open(os.path.join(RES_DIR, "fig_embedding_evolution_oneil_cosmic_cell_0_s42.png")).convert("RGB")
w, h = one_img.size
one_no_title = one_img.crop((0, int(h * 0.115), w, h))
arr = np.asarray(one_no_title)
non_white = np.any(arr < 250, axis=2)
ys, xs = np.where(non_white)
one_crop = one_no_title.crop((max(0, xs.min() - 10), max(0, ys.min() - 10),
                              min(one_no_title.width, xs.max() + 10),
                              min(one_no_title.height, ys.max() + 10)))

# Compute exact physical geometry:
# Original ONEIL strip was rendered at ~15.2" wide with 9.8pt titles, 8.5pt labels, 7.5pt ticks.
# Place top strip spanning x=[0.04, 0.98] -> width = 0.94 * 15.2 = 14.29 in (nearly 1:1 native scale!)
fig_w = 15.2
top_w_frac = 0.94
top_w_in = fig_w * top_w_frac
top_h_in = top_w_in * (one_crop.height / one_crop.width)  # exact aspect ratio, zero letterboxing!
bot_h_in = 3.55
gap_in = 0.65
pad_top_in = 0.12
pad_bot_in = 0.55
fig_h = pad_bot_in + bot_h_in + gap_in + top_h_in + pad_top_in

fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")

# Top Row (Panels A-D): exact 1:1 aspect ratio flush from left to right!
ax_top = fig.add_axes([0.04, (pad_bot_in + bot_h_in + gap_in) / fig_h, top_w_frac, top_h_in / fig_h])
ax_top.imshow(one_crop)
ax_top.axis("off")

# Bottom-Left (Panel E) and Bottom-Right (Panel F) with generous gap so twin y-label never touches Panel F!
bot_y0 = pad_bot_in / fig_h
bot_h_frac = bot_h_in / fig_h
ax_e = fig.add_axes([0.065, bot_y0, 0.425, bot_h_frac])
ax_f = fig.add_axes([0.625, bot_y0, 0.350, bot_h_frac])

# Match native font sizes of ONEIL Panels A-D (scaled by 14.29/15.2 ~ 0.94 -> titles ~10.0pt, labels ~8.8pt, ticks ~7.8pt)
TITLE_FS = 10.2
LABEL_FS = 9.0
TICK_FS = 8.0
ANNOT_FS = 7.8

# =====================================================================
# Panel E: Quantitative 4-Stage Separability across ALL 3 Cohorts
# =====================================================================
stages = ["Stage 1\nRaw Input", "Stage 2\nModality", "Stage 3\nBilinear FiLM", "Stage 4\nFinal GEGLU"]
x = np.arange(4)

colors_c = {"ALMANAC-COSMIC": "#2563EB", "ONEIL-COSMIC": "#059669", "DrugComb": "#D97706"}
markers_c = {"ALMANAC-COSMIC": "o", "ONEIL-COSMIC": "s", "DrugComb": "^"}

for name, df_c, fold_str in [
    ("ALMANAC-COSMIC", df_alm, "26×"),
    ("ONEIL-COSMIC", df_one, "327×"),
    ("DrugComb", df_dc, "41×"),
]:
    vals = df_c["fisher_ratio"].to_numpy()
    ax_e.plot(x, vals, marker=markers_c[name], linewidth=2.1, markersize=6.2,
              color=colors_c[name], label=f"{name} ({fold_str})", zorder=4)
    y_off = 0.035 if name == "DrugComb" else (-0.045 if name == "ONEIL-COSMIC" else 0.015)
    ax_e.text(3.08, vals[-1] + y_off, f"{vals[-1]:.2f}", fontsize=ANNOT_FS,
              fontweight="bold", color=colors_c[name], va="center")

ax_e2 = ax_e.twinx()
ax_e2.spines["top"].set_visible(False)
mean_sil = np.mean([
    df_alm["silhouette"].to_numpy(),
    df_one["silhouette"].to_numpy(),
    df_dc["silhouette"].to_numpy(),
], axis=0)
ax_e2.bar(x, mean_sil, width=0.36, color="#CBD5E1", alpha=0.45, edgecolor="#94A3B8",
          linewidth=0.8, label="3-Cohort Mean Silhouette", zorder=1)
for xi, sv in zip(x, mean_sil):
    y_txt = sv - 0.024 if xi == 3 else (sv + 0.014 if xi != 1 else sv - 0.020)
    ax_e2.text(xi, max(0.012, y_txt), f"Sil {sv:.3f}", ha="center",
               va="center" if xi in (1, 3) else "bottom",
               fontsize=ANNOT_FS - 0.3, fontweight="bold", color="#334155")

ax_e.set_xticks(x)
ax_e.set_xticklabels(stages, fontsize=TICK_FS)
ax_e.set_xlim(-0.35, 3.42)
ax_e.set_ylim(-0.05, 1.26)
ax_e2.set_ylim(-0.02, 0.29)
ax_e.tick_params(axis="y", labelsize=TICK_FS)
ax_e2.tick_params(axis="y", labelsize=TICK_FS)
ax_e.set_ylabel("Fisher Discriminant Ratio (↑)", fontsize=LABEL_FS, fontweight="bold", color="#0F172A")
ax_e2.set_ylabel("Mean Silhouette Score (↑)", fontsize=LABEL_FS, color="#475569")
ax_e.grid(axis="y", alpha=0.22, linestyle="--", zorder=0)

h1, l1 = ax_e.get_legend_handles_labels()
h2, l2 = ax_e2.get_legend_handles_labels()
ax_e.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white",
            edgecolor="#CBD5E1", fontsize=ANNOT_FS)
ax_e.set_title("E  Quantitative Separability Gain across All 3 Cohorts", loc="left",
               fontsize=TITLE_FS, fontweight="bold", pad=9, color="#0F172A")

# =====================================================================
# Panel F: Exact Permutation Invariance vs. Baselines
# =====================================================================
models_sym = [
    "Env-Syn\n(Published)",
    "HIG-Syn\n(DrugComb)",
    "HIG-Syn\n(GDSC2)",
    "SynAdapt\n(ALMANAC)",
    "SynAdapt\n(ONEIL)",
    "SynAdapt\n(DrugComb)",
]
pcc_vals = [0.892, 0.932, 0.978, 1.000, 1.000, 1.000]
bar_cols = ["#94A3B8", "#64748B", "#64748B", "#1B4F72", "#1B4F72", "#1B4F72"]
y_pos = np.arange(len(models_sym))

ax_f.barh(y_pos, pcc_vals, height=0.58, color=bar_cols, edgecolor="white", linewidth=0.6, zorder=3)
ax_f.axvline(1.0, color="#DC2626", linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)

for yi, pv, mname in zip(y_pos, pcc_vals, models_sym):
    is_ours = "SynAdapt" in mname
    txt = f"{pv:.4f} (max|Δp|=0)" if is_ours else f"{pv:.3f}"
    ax_f.text(pv + 0.003, yi, txt, va="center", ha="left",
              fontsize=ANNOT_FS, fontweight="bold" if is_ours else "normal",
              color="#1B4F72" if is_ours else "#334155")

ax_f.set_yticks(y_pos)
ax_f.set_yticklabels(models_sym, fontsize=TICK_FS)
ax_f.invert_yaxis()
ax_f.set_xlim(0.84, 1.115)
ax_f.tick_params(axis="x", labelsize=TICK_FS)
ax_f.set_xlabel(r"Order-Invariance Pearson $r$: $P(A,B,C)$ vs. $P(B,A,C)$", fontsize=LABEL_FS, fontweight="bold")
ax_f.grid(axis="x", alpha=0.22, linestyle="--", zorder=0)
ax_f.set_title("F  Exact Permutation Invariance vs. Baselines", loc="left",
               fontsize=TITLE_FS, fontweight="bold", pad=9, color="#0F172A")

out_fig6 = os.path.join(OUT_DIR, "fig6_representation_and_symmetry_v9.png")
fig.savefig(out_fig6, bbox_inches="tight", dpi=300, facecolor="white")
plt.close(fig)
print(f"Saved flush-aligned v9 Fig 6 ({fig_w:.1f}x{fig_h:.2f} in):", out_fig6)
