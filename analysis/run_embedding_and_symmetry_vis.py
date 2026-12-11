"""Zero-retraining 4-stage embedding evolution (UMAP/t-SNE/PCA) & exact order-invariance / synergy scatter plots
directly from saved SynAdapt release checkpoints (`base.pt`, `synadapt_full.pt`, `normalization.npz`, `meta.json`).
"""
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def project_2d(X: np.ndarray, method: str = "auto", seed: int = 42) -> Tuple[np.ndarray, str]:
    """Project high-dimensional embeddings to 2D via UMAP -> t-SNE -> PCA fallback."""
    X = np.asarray(X, dtype=np.float64)
    # Standardize & pre-reduce via SVD/PCA to <=50 dims for speed and denoising
    Xc = X - X.mean(axis=0, keepdims=True)
    std = Xc.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    Xz = Xc / std

    n_samples, n_feats = Xz.shape
    if n_feats > 50:
        u, s, _ = np.linalg.svd(Xz, full_matrices=False)
        X_pre = u[:, : min(50, n_samples - 1)] * s[: min(50, n_samples - 1)]
    else:
        X_pre = Xz

    if method in ("auto", "umap"):
        try:
            import umap  # type: ignore
            reducer = umap.UMAP(n_neighbors=30, min_dist=0.25, metric="cosine", random_state=seed)
            return reducer.fit_transform(X_pre), "UMAP"
        except Exception:
            if method == "umap":
                raise

    if method in ("auto", "tsne"):
        try:
            from sklearn.manifold import TSNE  # type: ignore
            perp = max(5, min(35, (n_samples - 1) // 4))
            emb = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=seed).fit_transform(X_pre)
            return emb, "t-SNE"
        except Exception:
            if method == "tsne":
                raise

    # Pure-NumPy PCA fallback (always available)
    u, s, _ = np.linalg.svd(X_pre, full_matrices=False)
    return u[:, :2] * s[:2], "PCA"


def compute_separability_metrics(X_2d: np.ndarray, y: np.ndarray, k: int = 20) -> Dict[str, float]:
    """Pure-NumPy Silhouette proxy, kNN positive-neighborhood purity, and Fisher discriminant ratio."""
    y = (y > 0.5).astype(np.int64)
    pos = X_2d[y == 1]
    neg = X_2d[y == 0]
    if len(pos) < 5 or len(neg) < 5:
        return {"fisher_ratio": float("nan"), "knn_purity": float("nan"), "silhouette": float("nan")}

    mu_pos, mu_neg = pos.mean(axis=0), neg.mean(axis=0)
    between = float(np.sum((mu_pos - mu_neg) ** 2))
    within = float(np.mean(np.sum((pos - mu_pos) ** 2, axis=1)) + np.mean(np.sum((neg - mu_neg) ** 2, axis=1)))
    fisher = between / max(within, 1e-12)

    # Exact Euclidean distance matrix on balanced/subsampled set (<=2500 pts)
    d2 = np.sum((X_2d[:, None, :] - X_2d[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(d2, np.inf)
    nn_idx = np.argpartition(d2, kth=min(k, len(X_2d) - 2), axis=1)[:, :k]
    purity = float(np.mean(y[nn_idx] == y[:, None]))

    # Exact Silhouette score
    dist = np.sqrt(np.maximum(d2, 0.0))
    np.fill_diagonal(dist, 0.0)
    sil_vals = []
    for i in range(len(X_2d)):
        same = (y == y[i])
        same[i] = False
        diff = (y != y[i])
        a_i = dist[i, same].mean()
        b_i = dist[i, diff].mean()
        sil_vals.append((b_i - a_i) / max(a_i, b_i, 1e-12))
    sil = float(np.mean(sil_vals))
    return {"fisher_ratio": fisher, "knn_purity": purity, "silhouette": sil}


def plot_four_stage_embeddings(
    stages: List[Tuple[str, np.ndarray]],
    y: np.ndarray,
    title_prefix: str,
    out_png: Path,
    proj_method: str = "auto",
    seed: int = 42,
) -> pd.DataFrame:
    """Render 1x4 progressive embedding evolution figure + return quantitative separability table."""
    fig, axes = plt.subplots(1, 4, figsize=(15.2, 4.0), facecolor="white")
    plt.subplots_adjust(wspace=0.22)
    stats_rows = []
    labels_panel = ["A", "B", "C", "D"]

    for idx, ((stage_name, X_stage), ax) in enumerate(zip(stages, axes)):
        emb2d, used_method = project_2d(X_stage, method=proj_method, seed=seed)
        metrics = compute_separability_metrics(emb2d, y, k=20)
        stats_rows.append({
            "stage": stage_name,
            "projection": used_method,
            "fisher_ratio": round(metrics["fisher_ratio"], 4),
            "knn_purity": round(metrics["knn_purity"], 4),
            "silhouette": round(metrics["silhouette"], 4),
        })

        neg_m = (y < 0.5)
        pos_m = (y > 0.5)
        ax.scatter(emb2d[neg_m, 0], emb2d[neg_m, 1], s=9, alpha=0.38, c="#64748B", edgecolors="none", label="Non-Synergistic", rasterized=True)
        ax.scatter(emb2d[pos_m, 0], emb2d[pos_m, 1], s=14, alpha=0.82, c="#DC2626", edgecolors="white", linewidths=0.25, label="Synergistic", rasterized=True)
        ax.set_title(f"{labels_panel[idx]}  {stage_name}", loc="left", fontsize=9.8, fontweight="bold", pad=8, color="#0F172A")
        ax.set_xlabel(f"{used_method}-1", fontsize=8.5)
        if idx == 0:
            ax.set_ylabel(f"{used_method}-2", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.grid(alpha=0.2, linestyle="--")

        badge = f"Fisher={metrics['fisher_ratio']:.2f}\nSil={metrics['silhouette']:.3f}\nkNN={metrics['knn_purity']:.3f}"
        ax.text(0.03, 0.97, badge, transform=ax.transAxes, va="top", ha="left", fontsize=7.3,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", alpha=0.90))

    axes[-1].legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6, markerscale=1.4)
    fig.suptitle(f"{title_prefix} — Progressive 4-Stage Representation Evolution", fontsize=11.2, fontweight="bold", y=1.03, color="#0F172A")
    fig.savefig(out_png, bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)
    return pd.DataFrame(stats_rows)


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 3 or x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def plot_symmetry_and_synergy_scatter(
    p_ab: np.ndarray,
    p_ba: np.ndarray,
    obs_synergy: np.ndarray,
    pred_score: np.ndarray,
    title_prefix: str,
    out_png: Path,
) -> Dict[str, float]:
    """Render 2-panel figure: (A) Exact Order-Invariance (A,B,C) vs (B,A,C); (B) Predicted vs Observed Synergy."""
    pcc_sym = pearson_r(p_ab, p_ba)
    max_diff = float(np.max(np.abs(p_ab - p_ba)))
    mae_sym = float(np.mean(np.abs(p_ab - p_ba)))
    pcc_syn = pearson_r(obs_synergy, pred_score)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8), facecolor="white")
    plt.subplots_adjust(wspace=0.28)

    # Panel A: Order-Independence Scatter
    ax1.plot([0, 1], [0, 1], "--", color="#94A3B8", linewidth=1.1, label="Identity $y=x$", zorder=1)
    ax1.scatter(p_ab, p_ba, s=11, alpha=0.55, c="#1B4F72", edgecolors="none", rasterized=True, zorder=3)
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.set_xlabel(r"Predicted Synergy Prob. $P(\mathrm{Drug}_A, \mathrm{Drug}_B, \mathrm{Cell})$", fontsize=9.2, fontweight="bold")
    ax1.set_ylabel(r"Swapped Input Prob. $P(\mathrm{Drug}_B, \mathrm{Drug}_A, \mathrm{Cell})$", fontsize=9.2, fontweight="bold")
    ax1.set_title("A  Exact Permutation Invariance Verification", loc="left", fontsize=10.2, fontweight="bold", pad=8)
    ax1.grid(alpha=0.22, linestyle="--")

    callout = (
        f"SynAdapt (Exact Symmetry):\n"
        f"  PCC = {pcc_sym:.6f}\n"
        f"  max |Δp| = {max_diff:.2e}\n"
        f"Published Baselines (Ref.):\n"
        f"  Env-Syn PCC = 0.892\n"
        f"  HIG-Syn PCC = 0.932 (DrugComb)"
    )
    ax1.text(0.04, 0.95, callout, transform=ax1.transAxes, va="top", ha="left", fontsize=7.9,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#94A3B8", alpha=0.95))

    # Panel B: Predicted Synergy vs Observed Continuous Synergy Score
    m = np.isfinite(obs_synergy) & np.isfinite(pred_score)
    ox, py = obs_synergy[m], pred_score[m]
    ax2.scatter(ox, py, s=9, alpha=0.30, c="#0F766E", edgecolors="none", rasterized=True, zorder=2)

    # Binned trend line (10 quantile bins)
    qs = np.quantile(ox, np.linspace(0.02, 0.98, 12))
    bx, by = [], []
    for i in range(len(qs) - 1):
        bm = (ox >= qs[i]) & (ox <= qs[i + 1])
        if bm.sum() >= 5:
            bx.append(float(np.median(ox[bm])))
            by.append(float(np.mean(py[bm])))
    if bx:
        ax2.plot(bx, by, "-o", color="#DC2626", linewidth=2.0, markersize=4.5, label="Quantile-Binned Mean", zorder=4)

    ax2.set_xlabel("Observed Synergy Score (ComboScore / Loewe)", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("SynAdapt Predicted Score", fontsize=9.2, fontweight="bold")
    ax2.set_title("B  Predicted vs. Observed Synergy Concordance", loc="left", fontsize=10.2, fontweight="bold", pad=8)
    ax2.grid(alpha=0.22, linestyle="--")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)
    ax2.text(0.96, 0.06, f"Pearson r = {pcc_syn:.4f}\nN = {len(ox):,}", transform=ax2.transAxes,
             ha="right", va="bottom", fontsize=8.2, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1", alpha=0.92))

    fig.suptitle(f"{title_prefix} — Order Invariance & Synergy Concordance", fontsize=11.0, fontweight="bold", y=1.02)
    fig.savefig(out_png, bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)
    return {"pcc_symmetry": pcc_sym, "max_abs_diff": max_diff, "mae_symmetry": mae_sym, "pcc_synergy": pcc_syn}



def resolve_synadapt_code_root(hint: Path) -> Path:
    """Locate the directory containing the `synadapt/` Python package."""
    candidates = [
        hint,
        hint.parent,
        Path("./code/core"),
        Path("./outputs/synadapt"),
        Path(__file__).resolve().parent,
    ]
    for base_glob in [Path("."), Path(".")]:
        if base_glob.is_dir():
            candidates.extend(sorted(base_glob.glob("SynAdapt*"), reverse=True))

    seen = set()
    for c in candidates:
        c = Path(c)
        if str(c) in seen:
            continue
        seen.add(str(c))
        if (c / "synadapt" / "__init__.py").is_file():
            return c
    raise FileNotFoundError(
        f"Cannot locate `synadapt/__init__.py` starting from hint={hint}. "
        "Pass --synadapt_root ./code/core"
    )


def resolve_dataset_path(code_root: Path, run_dir: Path, dataset: str) -> Path:
    """Resolve dataset root from run_dir/<dataset>/plan.json first, falling back to code_root/config.json."""
    plan_file = run_dir / dataset / "plan.json"
    if plan_file.is_file():
        with open(plan_file, encoding="utf-8") as f:
            plan = json.load(f)
        if "data_path" in plan and Path(plan["data_path"]).is_dir():
            return Path(plan["data_path"])
    cfg_file = code_root / "config.json"
    if cfg_file.is_file():
        with open(cfg_file, encoding="utf-8") as f:
            cfg = json.load(f)
        all_ds = {d["name"]: d for d in cfg.get("datasets", [])}
        if dataset in all_ds:
            return Path(all_ds[dataset]["data"])
    raise FileNotFoundError(f"Cannot resolve data_path for dataset={dataset} from {plan_file} or {cfg_file}")


def run_checkpoint_extraction(
    synadapt_root: Path,
    run_dir: Path,
    dataset: str,
    split: str,
    seed: int,
    out_dir: Path,
    max_samples: int = 2000,
    proj_method: str = "auto",
    device: str = "cpu",
):
    """Load saved base.pt & synadapt_full.pt directly on GPU-server (ZERO retraining) and run both analyses."""
    import torch

    code_root = resolve_synadapt_code_root(synadapt_root)
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))
    print(f"[INFO] Using SynAdapt code root: {code_root}")

    from synadapt.backbone import BaseTower
    from synadapt.common import read_json, sigmoid_np
    from synadapt.data import compute_ood_context, encode_frames, load_features, load_split_frame
    from synadapt.model import SynAdaptModel
    from synadapt.molformer import ensure_molformer_features
    from synadapt.train import infer_base

    unit_dir = run_dir / dataset / "units" / split / str(seed)
    if not (unit_dir / "synadapt_full.pt").is_file():
        raise FileNotFoundError(f"Checkpoint not found: {unit_dir / 'synadapt_full.pt'}")

    meta = read_json(unit_dir / "meta.json")
    tcfg = meta["tcfg"]
    dims = meta["dims"]
    profile = meta["cohort_profile"]
    stats = dict(np.load(unit_dir / "normalization.npz", allow_pickle=False))

    # Load dataset features & split frames via native SynAdapt data loader (including MoLFormer cache)
    cfg = read_json(code_root / "config.json")
    ds_path = resolve_dataset_path(code_root, run_dir, dataset)
    fs = load_features(ds_path)
    fs["M"] = ensure_molformer_features(
        dataset_name=dataset,
        dataset_root=ds_path,
        drug_ids=fs["D"]["ids"],
        model_path=cfg["molformer"],
        cache_root=Path(cfg["molformer_cache"]),
        device=device,
    )
    sp_dir = ds_path / "splits" / split
    tr_df = load_split_frame(sp_dir / "train.csv")
    te_df = load_split_frame(sp_dir / "test.csv").reset_index(drop=True)

    # Filter labeled test samples & balanced-stratified subsample if > max_samples for clean 2D plotting
    mask_col = "class_mask" if "class_mask" in te_df.columns else ("mask" if "mask" in te_df.columns else None)
    lbl_col = "label" if "label" in te_df.columns else "y"
    if mask_col is not None:
        labeled_idx = np.where(te_df[mask_col].to_numpy() > 0.5)[0]
    else:
        labeled_idx = np.arange(len(te_df))

    rng = np.random.default_rng(seed)
    y_all = te_df.loc[labeled_idx, lbl_col].to_numpy(dtype=np.float64)
    if len(labeled_idx) > max_samples:
        pos_i = labeled_idx[y_all > 0.5]
        neg_i = labeled_idx[y_all < 0.5]
        n_pos_keep = min(len(pos_i), max_samples // 3)
        n_neg_keep = min(len(neg_i), max_samples - n_pos_keep)
        keep_idx = np.concatenate([
            rng.choice(pos_i, size=n_pos_keep, replace=False),
            rng.choice(neg_i, size=n_neg_keep, replace=False),
        ])
        rng.shuffle(keep_idx)
    else:
        keep_idx = labeled_idx

    sub_df = te_df.iloc[keep_idx].reset_index(drop=True)
    # Build swapped (Drug B, Drug A, Cell) dataframe
    swapped_df = sub_df.copy()
    swapped_df["drug1_key"], swapped_df["drug2_key"] = sub_df["drug2_key"].values, sub_df["drug1_key"].values

    def _encode_and_base(q_df: pd.DataFrame):
        z_all, _ = encode_frames(fs, tr_df, {"q": q_df}, stats=stats, orthogonalize_llm=True)
        zq = z_all["q"]
        base_m = BaseTower(dims, width=int(tcfg["base_width"])).to(device)
        base_m.load_state_dict(torch.load(unit_dir / "base.pt", map_location=device, weights_only=True), strict=True)
        base_m.eval()
        raw_b = infer_base(base_m, zq, device)
        a0, c0 = meta["base_platt"]
        zq["_base_logit"] = (a0 * raw_b + c0).astype(np.float32)
        zq["ctx"] = compute_ood_context(fs, tr_df, q_df)
        return zq

    zq_ab = _encode_and_base(sub_df)
    zq_ba = _encode_and_base(swapped_df)

    model = SynAdaptModel(
        dims=dims,
        arm="synadapt_full",
        hidden=int(tcfg["res_hidden"]),
        n_members=int(tcfg["n_members"]),
        ctx_dim=8,
        regime_init_bias=float(profile["auto_regime_bias"]),
    ).to(device)
    model.load_state_dict(torch.load(unit_dir / "synadapt_full.pt", map_location=device, weights_only=True), strict=True)
    model.eval()

    def _forward_with_stages(zq_np: Dict[str, np.ndarray]):
        zt = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in zq_np.items()}
        with torch.no_grad():
            logits, _, _ = model(zt)
            cal_a, cal_c = meta["calibration"]["synadapt_full"]
            probs = sigmoid_np(cal_a * logits.cpu().numpy() + cal_c)

            # Extract 4 progressive stages from member 0 (or mean across members)
            s1 = np.concatenate([zq_np["Da"] + zq_np["Db"], np.abs(zq_np["Da"] - zq_np["Db"]), zq_np["G"]], axis=-1)
            s2_list, s3_list, s4_list = [], [], []
            for m in model.members:
                cell = m.enc_g(zt["G"])
                gate_in = torch.cat([cell, zt["ctx"]], dim=-1)
                w_dm = torch.softmax(m.chem_gate(gate_in), dim=-1)
                w_l = 0.25 * torch.sigmoid(m.llm_gate(gate_in).squeeze(-1)) if m.use_llm else torch.zeros_like(w_dm[:, 0])
                da = m._fuse_drug(zt["Da"], zt["Ma"], zt["La"], w_dm, w_l)
                db = m._fuse_drug(zt["Db"], zt["Mb"], zt["Lb"], w_dm, w_l)
                ua = m.modulator(da, db, cell)
                vb = m.modulator(db, da, cell)
                readout = torch.cat([da + db, torch.abs(da - db), ua + vb, torch.abs(ua - vb), ua * vb, cell], dim=-1)
                h = m.trunk(readout)
                s2_list.append(torch.cat([da + db, torch.abs(da - db)], dim=-1).cpu().numpy())
                s3_list.append(torch.cat([ua + vb, torch.abs(ua - vb), ua * vb], dim=-1).cpu().numpy())
                s4_list.append(h.cpu().numpy())

            s2 = np.mean(s2_list, axis=0)
            s3 = np.mean(s3_list, axis=0)
            s4 = np.mean(s4_list, axis=0)
        return probs, [
            ("Stage 1: Raw Input", s1),
            ("Stage 2: Modality Adapt.", s2),
            ("Stage 3: Bilinear FiLM", s3),
            ("Stage 4: Final GEGLU", s4),
        ]

    p_ab, stages_ab = _forward_with_stages(zq_ab)
    p_ba, _ = _forward_with_stages(zq_ba)

    tag = f"{dataset}_{split}_s{seed}"
    y_sub = sub_df[lbl_col].to_numpy(dtype=np.float64)
    obs_col = "loewe" if "loewe" in sub_df.columns else ("synergy" if "synergy" in sub_df.columns else lbl_col)
    obs_syn = sub_df[obs_col].to_numpy(dtype=np.float64)

    sep_df = plot_four_stage_embeddings(
        stages_ab, y_sub, f"{dataset} ({split}, seed={seed})",
        out_dir / f"fig_embedding_evolution_{tag}.png", proj_method=proj_method, seed=seed
    )
    sep_df.to_csv(out_dir / f"embedding_separability_{tag}.csv", index=False)

    sym_stats = plot_symmetry_and_synergy_scatter(
        p_ab, p_ba, obs_syn, p_ab, f"{dataset} ({split}, seed={seed})",
        out_dir / f"fig_symmetry_scatter_{tag}.png"
    )
    with open(out_dir / f"symmetry_stats_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(sym_stats, f, indent=2)

    print(f"[DONE] {tag} -> PCC_sym={sym_stats['pcc_symmetry']:.6f}, max|Δp|={sym_stats['max_abs_diff']:.2e}")


def main():
    parser = argparse.ArgumentParser(description="Zero-retraining embedding & order-invariance visualization on GPU-server.")
    parser.add_argument("--synadapt_root", type=str, required=True, help="Path to SynAdapt release code directory")
    parser.add_argument("--run_dir", type=str, required=True, help="Formal run directory containing checkpoints")
    parser.add_argument("--dataset", type=str, default="almanac_cosmic")
    parser.add_argument("--split", type=str, default="cell_0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=2000)
    parser.add_argument("--proj_method", type=str, default="auto", choices=["auto", "umap", "tsne", "pca"])
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_checkpoint_extraction(
        synadapt_root=Path(args.synadapt_root),
        run_dir=Path(args.run_dir),
        dataset=args.dataset,
        split=args.split,
        seed=args.seed,
        out_dir=out_dir,
        max_samples=args.max_samples,
        proj_method=args.proj_method,
        device=args.device,
    )


if __name__ == "__main__":
    main()
