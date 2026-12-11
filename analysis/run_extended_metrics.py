"""Pure-CPU extended classification metrics (AUC-ROC, AUC-PR/AP, ACC, BACC, F1, Precision, Recall, Kappa, MCC)
computed from existing SynAdapt release predictions_test.csv.gz (zero retraining, zero tabulate dependency).
"""
import argparse
import glob
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def _rankdata_avg(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sx = x[order]
    n = len(x)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = y_true.astype(np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _rankdata_avg(y_score.astype(np.float64))
    sum_pos = ranks[y == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = y_true.astype(np.int64)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    prec = tp / np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float(prec[y_sorted == 1].sum() / n_pos)


def compute_thresholded_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> Dict[str, float]:
    y = (y_true > 0.5).astype(np.int64)
    pred = (y_score >= threshold).astype(np.int64)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    n = tp + tn + fp + fn
    if n == 0:
        return {k: float("nan") for k in ["ACC", "BACC", "F1", "Precision", "Recall", "Kappa", "MCC"]}

    acc = (tp + tn) / n
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    bacc = 0.5 * (tpr + tnr)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tpr
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    pe = (((tp + fp) * (tp + fn)) + ((tn + fn) * (tn + fp))) / float(n * n)
    kappa = (acc - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else 0.0

    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0

    return {
        "ACC": float(acc),
        "BACC": float(bacc),
        "F1": float(f1),
        "Precision": float(prec),
        "Recall": float(rec),
        "Kappa": float(kappa),
        "MCC": float(mcc),
    }


def find_youden_threshold(y_true: np.ndarray, y_score: np.ndarray, n_grid: int = 199) -> float:
    qs = np.linspace(0.02, 0.98, n_grid)
    cands = np.unique(np.quantile(y_score, qs))
    best_thr, best_j = 0.5, -2.0
    for thr in cands:
        m = compute_thresholded_metrics(y_true, y_score, float(thr))
        j = 2.0 * m["BACC"] - 1.0
        if j > best_j:
            best_j = j
            best_thr = float(thr)
    return best_thr


def evaluate_prediction_frame(df: pd.DataFrame, score_col: str, thr_mode: str = "fixed_0.5") -> Dict[str, float]:
    lbl_col = "label" if "label" in df.columns else "y"
    mask_col = "class_mask" if "class_mask" in df.columns else ("mask" if "mask" in df.columns else None)
    if mask_col is not None:
        valid = df[df[mask_col].astype(float) > 0.5]
    else:
        valid = df.dropna(subset=[lbl_col, score_col])
    if len(valid) == 0:
        return {}
    y = valid[lbl_col].to_numpy(dtype=np.float64)
    s = valid[score_col].to_numpy(dtype=np.float64)
    auroc = compute_auroc(y, s)
    ap = compute_ap(y, s)
    if thr_mode == "fixed_0.5":
        thr = 0.5
    elif thr_mode == "prevalence_quantile":
        prev = float(np.clip(y.mean(), 0.01, 0.99))
        thr = float(np.quantile(s, 1.0 - prev))
    elif thr_mode == "youden_oracle":
        thr = find_youden_threshold(y, s)
    else:
        thr = 0.5
    tm = compute_thresholded_metrics(y, s, thr)
    return {"AUROC": auroc, "AP": ap, "Threshold": thr, **tm}


def parse_unit_path(pred_path: Path) -> Tuple[str, str, int]:
    # .../runs/<run_id>/<dataset>/units/<split>/<seed>/predictions_test.csv.gz
    parts = pred_path.parts
    seed = int(parts[-2])
    split = parts[-3]
    dataset = parts[-5]
    return dataset, split, seed


def main():
    parser = argparse.ArgumentParser(description="Compute extended 8-metric suite from existing SynAdapt predictions.")
    parser.add_argument("--run_dir", type=str, required=True, help="Formal run dir containing <dataset>/units/.../predictions_test.csv.gz")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for CSV & Markdown reports")
    parser.add_argument("--thr_mode", type=str, default="prevalence_quantile",
                        choices=["fixed_0.5", "prevalence_quantile", "youden_oracle"],
                        help="Thresholding strategy for ACC/BACC/F1/Precision/Recall/Kappa")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_files = sorted(Path(args.run_dir).glob("*/units/*/*/predictions_test.csv.gz"))
    if not pred_files:
        raise FileNotFoundError(f"No predictions_test.csv.gz found under {args.run_dir}")

    print(f"[INFO] Found {len(pred_files)} prediction files under {args.run_dir}")
    rows: List[Dict[str, object]] = []

    for pf in pred_files:
        ds, split, seed = parse_unit_path(pf)
        regime = "cell_ood" if split.startswith("cell") else "drug_overall"
        df = pd.read_csv(pf)
        # Detect available model probability columns
        score_candidates = [c for c in ["score", "synadapt_selected", "prob_selected", "synadapt_full", "base_prob", "prob_base"] if c in df.columns]
        if not score_candidates:
            continue
        primary_col = score_candidates[0]

        for grp_name, sub_df in [("primary", df)]:
            res = evaluate_prediction_frame(sub_df, primary_col, thr_mode=args.thr_mode)
            if res:
                rows.append({"dataset": ds, "split": split, "regime": regime, "seed": seed, "score_col": primary_col, **res})

    unit_df = pd.DataFrame(rows)
    unit_df.to_csv(out_dir / "extended_metrics_per_unit.csv", index=False)

    metric_cols = ["AUROC", "AP", "ACC", "BACC", "F1", "Precision", "Recall", "Kappa", "MCC"]
    seed_df = unit_df.groupby(["dataset", "regime", "seed"], as_index=False)[metric_cols].mean()
    seed_df.to_csv(out_dir / "extended_metrics_per_seed.csv", index=False)

    summary_mean = seed_df.groupby(["dataset", "regime"], as_index=False)[metric_cols].mean()
    summary_std = seed_df.groupby(["dataset", "regime"], as_index=False)[metric_cols].std(ddof=1)
    summary_fmt = summary_mean[["dataset", "regime"]].copy()
    for c in metric_cols:
        summary_fmt[c] = [f"{m:.4f}±{s:.4f}" for m, s in zip(summary_mean[c], summary_std[c].fillna(0.0))]

    summary_mean.to_csv(out_dir / "extended_metrics_summary.csv", index=False)

    md_path = out_dir / "extended_metrics_report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# SynAdapt 8-Metric Extended Evaluation Report (`thr_mode={args.thr_mode}`)\n\n")
        f.write(f"- Source run directory: `{args.run_dir}`\n")
        f.write(f"- Total units evaluated: `{len(pred_files)}`\n\n")
        f.write("## 3-Seed Mean ± SD Summary\n\n")
        f.write(df_to_md(summary_fmt) + "\n")

    print(f"[DONE] Saved extended metrics to {out_dir}")


if __name__ == "__main__":
    main()
