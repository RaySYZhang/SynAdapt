"""Multi-purpose evaluation metrics aligned with MedSynPred SOP (AP, PR-AUC, AUROC, P@5%, Brier, MCC, RMSE)."""
import math
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    auc,
    brier_score_loss,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    roc_auc_score,
)


def precision_at_fraction(y: np.ndarray, s: np.ndarray, frac: float = 0.05) -> Dict[str, Optional[float]]:
    n = len(y)
    if n == 0:
        return {"p_at_k": None, "hits": None, "ef": None}
    k = max(1, math.ceil(n * frac))
    thresh = np.sort(s)[-k]
    above = s > thresh
    tie = s == thresh
    tie_count = int(tie.sum())
    rem = k - int(above.sum())
    hits = float(y[above].sum()) + (rem * float(y[tie].mean()) if tie_count > 0 and rem > 0 else 0.0)
    p_at_k = hits / k
    prev = float(y.mean())
    ef = (p_at_k / prev) if prev > 0 else None
    return {"p_at_k": float(p_at_k), "hits": float(hits), "ef": float(ef) if ef is not None else None}


def calibrated_prior_ap(y: np.ndarray, s: np.ndarray, ref_prior: float = 0.10) -> Optional[float]:
    """Class-prior standardized AP (Siblini et al., 2020) without deleting samples."""
    pos = y == 1
    neg = y == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    w = np.where(pos, ref_prior / n_pos, (1.0 - ref_prior) / n_neg)
    return float(average_precision_score(y, s, sample_weight=w))


def macro_cell_p_at_5(df: pd.DataFrame, scores: np.ndarray) -> Optional[float]:
    m = df["class_mask"].to_numpy() > 0.5
    sub = df.loc[m].copy()
    sub["_score"] = scores[m]
    vals = []
    for _, grp in sub.groupby("cell_line"):
        y = grp["label"].to_numpy(dtype=np.float64)
        s = grp["_score"].to_numpy(dtype=np.float64)
        res = precision_at_fraction(y, s, frac=0.05)
        if res["p_at_k"] is not None:
            vals.append(res["p_at_k"])
    return float(np.mean(vals)) if vals else None


def find_val_mcc_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Select MCC threshold strictly on validation set (101 quantiles, ties -> higher threshold)."""
    if len(np.unique(y_val)) != 2:
        return 0.5
    qs = np.quantile(p_val, np.linspace(0.01, 0.99, 99))
    best_mcc = -2.0
    best_t = 0.5
    for t in sorted(set(float(x) for x in qs)):
        pred = (p_val >= t).astype(int)
        score = float(matthews_corrcoef(y_val, pred))
        if score >= best_mcc - 1e-12:
            best_mcc = score
            best_t = t
    return best_t


def evaluate_predictions(
    df: pd.DataFrame,
    probs: np.ndarray,
    reg_pred: Optional[np.ndarray] = None,
    mcc_threshold: Optional[float] = None,
) -> Dict[str, Optional[float]]:
    m = df["class_mask"].to_numpy() > 0.5
    y = df["label"].to_numpy(dtype=int)[m]
    p = np.asarray(probs, dtype=np.float64)[m]
    n_cls = int(m.sum())
    n_pos = int(y.sum())
    out: Dict[str, Optional[float]] = {
        "n": n_cls,
        "positive": n_pos,
        "prevalence": float(n_pos / n_cls) if n_cls > 0 else None,
        "AP": None,
        "AP_prior10": None,
        "PR_AUC_trapz": None,
        "AUROC": None,
        "P_at_5pct": None,
        "EF_at_5pct": None,
        "Cell_P_at_5pct": None,
        "Brier": None,
        "MCC": None,
        "RMSE": None,
        "MAE": None,
    }
    if len(np.unique(y)) == 2:
        out["AP"] = float(average_precision_score(y, p))
        out["AP_prior10"] = calibrated_prior_ap(y, p, ref_prior=0.10)
        prec, rec, _ = precision_recall_curve(y, p)
        out["PR_AUC_trapz"] = float(auc(rec, prec))
        out["AUROC"] = float(roc_auc_score(y, p))
        p5 = precision_at_fraction(y.astype(np.float64), p, frac=0.05)
        out["P_at_5pct"] = p5["p_at_k"]
        out["EF_at_5pct"] = p5["ef"]
        out["Cell_P_at_5pct"] = macro_cell_p_at_5(df, probs)
        out["Brier"] = float(brier_score_loss(y, np.clip(p, 0.0, 1.0)))
        if mcc_threshold is not None:
            out["MCC"] = float(matthews_corrcoef(y, (p >= mcc_threshold).astype(int)))

    if reg_pred is not None and len(df) > 0 and np.isfinite(reg_pred).all():
        true_s = df["loewe"].to_numpy(dtype=np.float64)
        out["RMSE"] = float(np.sqrt(mean_squared_error(true_s, reg_pred)))
        out["MAE"] = float(mean_absolute_error(true_s, reg_pred))
    return out


def ood_group_masks(df: pd.DataFrame, mode: str) -> Dict[str, np.ndarray]:
    if mode == "cell":
        return {"cell_ood": np.ones(len(df), dtype=bool)}
    masks = {"drug_overall": np.ones(len(df), dtype=bool)}
    if "drug_ood_mode" in df.columns:
        for g in ("drug_single", "drug_double"):
            masks[g] = (df["drug_ood_mode"] == g).to_numpy(dtype=bool)
    return masks
