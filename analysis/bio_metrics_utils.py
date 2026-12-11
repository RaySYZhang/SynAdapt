"""Pure-NumPy ranking, enrichment, and calibration metrics (zero sklearn dependency)."""

import numpy as np


def average_precision_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact sklearn-equivalent step-wise Average Precision."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true.sum())
    if n_pos == 0 or n_pos == len(y_true):
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]
    # Group ties just like sklearn.metrics.precision_recall_curve
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    thresh_idx = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[thresh_idx]
    fps = (1 + thresh_idx) - tps
    prec = tps / (tps + fps)
    rec = tps / float(n_pos)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U AUROC."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    s_sorted = y_score[order]
    y_sorted = y_true[order]
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    sum_pos_ranks = ranks[y_sorted == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def top_k_enrichment(y_true: np.ndarray, y_score: np.ndarray, frac: float = 0.05) -> dict:
    """Compute Hit Rate (Precision@k%), Enrichment Factor (EF@k%), and Recall@k%."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n = len(y_true)
    n_pos = int(y_true.sum())
    if n == 0 or n_pos == 0:
        return {"k": 0, "hits": 0, "hit_rate": float("nan"), "enrichment_factor": float("nan"), "recall": float("nan")}
    k = max(1, int(np.ceil(n * frac)))
    order = np.argsort(-y_score, kind="mergesort")
    hits = int(y_true[order[:k]].sum())
    hit_rate = hits / float(k)
    prevalence = n_pos / float(n)
    ef = hit_rate / prevalence if prevalence > 0 else float("nan")
    recall = hits / float(n_pos)
    return {
        "k": k,
        "hits": hits,
        "hit_rate": float(hit_rate),
        "enrichment_factor": float(ef),
        "recall": float(recall),
    }


def top_n_hits(y_true: np.ndarray, y_score: np.ndarray, top_n: int = 50) -> dict:
    """Compute hits and precision within top-N ranked candidates."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n = len(y_true)
    if n == 0:
        return {"n_eval": 0, "hits": 0, "precision": float("nan")}
    k = min(n, top_n)
    order = np.argsort(-y_score, kind="mergesort")
    hits = int(y_true[order[:k]].sum())
    return {"n_eval": k, "hits": hits, "precision": float(hits / float(k))}
