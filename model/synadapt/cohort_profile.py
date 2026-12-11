"""Dataset-agnostic automatic Cohort-Quality Profiler (strictly train-only, zero manual tuning).

Computes observable structural & quality statistics from any training fold:
- `n_train_drugs`: unique drug count in training split
- `r_unlabeled`: fraction of rows with class_mask == 0 (unclassified continuous synergy rows)
- `entity_support`: composite entity-supervision richness in [0, 1]
- `auto_aux_weight`: automatic Huber continuous auxiliary supervision weight
- `auto_regime_bias`: automatic initial logit prior for EpistemicRegimeAdapter
- `score_median`, `score_iqr`: outlier-robust standardization for continuous synergy scores
"""
import math
from typing import Dict

import numpy as np
import pandas as pd


def compute_cohort_profile(train_df: pd.DataFrame) -> Dict[str, float]:
    """Derive universal cohort-adaptation hyperparameters purely from training split metadata."""
    n_rows = max(1, len(train_df))
    cls_mask = train_df["class_mask"].to_numpy() > 0.5
    n_cls = int(cls_mask.sum())
    r_unlabeled = float(1.0 - n_cls / n_rows)

    all_drugs = set(train_df["drug1_key"]) | set(train_df["drug2_key"])
    cls_df = train_df.loc[cls_mask]
    cls_drugs = set(cls_df["drug1_key"]) | set(cls_df["drug2_key"])
    n_train_drugs = len(all_drugs)
    n_cls_drugs = len(cls_drugs)
    n_train_cells = len(set(train_df["cell_line"]))

    # 1. Entity-Supervision Richness Index in [0, 1]:
    #    High on large full-label cohorts (e.g. ALMANAC ~1.0);
    #    Low on small-entity (e.g. ONEIL ~0.40) or heavily masked cohorts (e.g. DrugComb ~0.33).
    drug_richness = min(1.0, n_cls_drugs / 60.0)
    entity_support = float(drug_richness * (1.0 - r_unlabeled))

    # 2. Automatic Continuous Auxiliary Loss Weight (Huber on ALL 100% training rows):
    #    Automatically increases when many rows are masked (DrugComb) or few drugs exist (ONEIL),
    #    while staying light on large full-label cohorts (ALMANAC).
    auto_aux_weight = float(
        np.clip(
            0.15 + 0.35 * r_unlabeled + 0.25 * max(0.0, 1.0 - n_cls_drugs / 60.0),
            0.15,
            0.60,
        )
    )

    # 3. Automatic Regime Adapter Initial Prior beta_0 in [0.22, 0.62]:
    #    Starts conservative around the continuous anchor on small/masked cohorts,
    #    and expressive toward the end-to-end interaction tower on rich full-label cohorts.
    beta_0 = float(np.clip(0.22 + 0.40 * entity_support, 0.22, 0.62))
    auto_regime_bias = float(math.log(beta_0 / (1.0 - beta_0)))

    # 4. Outlier-robust continuous score standardization (median + IQR/1.349):
    #    Immune to heavy ComboScore tails (ALMANAC RMSE~58) while preserving Loewe resolution.
    scores = train_df["loewe"].to_numpy(dtype=np.float64)
    med = float(np.median(scores))
    q75, q25 = np.percentile(scores, [75, 25])
    iqr_scale = float((q75 - q25) / 1.349)
    if iqr_scale < 1e-6:
        iqr_scale = float(max(np.std(scores), 1.0))

    return {
        "n_rows": int(n_rows),
        "n_cls_rows": int(n_cls),
        "n_train_drugs": int(n_train_drugs),
        "n_cls_drugs": int(n_cls_drugs),
        "n_train_cells": int(n_train_cells),
        "r_unlabeled": round(r_unlabeled, 4),
        "entity_support": round(entity_support, 4),
        "auto_aux_weight": round(auto_aux_weight, 4),
        "auto_beta_0": round(beta_0, 4),
        "auto_regime_bias": round(auto_regime_bias, 4),
        "score_median": round(med, 6),
        "score_iqr_scale": round(iqr_scale, 6),
    }


def standardize_continuous_target(scores: np.ndarray, profile: Dict[str, float]) -> np.ndarray:
    """Apply train-fitted robust standardization and soft clipping to [-6, 6]."""
    z = (np.asarray(scores, dtype=np.float64) - profile["score_median"]) / max(profile["score_iqr_scale"], 1e-6)
    return np.clip(z, -6.0, 6.0).astype(np.float32)
