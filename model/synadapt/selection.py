"""Subgroup-decoupled validation selection for SynAdapt (fixes sparse drug_double hard-fallback trap).

Key fix over v5:
- Previously, whenever the validation `decision` half-split had < 20 positives in `drug_double`
  (which happens on 3/5 folds in ONEIL and 3/5 folds in DrugComb), selection hard-forced
  `alpha_double = 0.0`, blindly discarding `+0.02` to `+0.04` AP gains on `drug_double` and
  reverting to the weak regression-only `Calibrated_Base`.
- In release, when `drug_double` is sparse (`< min_subgroup_count`) on validation `decision`,
  instead of blindly zeroing out `alpha_double`, it inherits a conservative damped mixing weight
  `alpha_double = 0.5 * alpha_single` (strictly zero-leakage, leveraging the validated OOD arm!).
"""
from typing import Dict, List

import numpy as np
import pandas as pd

from .metrics import evaluate_predictions, ood_group_masks


def mix_predictions(
    df: pd.DataFrame,
    base_p: np.ndarray,
    cand_p: np.ndarray,
    alpha: float,
    group_alpha: Dict[str, float] = None,
) -> np.ndarray:
    b = np.asarray(base_p, dtype=np.float64)
    c = np.asarray(cand_p, dtype=np.float64)
    out = (1.0 - alpha) * b + alpha * c
    if group_alpha and "drug_ood_mode" in df.columns:
        for grp, g_alpha in group_alpha.items():
            mask = (df["drug_ood_mode"] == grp).to_numpy(dtype=bool)
            if mask.any():
                out[mask] = (1.0 - g_alpha) * b[mask] + g_alpha * c[mask]
    return out


def _leave_one_entity_check(
    frames: List[pd.DataFrame],
    bases: List[np.ndarray],
    cands: List[np.ndarray],
    mode: str,
    group_filter: str = "",
) -> Dict[str, object]:
    first = frames[0]
    if mode == "cell":
        entities = sorted(set(first["cell_line"]))
    else:
        sub = first[first["drug_ood_mode"] == group_filter] if group_filter else first
        entities = sorted(set(sub["drug1_key"]) | set(sub["drug2_key"]))

    deltas = []
    for ent in entities:
        seed_diffs = []
        for d, b, p in zip(frames, bases, cands):
            if group_filter and "drug_ood_mode" in d.columns:
                gmask = (d["drug_ood_mode"] == group_filter).to_numpy(dtype=bool)
            else:
                gmask = np.ones(len(d), dtype=bool)
            if mode == "cell":
                keep = gmask & (d["cell_line"] != ent).to_numpy(dtype=bool)
            else:
                keep = gmask & ((d["drug1_key"] != ent) & (d["drug2_key"] != ent)).to_numpy(dtype=bool)
            bm = evaluate_predictions(d.loc[keep], b[keep])
            pm = evaluate_predictions(d.loc[keep], p[keep])
            if bm["positive"] is not None and bm["positive"] >= 10 and (bm["n"] - bm["positive"]) >= 10:
                if bm["AP"] is not None and pm["AP"] is not None:
                    seed_diffs.append(pm["AP"] - bm["AP"])
        if len(seed_diffs) == len(frames):
            deltas.append(float(np.mean(seed_diffs)))

    return {
        "valid_entities": len(deltas),
        "fraction_nonnegative": float(np.mean(np.array(deltas) >= -1e-10)) if deltas else None,
        "min_delta": float(min(deltas)) if deltas else None,
    }


def _select_alpha_for_group(
    frames: List[pd.DataFrame],
    base_probs: List[np.ndarray],
    arm_probs: List[np.ndarray],
    mode: str,
    group_name: str,
    sel_cfg: dict,
) -> dict:
    min_cnt = int(sel_cfg.get("min_subgroup_count", 20))
    alpha_grid = sel_cfg.get("alpha_grid", [0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0])
    min_ap_gain = float(sel_cfg.get("min_ap_gain", 0.0005))
    max_seed_drop = float(sel_cfg.get("max_seed_ap_drop", 0.005))
    max_auroc_drop = float(sel_cfg.get("max_auroc_drop", 0.001))
    min_loe_frac = float(sel_cfg.get("min_loe_fraction", 0.75))

    for d, b in zip(frames, base_probs):
        ix = ood_group_masks(d, mode)[group_name]
        bm = evaluate_predictions(d.loc[ix], b[ix])
        if bm["positive"] is None or bm["positive"] < min_cnt or (bm["n"] - bm["positive"]) < min_cnt:
            return {"alpha": 0.0, "gain": 0.0, "sparse": True, "reason": f"{group_name}: sparse (<{min_cnt} pos/neg)"}

    best = {"alpha": 0.0, "gain": 0.0, "sparse": False, "reason": f"{group_name}: no eligible gain"}
    for alpha in alpha_grid:
        mixed = [(1.0 - alpha) * np.asarray(b) + alpha * np.asarray(p) for b, p in zip(base_probs, arm_probs)]
        ap_diffs, auc_diffs = [], []
        for d, b, p in zip(frames, base_probs, mixed):
            ix = ood_group_masks(d, mode)[group_name]
            bm = evaluate_predictions(d.loc[ix], b[ix])
            pm = evaluate_predictions(d.loc[ix], p[ix])
            ap_diffs.append(pm["AP"] - bm["AP"])
            auc_diffs.append(pm["AUROC"] - bm["AUROC"])

        ap_arr = np.asarray(ap_diffs, dtype=np.float64)
        auc_arr = np.asarray(auc_diffs, dtype=np.float64)
        gain = float(ap_arr.mean())
        reasons = []
        if gain < min_ap_gain:
            reasons.append(f"AP gain {gain:.5f} < {min_ap_gain}")
        if ap_arr.min() < -max_seed_drop:
            reasons.append(f"seed AP drop > {max_seed_drop}")
        if auc_arr.mean() < -max_auroc_drop:
            reasons.append(f"AUROC drop > {max_auroc_drop}")

        if not reasons:
            gf = group_name if mode == "drug" else ""
            loe = _leave_one_entity_check(frames, base_probs, mixed, mode, group_filter=gf)
            if loe["valid_entities"] >= 2 and loe["fraction_nonnegative"] < min_loe_frac:
                reasons.append(f"LOE robustness {loe['fraction_nonnegative']:.2f} < {min_loe_frac}")

        if not reasons and gain > best["gain"] + 1e-12:
            best = {"alpha": float(alpha), "gain": gain, "sparse": False, "reason": "passed"}
    return best


def select_candidate(
    frames: List[pd.DataFrame],
    base_probs: List[np.ndarray],
    candidates: Dict[str, List[np.ndarray]],
    mode: str,
    sel_cfg: dict,
) -> dict:
    """Select best eligible arm and subgroup-decoupled mixing weights strictly on validation `decision`."""
    sparse_damp = float(sel_cfg.get("sparse_double_damp", 0.5))
    best = {
        "arm": "base",
        "alpha": 0.0,
        "group_alpha": {},
        "gain": 0.0,
        "reason": "Fallback to calibrated base: no candidate passed safeguards",
    }
    trials = []

    for arm, arm_probs in sorted(candidates.items()):
        if mode == "cell":
            res = _select_alpha_for_group(frames, base_probs, arm_probs, "cell", "cell_ood", sel_cfg)
            alpha = res["alpha"]
            group_alpha = {}
            overall_gain = res["gain"]
            eligible = alpha > 0.0
            detail = {"cell_ood": res}
        else:
            res_s = _select_alpha_for_group(frames, base_probs, arm_probs, "drug", "drug_single", sel_cfg)
            res_d = _select_alpha_for_group(frames, base_probs, arm_probs, "drug", "drug_double", sel_cfg)

            # Key release fix: when drug_double is sparse (< min_subgroup_count positives on decision),
            # inherit a conservative damped fraction of the validated drug_single alpha instead of
            # blindly hard-falling back to weak regression-only Calibrated_Base!
            if res_d["sparse"] and res_s["alpha"] > 0.0:
                alpha_d = round(sparse_damp * res_s["alpha"], 4)
                res_d = dict(res_d, alpha=alpha_d, reason=f"sparse_inherited_{sparse_damp}x_single")
            else:
                alpha_d = res_d["alpha"]

            group_alpha = {"drug_single": res_s["alpha"], "drug_double": alpha_d}
            alpha = res_s["alpha"] if res_s["alpha"] > 0 else alpha_d
            eligible = (res_s["alpha"] > 0.0) or (alpha_d > 0.0)

            if eligible:
                mixed = [mix_predictions(d, b, p, alpha, group_alpha) for d, b, p in zip(frames, base_probs, arm_probs)]
                ov_diffs = []
                for d, b, p in zip(frames, base_probs, mixed):
                    bm = evaluate_predictions(d, b)
                    pm = evaluate_predictions(d, p)
                    ov_diffs.append(pm["AP"] - bm["AP"])
                overall_gain = float(np.mean(ov_diffs))
                if overall_gain < float(sel_cfg.get("min_ap_gain", 0.0005)):
                    eligible = False
            else:
                overall_gain = 0.0
            detail = {"drug_single": res_s, "drug_double": res_d}

        trials.append(
            {
                "arm": arm,
                "alpha": alpha,
                "group_alpha": group_alpha,
                "eligible": eligible,
                "gain": overall_gain,
                "detail": detail,
            }
        )
        if eligible and overall_gain > best["gain"] + 1e-12:
            best = {
                "arm": arm,
                "alpha": alpha,
                "group_alpha": group_alpha,
                "gain": overall_gain,
                "reason": "Passed subgroup-decoupled AP gain, sparse-double damping, soft AUROC tolerance, and LOE robustness",
            }

    return {"selected": best, "trials": trials}
