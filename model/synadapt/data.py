"""Unified data loader for SynAdapt with train-fitted Ridge orthogonalization of LLM vs MoLFormer."""
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .common import digest

ENTITY_COLS = ["drug1_key", "drug2_key", "cell_line"]
REQUIRED_COLS = ["row_id", *ENTITY_COLS, "label", "loewe", "class_mask"]


def load_split_frame(csv_path: Path) -> pd.DataFrame:
    d = pd.read_csv(csv_path, dtype={c: str for c in ["row_id", *ENTITY_COLS]}, low_memory=False)
    for col in REQUIRED_COLS:
        if col not in d.columns:
            raise ValueError(f"Missing required column '{col}' in {csv_path}")
    if d["row_id"].duplicated().any() or d[ENTITY_COLS].isna().any().any():
        raise ValueError(f"Invalid row_id or entity keys in {csv_path}")
    if not np.isfinite(d[["label", "loewe", "class_mask"]].to_numpy(dtype=np.float64)).all():
        raise ValueError(f"Non-finite labels/scores in {csv_path}")
    if not set(d["label"].unique()) <= {0, 1}:
        raise ValueError(f"Non-binary labels in {csv_path}")
    d["pair_cell"] = [
        digest([*sorted([a, b]), c])
        for a, b, c in d[ENTITY_COLS].itertuples(index=False, name=None)
    ]
    return d


def get_entities(d: pd.DataFrame, mode: str) -> set:
    if mode == "cell":
        return set(d["cell_line"])
    return set(d["drug1_key"]) | set(d["drug2_key"])


def entity_hits(d: pd.DataFrame, mode: str, ent_set: set) -> np.ndarray:
    if mode == "cell":
        return d["cell_line"].isin(ent_set).to_numpy(dtype=int)
    return d["drug1_key"].isin(ent_set).to_numpy(dtype=int) + d["drug2_key"].isin(ent_set).to_numpy(dtype=int)


def require_both_classes(d: pd.DataFrame, where: str) -> None:
    valid_labels = set(d.loc[d["class_mask"] > 0.5, "label"].unique())
    if valid_labels != {0, 1}:
        raise ValueError(f"{where}: requires both positive and negative classified examples; found {valid_labels}")


def tag_drug_ood(d: pd.DataFrame, train: pd.DataFrame, mode: str) -> pd.DataFrame:
    out = d.copy()
    if mode == "drug":
        seen = get_entities(train, "drug")
        unseen_cnt = (~out["drug1_key"].isin(seen)).astype(int) + (~out["drug2_key"].isin(seen)).astype(int)
        out["drug_ood_mode"] = np.where(
            unseen_cnt == 2,
            "drug_double",
            np.where(unseen_cnt == 1, "drug_single", "drug_seen"),
        )
    return out


def verify_outer_isolation(train: pd.DataFrame, eval_df: pd.DataFrame, mode: str, name: str = "val") -> None:
    if set(train["pair_cell"]) & set(eval_df["pair_cell"]):
        raise ValueError(f"Pair-cell overlap detected between train and {name}")
    if mode == "cell" and (get_entities(train, "cell") & get_entities(eval_df, "cell")):
        raise ValueError(f"Cell entity leakage detected between train and {name}")
    if mode == "drug":
        unseen = get_entities(eval_df, "drug") - get_entities(train, "drug")
        if not (entity_hits(eval_df, "drug", unseen) > 0).all():
            raise ValueError(f"Drug holdout leakage detected between train and {name}")


def partition_validation(val_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    cells = sorted(set(val_df["cell_line"]), key=lambda x: digest(["synadapt_roles", x]))
    if len(cells) >= 2:
        stop_cells = set(cells[: max(1, len(cells) // 2)])
        mask = val_df["cell_line"].isin(stop_cells)
        policy = "disjoint_cells"
    else:
        keys = sorted(set(val_df["pair_cell"]), key=lambda x: digest(["synadapt_roles", x]))
        stop_keys = set(keys[: len(keys) // 2])
        mask = val_df["pair_cell"].isin(stop_keys)
        policy = "disjoint_pair_cell_single_cell_fallback"

    stop_df = val_df[mask].reset_index(drop=True)
    decision_df = val_df[~mask].reset_index(drop=True)
    require_both_classes(stop_df, "outer val stop")
    require_both_classes(decision_df, "outer val decision")
    audit = {
        "policy": policy,
        "stop_rows": int(len(stop_df)),
        "decision_rows": int(len(decision_df)),
        "stop_pos": int(stop_df.loc[stop_df["class_mask"] > 0.5, "label"].sum()),
        "decision_pos": int(decision_df.loc[decision_df["class_mask"] > 0.5, "label"].sum()),
    }
    return stop_df, decision_df, audit


def load_features(dataset_root: Path) -> Dict[str, dict]:
    root = Path(dataset_root)
    fs: Dict[str, dict] = {}
    for key, fname in [("D", "drug_features"), ("G", "cell_features"), ("L", "semantic")]:
        path = root / f"{fname}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing feature file: {path}")
        with np.load(path, allow_pickle=False) as z:
            ids = z["ids"].astype(str)
            x = z["x"].astype(np.float32)
        if len(set(ids)) != len(ids) or not np.isfinite(x).all():
            raise ValueError(f"Invalid feature matrix {key} in {path}")
        fs[key] = {"ids": ids, "x": x, "lookup": {k: i for i, k in enumerate(ids)}}
    return fs


def shuffle_semantic_features(fs: Dict[str, dict], seed: int) -> Dict[str, dict]:
    out = {k: dict(v) for k, v in fs.items()}
    x = out["L"]["x"]
    n = len(x)
    rng = np.random.default_rng(seed + 872314)
    perm = rng.permutation(n)
    if n >= 2:
        for i in range(n):
            if perm[i] == i:
                j = (i + 1) % n
                perm[i], perm[j] = perm[j], perm[i]
    out["L"]["x"] = x[perm].copy()
    return out


def _orthogonalize_L_against_M(
    x_L: np.ndarray,
    x_M: np.ndarray,
    train_idx: list,
    stats: dict,
    ridge_alpha: float = 10.0,
) -> np.ndarray:
    """Project out SMILES-redundant MoLFormer subspace from LLM embeddings L (strictly train-fitted).

    L_ortho = L - (M_aug @ W), where W = argmin ||M_train @ W - L_train||^2 + alpha * ||W||^2.
    Eliminates duplicate chemical structure noise in SMILES-derived MPNet-on-Qwen while preserving
    orthogonal pharmacological/target semantics when present.
    """
    if "L_ortho_W" not in stats:
        m_tr = x_M[train_idx]
        l_tr = x_L[train_idx]
        m_aug = np.hstack([m_tr, np.ones((len(m_tr), 1), dtype=np.float64)])
        # Dual-form ridge solve: (M M^T + alpha I)^{-1} L (fast because n_train_drugs <= 100!)
        k_mat = m_aug @ m_aug.T
        k_mat[np.diag_indices_from(k_mat)] += ridge_alpha
        w = m_aug.T @ np.linalg.solve(k_mat, l_tr)
        stats["L_ortho_W"] = w
    w = stats["L_ortho_W"]
    m_all_aug = np.hstack([x_M, np.ones((len(x_M), 1), dtype=np.float64)])
    l_res = x_L - (m_all_aug @ w)
    return l_res / np.maximum(np.linalg.norm(l_res, axis=1, keepdims=True), 1e-8)


def encode_frames(
    fs: Dict[str, dict],
    train_df: pd.DataFrame,
    frames: Dict[str, pd.DataFrame],
    stats: Optional[dict] = None,
    orthogonalize_llm: bool = True,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], dict]:
    """Train-only normalization for D/G/M and Ridge-orthogonalized unit-norm for L."""
    stats = {} if stats is None else dict(stats)
    encoded: Dict[str, Dict[str, np.ndarray]] = {name: {} for name in frames}
    processed: Dict[str, np.ndarray] = {}

    # 1. Process D, G, M first
    for k in [c for c in ("D", "G", "M") if c in fs]:
        obj = fs[k]
        x = obj["x"].astype(np.float64)
        if k in ("D", "G"):
            if f"{k}_mu" not in stats:
                keys = (
                    train_df["cell_line"].tolist()
                    if k == "G"
                    else train_df["drug1_key"].tolist() + train_df["drug2_key"].tolist()
                )
                v = x[[obj["lookup"][s] for s in keys]]
                mu = v.mean(axis=0)
                sd = v.std(axis=0)
                keep = sd > 1e-8
                sd[~keep] = 1.0
                t = np.tanh((v - mu) / sd)
                mu2 = t.mean(axis=0)
                sd2 = t.std(axis=0)
                sd2[sd2 < 1e-8] = 1.0
                stats.update(
                    {
                        f"{k}_mu": mu,
                        f"{k}_sd": sd,
                        f"{k}_keep": keep,
                        f"{k}_mu2": mu2,
                        f"{k}_sd2": sd2,
                    }
                )
            x = (np.tanh((x - stats[f"{k}_mu"]) / stats[f"{k}_sd"]) - stats[f"{k}_mu2"]) / stats[f"{k}_sd2"]
            x[:, ~stats[f"{k}_keep"].astype(bool)] = 0.0
        elif k == "M":
            if "M_mu" not in stats:
                keys = sorted(get_entities(train_df, "drug"))
                v = x[[obj["lookup"][s] for s in keys]]
                mu = v.mean(axis=0)
                sd = v.std(axis=0)
                sd[sd < 1e-8] = 1.0
                stats["M_mu"] = mu
                stats["M_sd"] = sd
            x = (x - stats["M_mu"]) / stats["M_sd"]
            x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        processed[k] = x

    # 2. Process L (with optional train-fitted orthogonalization against M)
    if "L" in fs:
        obj_l = fs["L"]
        x_l = obj_l["x"].astype(np.float64)
        x_l = x_l / np.maximum(np.linalg.norm(x_l, axis=1, keepdims=True), 1e-8)
        if orthogonalize_llm and "M" in processed and len(fs["M"]["ids"]) == len(obj_l["ids"]):
            # Align M to L's ID order
            m_lookup = fs["M"]["lookup"]
            m_aligned = np.vstack([processed["M"][m_lookup[k]] for k in obj_l["ids"]])
            tr_drugs = sorted(get_entities(train_df, "drug"))
            tr_idx = [obj_l["lookup"][k] for k in tr_drugs]
            x_l = _orthogonalize_L_against_M(x_l, m_aligned, tr_idx, stats)
        processed["L"] = x_l

    for k, x in processed.items():
        lookup = fs[k]["lookup"]
        for name, df in frames.items():
            if k == "G":
                encoded[name]["G"] = x[[lookup[v] for v in df["cell_line"]]].astype(np.float32)
            else:
                encoded[name][f"{k}a"] = x[[lookup[v] for v in df["drug1_key"]]].astype(np.float32)
                encoded[name][f"{k}b"] = x[[lookup[v] for v in df["drug2_key"]]].astype(np.float32)

    return encoded, stats


def compute_ood_context(fs: Dict[str, dict], train_df: pd.DataFrame, query_df: pd.DataFrame) -> np.ndarray:
    """Compute 8-dim strictly train-referenced OOD covariates (symmetric in Drug A/B)."""
    def _nearest_cosine_dist(k: str, col: str) -> np.ndarray:
        obj = fs[k]
        train_ents = sorted(get_entities(train_df, "cell" if k == "G" else "drug"))
        ref = obj["x"][[obj["lookup"][e] for e in train_ents]].astype(np.float64)
        mu = ref.mean(axis=0)
        sd = ref.std(axis=0)
        sd[sd < 1e-8] = 1.0
        ref = (ref - mu) / sd
        ref /= np.maximum(np.linalg.norm(ref, axis=1, keepdims=True), 1e-8)

        val_map = {}
        for e in sorted(set(query_df[col])):
            vec = (obj["x"][obj["lookup"][e]].astype(np.float64) - mu) / sd
            vec /= max(float(np.linalg.norm(vec)), 1e-8)
            val_map[e] = float(np.clip(1.0 - float((ref @ vec).max()), 0.0, 2.0))
        return query_df[col].map(val_map).to_numpy(dtype=np.float32)

    da = _nearest_cosine_dist("D", "drug1_key")
    db = _nearest_cosine_dist("D", "drug2_key")
    if "M" in fs:
        ma = _nearest_cosine_dist("M", "drug1_key")
        mb = _nearest_cosine_dist("M", "drug2_key")
    else:
        ma, mb = da, db
    cg = _nearest_cosine_dist("G", "cell_line")

    seen_drugs = get_entities(train_df, "drug")
    unseen_drugs = (~query_df["drug1_key"].isin(seen_drugs)).to_numpy(int) + (
        ~query_df["drug2_key"].isin(seen_drugs)
    ).to_numpy(int)
    seen_cells = get_entities(train_df, "cell")
    cell_unseen = (~query_df["cell_line"].isin(seen_cells)).to_numpy(dtype=np.float32)

    return np.column_stack(
        [
            np.minimum(da, db),
            np.maximum(da, db),
            np.minimum(ma, mb),
            np.maximum(ma, mb),
            cg,
            (unseen_drugs == 1).astype(np.float32),
            (unseen_drugs == 2).astype(np.float32),
            cell_unseen,
        ]
    ).astype(np.float32)
