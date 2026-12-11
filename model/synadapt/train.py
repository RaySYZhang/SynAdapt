"""GPU-resident fast training & inference engine for SynAdapt (with Double-OOD Cold-Start Simulation)."""
import gc
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
import torch

from .backbone import BaseTower, fit_monotone_platt, try_find_reusable_base
from .cohort_profile import compute_cohort_profile, standardize_continuous_target
from .common import read_json, seal, seed_all, sigmoid_np, verify_seal, write_json
from .data import compute_ood_context, encode_frames, require_both_classes, shuffle_semantic_features
from .model import SynAdaptModel, synadapt_objective

ARMS = ["synadapt_full", "synadapt_no_llm", "synadapt_direct", "synadapt_shuffle_llm"]
ELIGIBLE_ARMS = ["synadapt_full", "synadapt_no_llm"]


def _to_device_dict(z: Dict[str, np.ndarray], device: str) -> Dict[str, torch.Tensor]:
    return {k: torch.as_tensor(v, device=device) for k, v in z.items()}


def _slice_gpu(z_gpu: Dict[str, torch.Tensor], ix: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {k: v[ix] for k, v in z_gpu.items()}


def _apply_cold_start_simulation(b: Dict[str, torch.Tensor], p_drug: float = 0.15) -> Dict[str, torch.Tensor]:
    """Simulate unseen-drug perturbation & OOD context flags during training only.

    Fixes the structural blindspot where `single_unseen == 0` and `double_unseen == 0` on 100%
    of training rows, allowing chem_gate, llm_gate, and EpistemicRegimeAdapter to actively learn
    cold-start double-drug generalization!
    """
    if p_drug <= 0.0:
        return b
    out = dict(b)
    n = len(b["G"])
    dev = b["G"].device
    drop_a = torch.rand(n, device=dev) < p_drug
    drop_b = torch.rand(n, device=dev) < p_drug
    if not (drop_a.any() or drop_b.any()):
        return b

    # Apply mild Gaussian perturbation (std=0.15) to simulated unseen drug views
    if drop_a.any():
        ma = drop_a.unsqueeze(-1).float()
        out["Da"] = b["Da"] + ma * (0.15 * torch.randn_like(b["Da"]))
        out["Ma"] = b["Ma"] + ma * (0.10 * torch.randn_like(b["Ma"]))
    if drop_b.any():
        mb = drop_b.unsqueeze(-1).float()
        out["Db"] = b["Db"] + mb * (0.15 * torch.randn_like(b["Db"]))
        out["Mb"] = b["Mb"] + mb * (0.10 * torch.randn_like(b["Mb"]))

    # Update 8-dim OOD context flags: cols [0:4]=dists, col 5=single_unseen, col 6=double_unseen
    ctx = b["ctx"].clone()
    n_unseen = drop_a.int() + drop_b.int()
    is_single = (n_unseen == 1).float()
    is_double = (n_unseen == 2).float()
    ctx[:, 0] = torch.clamp(ctx[:, 0] + 0.35 * is_double, 0.0, 2.0)
    ctx[:, 1] = torch.clamp(ctx[:, 1] + 0.35 * (n_unseen >= 1).float(), 0.0, 2.0)
    ctx[:, 2] = torch.clamp(ctx[:, 2] + 0.25 * is_double, 0.0, 2.0)
    ctx[:, 3] = torch.clamp(ctx[:, 3] + 0.25 * (n_unseen >= 1).float(), 0.0, 2.0)
    ctx[:, 5] = torch.maximum(ctx[:, 5], is_single)
    ctx[:, 6] = torch.maximum(ctx[:, 6], is_double)
    out["ctx"] = ctx
    return out


def infer_base(model: BaseTower, z: Dict[str, np.ndarray], device: str, batch_size: int = 512) -> np.ndarray:
    model.eval()
    preds = []
    n = len(z["G"])
    with torch.inference_mode():
        for st in range(0, n, batch_size):
            b = {k: torch.as_tensor(v[st : st + batch_size], device=device) for k, v in z.items()}
            preds.append(model(b).detach().cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float64)


def infer_synadapt_gpu(
    model: SynAdaptModel, z_gpu: Dict[str, torch.Tensor], batch_size: int = 1024
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits, sds, ws, betas = [], [], [], []
    n = len(z_gpu["G"])
    with torch.inference_mode():
        for st in range(0, n, batch_size):
            b = {k: v[st : st + batch_size] for k, v in z_gpu.items()}
            lg, w, beta = model(b)
            logits.append(lg.detach().cpu().numpy())
            sds.append(model.member_logits.std(dim=1, unbiased=False).detach().cpu().numpy())
            ws.append(w.detach().cpu().numpy())
            betas.append(beta.detach().cpu().numpy())
    return (
        np.concatenate(logits, axis=0).astype(np.float64),
        np.concatenate(sds, axis=0).astype(np.float64),
        np.concatenate(ws, axis=0).astype(np.float64),
        np.concatenate(betas, axis=0).astype(np.float64),
    )


def _train_base_tower(
    model: BaseTower,
    z_train: Dict[str, np.ndarray],
    z_stop: Dict[str, np.ndarray],
    tr_df: pd.DataFrame,
    stop_df: pd.DataFrame,
    tcfg: dict,
    seed: int,
    device: str,
    kind: str = "base",
) -> List[dict]:
    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["base_lr"]), eps=1e-7)
    batch_size = int(tcfg["base_batch_size"])
    min_bs = int(tcfg.get("min_batch_size", 64))
    epochs = int(tcfg["base_epochs"])
    patience = int(tcfg["base_patience"])

    z_tr_gpu = {k: torch.as_tensor(z_train[k], device=device) for k in ("Da", "Db", "G")}
    tr_loewe_gpu = torch.as_tensor(tr_df["loewe"].to_numpy(dtype=np.float32), device=device)
    loewe_min = float(tr_df["loewe"].min())

    stop_mask = stop_df["class_mask"].to_numpy() > 0.5
    stop_y = stop_df["label"].to_numpy(dtype=int)[stop_mask]
    stop_loewe = stop_df["loewe"].to_numpy(dtype=np.float64)

    best_score = -float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bad = 0
    hist = []
    n_tr = len(tr_df)

    for ep in range(1, epochs + 1):
        t0 = time.monotonic()
        while True:
            try:
                model.train()
                perm = torch.as_tensor(np.random.default_rng(seed + ep).permutation(2 * n_tr), device=device)
                ep_losses = []
                for st in range(0, 2 * n_tr, batch_size):
                    tags = perm[st : st + batch_size]
                    ix = tags % n_tr
                    sw = (tags >= n_tr)[:, None]
                    da = z_tr_gpu["Da"][ix]
                    db = z_tr_gpu["Db"][ix]
                    b = {"Da": torch.where(sw, db, da), "Db": torch.where(sw, da, db), "G": z_tr_gpu["G"][ix]}
                    pred = model.ordered(b)
                    target = tr_loewe_gpu[ix]
                    weight = torch.log(target - loewe_min + np.e)
                    loss = (weight * (pred - target).square()).mean()
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite base training loss")
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    ep_losses.append(float(loss.detach()))
                break
            except torch.cuda.OutOfMemoryError:
                if device.startswith("cuda") and batch_size > min_bs:
                    batch_size = max(min_bs, batch_size // 2)
                    torch.cuda.empty_cache()
                    print(f"[OOM_FALLBACK] {kind} reduced batch_size to {batch_size}", flush=True)
                else:
                    raise

        pred_stop = infer_base(model, z_stop, device)
        score = (
            -float(np.mean((pred_stop - stop_loewe) ** 2))
            if kind == "reg"
            else float(average_precision_score(stop_y, pred_stop[stop_mask]))
        )
        if score > best_score + 1e-7:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1

        hist.append({"epoch": ep, "stop_score": score, "loss": float(np.mean(ep_losses)), "sec": round(time.monotonic() - t0, 2)})
        if ep == 1 or ep % 15 == 0 or bad == 0:
            print(f"FIT {kind} ep={ep} stop_score={score:.6f} sec={hist[-1]['sec']}s", flush=True)
        if bad >= patience:
            break

    del z_tr_gpu, tr_loewe_gpu
    model.load_state_dict(best_state)
    return hist


def _train_v5_arm(
    model: SynAdaptModel,
    z_tr_gpu: Dict[str, torch.Tensor],
    z_st_gpu: Dict[str, torch.Tensor],
    tr_y_gpu: torch.Tensor,
    tr_mask_gpu: torch.Tensor,
    tr_aux_gpu: torch.Tensor,
    tr_cell_gpu: torch.Tensor,
    stop_y: np.ndarray,
    stop_mask: np.ndarray,
    profile: dict,
    tcfg: dict,
    seed: int,
    device: str,
    arm: str,
) -> Tuple[List[dict], int]:
    epochs = int(tcfg["res_epochs"])
    patience = int(tcfg["res_patience"])
    batch_size = int(tcfg["res_batch_size"])
    min_bs = int(tcfg.get("min_batch_size", 64))
    aux_w = float(profile["auto_aux_weight"])
    cold_p = float(tcfg.get("cold_start_drug_prob", 0.0))

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(tcfg["res_lr"]),
        weight_decay=float(tcfg["res_weight_decay"]),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)

    best_score = -float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_ep = 0
    bad = 0
    hist = []
    n_tr = len(tr_y_gpu)

    for ep in range(1, epochs + 1):
        t0 = time.monotonic()
        while True:
            try:
                model.train()
                order = torch.as_tensor(np.random.default_rng(seed + 100 * ep).permutation(n_tr), device=device)
                ep_losses = []
                for st in range(0, n_tr, batch_size):
                    ix = order[st : st + batch_size]
                    b = _apply_cold_start_simulation(_slice_gpu(z_tr_gpu, ix), p_drug=cold_p)
                    _, mod_w, _ = model(b)
                    loss = synadapt_objective(
                        model.member_logits,
                        model.member_aux_regs,
                        mod_w,
                        tr_y_gpu[ix],
                        tr_mask_gpu[ix],
                        tr_aux_gpu[ix],
                        tr_cell_gpu[ix],
                        aux_weight=aux_w,
                        cell_rank_w=float(tcfg.get("cell_rank_weight", 0.10)),
                        global_rank_w=float(tcfg.get("global_rank_weight", 0.05)),
                        llm_l2_w=float(tcfg.get("llm_l2_weight", 0.005)),
                    )
                    if not torch.isfinite(loss):
                        raise ValueError(f"Non-finite loss in arm {arm}")
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                    opt.step()
                    ep_losses.append(float(loss.detach()))
                break
            except torch.cuda.OutOfMemoryError:
                if device.startswith("cuda") and batch_size > min_bs:
                    batch_size = max(min_bs, batch_size // 2)
                    torch.cuda.empty_cache()
                    print(f"[OOM_FALLBACK] {arm} reduced batch_size to {batch_size}", flush=True)
                else:
                    raise

        sched.step()
        pred_stop, _, stop_w, stop_beta = infer_synadapt_gpu(model, z_st_gpu)
        score = float(average_precision_score(stop_y, pred_stop[stop_mask]))
        if score > best_score + 1e-7:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_ep = ep
            bad = 0
        else:
            bad += 1

        sec = round(time.monotonic() - t0, 2)
        mw = stop_w.mean(axis=0)
        hist.append(
            {
                "epoch": ep,
                "stop_ap": score,
                "loss": float(np.mean(ep_losses)),
                "w_D": float(mw[0]),
                "w_M": float(mw[1]),
                "w_L": float(mw[2]),
                "beta": float(np.mean(stop_beta)),
                "sec": sec,
            }
        )
        if ep == 1 or ep % 20 == 0 or bad == 0:
            print(
                f"FIT {arm} ep={ep} stop_AP={score:.6f} w=(D:{mw[0]:.2f},M:{mw[1]:.2f},L:{mw[2]:.3f}) beta={float(np.mean(stop_beta)):.2f} sec={sec}s",
                flush=True,
            )
        if bad >= patience:
            break

    model.load_state_dict(best_state)
    return hist, best_ep


def fit_unit(
    unit_dir: Path,
    fs: Dict[str, dict],
    tr_df: pd.DataFrame,
    stop_df: pd.DataFrame,
    tcfg: dict,
    seed: int,
    device: str,
    identity: dict,
    reuse_roots: Optional[List[str]] = None,
    dataset_name: str = "",
    split: str = "",
) -> None:
    unit_dir = Path(unit_dir)
    unit_dir.mkdir(parents=True, exist_ok=True)
    if (unit_dir / "identity.json").exists() and read_json(unit_dir / "identity.json") != identity:
        raise ValueError(f"Unit identity changed at {unit_dir}")
    write_json(unit_dir / "identity.json", identity)
    if (unit_dir / "done.json").exists():
        verify_seal(unit_dir, "done.json")
        return

    require_both_classes(tr_df, "unit train")
    require_both_classes(stop_df, "unit stop")
    torch.set_num_threads(2)

    profile = compute_cohort_profile(tr_df)
    print(
        f"[COHORT_PROFILE] drugs={profile['n_cls_drugs']} r_unlabeled={profile['r_unlabeled']} "
        f"support={profile['entity_support']} -> auto_aux_w={profile['auto_aux_weight']} "
        f"auto_beta0={profile['auto_beta_0']}",
        flush=True,
    )

    reused_from = None
    if reuse_roots:
        reused_dir = try_find_reusable_base(reuse_roots, dataset_name, split, seed)
        if reused_dir is not None:
            reused_from = str(reused_dir)

    dims = {k: int(v["x"].shape[1]) for k, v in fs.items()}

    reused_ok = False
    if reused_from is not None:
        src = Path(reused_from)
        ckpt_state = torch.load(src / "base.pt", map_location=device, weights_only=True)
        base_model = BaseTower(dims, width=int(tcfg["base_width"])).to(device)
        cur_state = base_model.state_dict()
        shapes_match = (
            set(ckpt_state.keys()) == set(cur_state.keys())
            and all(tuple(ckpt_state[k].shape) == tuple(cur_state[k].shape) for k in cur_state)
        )
        if shapes_match:
            prior_stats = dict(np.load(src / "normalization.npz", allow_pickle=False))
            prior_stats.pop("L_ortho_W", None)
            z, stats = encode_frames(fs, tr_df, {"train": tr_df, "stop": stop_df}, stats=prior_stats, orthogonalize_llm=True)
            np.savez_compressed(unit_dir / "normalization.npz", **stats)
            base_model.load_state_dict(ckpt_state, strict=True)
            torch.save(base_model.state_dict(), unit_dir / "base.pt")
            if (src / "reg.pt").is_file():
                torch.save(torch.load(src / "reg.pt", map_location="cpu", weights_only=True), unit_dir / "reg.pt")
            print(f"[REUSE_BASE] Reused sealed base.pt from {src}", flush=True)
            reused_ok = True
        else:
            print(f"[REUSE_BASE_SKIP] Shape mismatch vs {src} (e.g. smoke width={tcfg['base_width']}); training base cleanly.", flush=True)
            reused_from = None
            del base_model, ckpt_state
    if not reused_ok:
        z, stats = encode_frames(fs, tr_df, {"train": tr_df, "stop": stop_df}, orthogonalize_llm=True)
        np.savez_compressed(unit_dir / "normalization.npz", **stats)
        seed_all(seed)
        base_model = BaseTower(dims, width=int(tcfg["base_width"])).to(device)
        base_hist = _train_base_tower(base_model, z["train"], z["stop"], tr_df, stop_df, tcfg, seed, device, kind="base")
        torch.save(base_model.state_dict(), unit_dir / "base.pt")
        write_json(unit_dir / "base_history.json", base_hist)

        seed_all(seed)
        reg_model = BaseTower(dims, width=int(tcfg["base_width"])).to(device)
        reg_hist = _train_base_tower(reg_model, z["train"], z["stop"], tr_df, stop_df, tcfg, seed, device, kind="reg")
        torch.save(reg_model.state_dict(), unit_dir / "reg.pt")
        write_json(unit_dir / "reg_history.json", reg_hist)
        del reg_model
        gc.collect()

    raw_stop = infer_base(base_model, z["stop"], device)
    a0, c0 = fit_monotone_platt(raw_stop, stop_df["label"].to_numpy(), stop_df["class_mask"].to_numpy() > 0.5)
    raw_train = infer_base(base_model, z["train"], device)
    z["train"]["_base_logit"] = (a0 * raw_train + c0).astype(np.float32)
    z["stop"]["_base_logit"] = (a0 * raw_stop + c0).astype(np.float32)
    del base_model
    gc.collect()

    z["train"]["ctx"] = compute_ood_context(fs, tr_df, tr_df)
    z["stop"]["ctx"] = compute_ood_context(fs, tr_df, stop_df)

    z_tr_gpu = _to_device_dict(z["train"], device)
    z_st_gpu = _to_device_dict(z["stop"], device)
    tr_y_gpu = torch.as_tensor(tr_df["label"].to_numpy(dtype=np.float32), device=device)
    tr_mask_gpu = torch.as_tensor(tr_df["class_mask"].to_numpy() > 0.5, device=device)
    tr_aux_gpu = torch.as_tensor(
        standardize_continuous_target(tr_df["loewe"].to_numpy(), profile), device=device
    )
    _, tr_cell_ids = np.unique(tr_df["cell_line"].to_numpy(dtype=str), return_inverse=True)
    tr_cell_gpu = torch.as_tensor(tr_cell_ids.astype(np.int64), device=device)

    stop_mask = stop_df["class_mask"].to_numpy() > 0.5
    stop_y = stop_df["label"].to_numpy(dtype=int)[stop_mask]

    meta = {
        "version": "SynAdapt",
        "dims": dims,
        "tcfg": tcfg,
        "seed": seed,
        "cohort_profile": profile,
        "reused_base_from": reused_from,
        "base_platt": [a0, c0],
        "calibration": {},
        "best_epochs": {},
    }

    for arm in ARMS:
        seed_all(seed)
        if arm == "synadapt_shuffle_llm":
            sf = shuffle_semantic_features(fs, seed)
            ez, _ = encode_frames(sf, tr_df, {"train": tr_df, "stop": stop_df}, stats=stats, orthogonalize_llm=True)
            tr_in = dict(z_tr_gpu, La=torch.as_tensor(ez["train"]["La"], device=device), Lb=torch.as_tensor(ez["train"]["Lb"], device=device))
            st_in = dict(z_st_gpu, La=torch.as_tensor(ez["stop"]["La"], device=device), Lb=torch.as_tensor(ez["stop"]["Lb"], device=device))
        else:
            tr_in, st_in = z_tr_gpu, z_st_gpu

        model = SynAdaptModel(
            dims=dims,
            arm=arm,
            hidden=int(tcfg["res_hidden"]),
            n_members=int(tcfg["n_members"]),
            ctx_dim=8,
            regime_init_bias=float(profile["auto_regime_bias"]),
        ).to(device)
        hist, best_ep = _train_v5_arm(
            model, tr_in, st_in, tr_y_gpu, tr_mask_gpu, tr_aux_gpu, tr_cell_gpu, stop_y, stop_mask, profile, tcfg, seed, device, arm
        )
        stop_logits, _, _, _ = infer_synadapt_gpu(model, st_in)
        cal_a, cal_c = fit_monotone_platt(
            stop_logits, stop_df["label"].to_numpy(), stop_df["class_mask"].to_numpy() > 0.5
        )
        meta["calibration"][arm] = [cal_a, cal_c]
        meta["best_epochs"][arm] = int(best_ep)
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, unit_dir / f"{arm}.pt")
        write_json(unit_dir / f"{arm}_history.json", hist)
        del model
        if arm == "synadapt_shuffle_llm":
            del tr_in, st_in
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del z_tr_gpu, z_st_gpu, tr_y_gpu, tr_mask_gpu, tr_aux_gpu, tr_cell_gpu
    write_json(unit_dir / "meta.json", meta)
    sealed_files = ["identity.json", "normalization.npz", "meta.json", "base.pt"] + [f"{a}.pt" for a in ARMS]
    if (unit_dir / "reg.pt").is_file():
        sealed_files.append("reg.pt")
    seal(unit_dir, sealed_files, manifest_name="done.json")


def predict_unit(
    unit_dir: Path,
    fs: Dict[str, dict],
    tr_df: pd.DataFrame,
    query_df: pd.DataFrame,
    device: str,
) -> Dict[str, object]:
    unit_dir = Path(unit_dir)
    verify_seal(unit_dir, "done.json")
    meta = read_json(unit_dir / "meta.json")
    tcfg = meta["tcfg"]
    dims = meta["dims"]
    profile = meta["cohort_profile"]
    stats = dict(np.load(unit_dir / "normalization.npz", allow_pickle=False))

    z_all, _ = encode_frames(fs, tr_df, {"query": query_df}, stats=stats, orthogonalize_llm=True)
    zq = z_all["query"]

    base_model = BaseTower(dims, width=int(tcfg["base_width"])).to(device)
    base_model.load_state_dict(torch.load(unit_dir / "base.pt", map_location=device, weights_only=True), strict=True)
    raw_base = infer_base(base_model, zq, device)
    a0, c0 = meta["base_platt"]
    b_cal = (a0 * raw_base + c0).astype(np.float32)
    zq["_base_logit"] = b_cal
    zq["ctx"] = compute_ood_context(fs, tr_df, query_df)

    reg_pred = np.full(len(query_df), np.nan, dtype=np.float64)
    if (unit_dir / "reg.pt").is_file():
        base_model.load_state_dict(torch.load(unit_dir / "reg.pt", map_location=device, weights_only=True), strict=True)
        reg_pred = infer_base(base_model, zq, device)
    del base_model

    zq_gpu = _to_device_dict(zq, device)
    probs: Dict[str, np.ndarray] = {"base": sigmoid_np(b_cal)}
    mod_weights: Dict[str, np.ndarray] = {}
    regime_betas: Dict[str, np.ndarray] = {}
    spreads: Dict[str, np.ndarray] = {}

    for arm in ARMS:
        if arm == "synadapt_shuffle_llm":
            sf = shuffle_semantic_features(fs, int(meta["seed"]))
            ez, _ = encode_frames(sf, tr_df, {"query": query_df}, stats=stats, orthogonalize_llm=True)
            in_gpu = dict(zq_gpu, La=torch.as_tensor(ez["query"]["La"], device=device), Lb=torch.as_tensor(ez["query"]["Lb"], device=device))
        else:
            in_gpu = zq_gpu

        model = SynAdaptModel(
            dims=dims,
            arm=arm,
            hidden=int(tcfg["res_hidden"]),
            n_members=int(tcfg["n_members"]),
            ctx_dim=8,
            regime_init_bias=float(profile["auto_regime_bias"]),
        ).to(device)
        model.load_state_dict(torch.load(unit_dir / f"{arm}.pt", map_location=device, weights_only=True), strict=True)
        raw_logits, sd, w, beta = infer_synadapt_gpu(model, in_gpu)
        cal_a, cal_c = meta["calibration"][arm]
        probs[arm] = sigmoid_np(cal_a * raw_logits + cal_c)
        mod_weights[arm] = w
        regime_betas[arm] = beta
        spreads[arm] = sd
        del model
        if arm == "synadapt_shuffle_llm":
            del in_gpu

    del zq_gpu
    return {
        "probs": probs,
        "mod_weights": mod_weights,
        "regime_betas": regime_betas,
        "spreads": spreads,
        "reg": reg_pred,
        "cohort_profile": profile,
    }
