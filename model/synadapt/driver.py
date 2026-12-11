"""Main experiment driver for SynAdapt (Dataset-Agnostic Quad-Adaptation)."""
import argparse
import gc
import json
import time
import zipfile
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch

from .common import digest, read_json, seal, sha256_file, write_json
from .data import (
    load_features,
    load_split_frame,
    partition_validation,
    tag_drug_ood,
    verify_outer_isolation,
)
from .metrics import evaluate_predictions, find_val_mcc_threshold, ood_group_masks
from .molformer import ensure_molformer_features
from .selection import mix_predictions, select_candidate
from .train import ARMS, ELIGIBLE_ARMS, fit_unit, predict_unit


def build_review_zip(run_dir: Path, ds_name: str, mode_tag: str) -> Path:
    ds_root = run_dir / ds_name
    rep = ds_root / "report"
    zip_path = ds_root / f"review_synadapt_{ds_name}_{mode_tag}.zip"
    tmp_path = zip_path.with_suffix(".tmp")
    files = list(rep.glob("*")) + [
        ds_root / "plan.json",
        ds_root / "selection_frozen.json",
        ds_root / "evaluation_complete.json",
    ]
    omitted = []
    with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            if p.is_file() and p.stat().st_size < 2_500_000:
                zf.write(p, str(p.relative_to(ds_root)))
            elif p.is_file():
                omitted.append(str(p.relative_to(ds_root)))
        zf.writestr("omitted.json", json.dumps(omitted, indent=2))
    tmp_path.replace(zip_path)
    return zip_path


def run_dataset(
    run_dir: Path,
    ds_cfg: dict,
    cfg: dict,
    seeds: List[int],
    mode: str,
    device: str,
    reuse_base: bool,
    max_splits: int = 0,
) -> Path:
    ds_name = ds_cfg["name"]
    ds_path = Path(ds_cfg["data"])
    ds_meta = read_json(ds_path / "dataset.json")
    splits = [s["name"] for s in ds_meta["splits"]]
    if mode == "smoke":
        splits = splits[:2]
        seeds = seeds[:1]
    elif max_splits > 0:
        splits = splits[:max_splits]

    tcfg = dict(cfg["training"])
    if mode == "smoke":
        tcfg.update(cfg["smoke"])

    ds_root = run_dir / ds_name
    ds_root.mkdir(parents=True, exist_ok=True)
    plan = {
        "model": "SynAdapt",
        "dataset": ds_name,
        "data_path": str(ds_path),
        "molformer_path": cfg["molformer"],
        "mode": mode,
        "splits": splits,
        "seeds": seeds,
        "arms": ARMS,
        "eligible_arms": ELIGIBLE_ARMS,
        "training": tcfg,
        "selection": cfg["selection"],
        "reuse_base": reuse_base,
    }
    plan_path = ds_root / "plan.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        print(f"[INFO] Resuming existing plan at {plan_path}", flush=True)
        plan = read_json(plan_path)
        splits = plan["splits"]
        seeds = plan["seeds"]
        tcfg = plan["training"]
    else:
        write_json(plan_path, plan)

    plan_sha = sha256_file(plan_path)
    fs = load_features(ds_path)
    fs["M"] = ensure_molformer_features(
        dataset_name=ds_name,
        dataset_root=ds_path,
        drug_ids=fs["D"]["ids"],
        model_path=cfg["molformer"],
        cache_root=Path(cfg["molformer_cache"]),
        device=device,
    )

    reuse_roots = ds_cfg.get("reuse_base_search_roots", []) if reuse_base else []
    t_ds_start = time.monotonic()

    # --- Phase 1: Train all (split, seed) units ---
    val_cache = {}
    for split in splits:
        ood_mode = split.split("_")[0]
        sp_dir = ds_path / "splits" / split
        tr_df = load_split_frame(sp_dir / "train.csv")
        va_df = load_split_frame(sp_dir / "val.csv")
        verify_outer_isolation(tr_df, va_df, ood_mode, name="val")
        stop_df, decision_df, val_audit = partition_validation(va_df)
        decision_tagged = tag_drug_ood(decision_df, tr_df, ood_mode)
        val_cache[split] = {"mode": ood_mode, "frames": [], "preds": [], "audit": val_audit}

        for seed in seeds:
            unit_dir = ds_root / "units" / split / str(seed)
            ident = {
                "plan_sha": plan_sha,
                "dataset": ds_name,
                "split": split,
                "seed": seed,
                "train_ids": digest(sorted(tr_df["row_id"])),
                "stop_ids": digest(sorted(stop_df["row_id"])),
            }
            print(f"\n=== [TRAIN release] {ds_name} | {split} | seed={seed} ===", flush=True)
            t_u = time.monotonic()
            fit_unit(
                unit_dir=unit_dir,
                fs=fs,
                tr_df=tr_df,
                stop_df=stop_df,
                tcfg=tcfg,
                seed=seed,
                device=device,
                identity=ident,
                reuse_roots=reuse_roots,
                dataset_name=ds_name,
                split=split,
            )
            print(f"[UNIT_TIME] {ds_name}/{split}/{seed} finished in {(time.monotonic()-t_u)/60:.2f} min", flush=True)
            pred_val = predict_unit(unit_dir, fs, tr_df, decision_tagged, device)
            val_cache[split]["frames"].append(decision_tagged)
            val_cache[split]["preds"].append(pred_val)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # --- Phase 2: Freeze subgroup-decoupled validation selections ---
    choices = {}
    mcc_thresholds = {}
    for split in splits:
        vc = val_cache[split]
        frames = vc["frames"]
        base_probs = [p["probs"]["base"] for p in vc["preds"]]
        cand_map = {arm: [p["probs"][arm] for p in vc["preds"]] for arm in ELIGIBLE_ARMS}
        sel = select_candidate(frames, base_probs, cand_map, vc["mode"], cfg["selection"])
        sel["validation_partition"] = vc["audit"]
        choices[split] = sel

        sel_cfg = sel["selected"]
        th_list = {}
        for seed, d_val, p_val in zip(seeds, frames, vc["preds"]):
            m = d_val["class_mask"].to_numpy() > 0.5
            y_v = d_val["label"].to_numpy(dtype=int)[m]
            p_b = p_val["probs"]["base"]
            p_sel = (
                mix_predictions(
                    d_val, p_b, p_val["probs"][sel_cfg["arm"]], sel_cfg["alpha"], sel_cfg.get("group_alpha", {})
                )
                if sel_cfg["arm"] != "base"
                else p_b
            )
            th_list[str(seed)] = {
                "base": find_val_mcc_threshold(y_v, p_b[m]),
                "selected": find_val_mcc_threshold(y_v, p_sel[m]),
            }
        mcc_thresholds[split] = th_list

    freeze_payload = {"plan_sha": plan_sha, "choices": choices, "mcc_thresholds": mcc_thresholds}
    freeze_path = ds_root / "selection_frozen.json"
    write_json(freeze_path, freeze_payload)
    freeze_sha = sha256_file(freeze_path)
    print(f"\n=== [SELECTION_FROZEN release] {ds_name} | sha={freeze_sha[:12]} ===", flush=True)

    # --- Phase 3: Evaluate on held-out test splits & export quad-adaptation telemetry ---
    metric_rows = []
    adapt_rows = []
    for split in splits:
        ood_mode = split.split("_")[0]
        sp_dir = ds_path / "splits" / split
        tr_df = load_split_frame(sp_dir / "train.csv")
        va_df = load_split_frame(sp_dir / "val.csv")
        te_df = load_split_frame(sp_dir / "test.csv")
        verify_outer_isolation(tr_df, te_df, ood_mode, name="test")
        if set(te_df["pair_cell"]) & set(va_df["pair_cell"]):
            raise ValueError(f"Pair-cell overlap between val and test in {split}")
        te_tagged = tag_drug_ood(te_df, tr_df, ood_mode)
        sel_cfg = choices[split]["selected"]

        for seed in seeds:
            unit_dir = ds_root / "units" / split / str(seed)
            out_te = predict_unit(unit_dir, fs, tr_df, te_tagged, device)
            p_base = out_te["probs"]["base"]
            p_sel = (
                mix_predictions(
                    te_tagged, p_base, out_te["probs"][sel_cfg["arm"]], sel_cfg["alpha"], sel_cfg.get("group_alpha", {})
                )
                if sel_cfg["arm"] != "base"
                else p_base
            )
            reg_pred = out_te["reg"]
            prof = out_te["cohort_profile"]

            pred_df = te_tagged.copy()
            pred_df["score"] = p_sel
            pred_df["base_score"] = p_base
            for arm in ARMS:
                pred_df[f"prob_{arm}"] = out_te["probs"][arm]
            w_full = out_te["mod_weights"]["synadapt_full"]
            pred_df["w_D_full"] = w_full[:, 0]
            pred_df["w_M_full"] = w_full[:, 1]
            pred_df["w_L_full"] = w_full[:, 2]
            pred_df["beta_regime_full"] = out_te["regime_betas"]["synadapt_full"]
            pred_df["epistemic_sd_full"] = out_te["spreads"]["synadapt_full"]
            pred_df["regression_score"] = reg_pred
            pred_df.to_csv(unit_dir / "predictions_test.csv.gz", index=False)
            seal(unit_dir, ["predictions_test.csv.gz"], manifest_name="test_done.json")

            th_info = mcc_thresholds[split][str(seed)]
            models_to_eval = {
                "SynAdapt_selected": (p_sel, th_info["selected"]),
                "SynAdapt_full": (out_te["probs"]["synadapt_full"], None),
                "SynAdapt_no_llm": (out_te["probs"]["synadapt_no_llm"], None),
                "SynAdapt_direct": (out_te["probs"]["synadapt_direct"], None),
                "SynAdapt_shuffle_llm": (out_te["probs"]["synadapt_shuffle_llm"], None),
                "Calibrated_Base": (p_base, th_info["base"]),
            }
            grp_masks = ood_group_masks(te_tagged, ood_mode)
            for model_name, (p_vec, mcc_t) in models_to_eval.items():
                for grp_name, mask_arr in grp_masks.items():
                    m_res = evaluate_predictions(
                        te_tagged.loc[mask_arr], p_vec[mask_arr], reg_pred[mask_arr], mcc_threshold=mcc_t
                    )
                    metric_rows.append(
                        {
                            "dataset": ds_name,
                            "split": split,
                            "seed": seed,
                            "model": model_name,
                            "group": grp_name,
                            **m_res,
                        }
                    )

            ga = sel_cfg.get("group_alpha", {})
            adapt_rows.append(
                {
                    "dataset": ds_name,
                    "split": split,
                    "seed": seed,
                    "selected_arm": sel_cfg["arm"],
                    "alpha": sel_cfg["alpha"],
                    "alpha_single": ga.get("drug_single", sel_cfg["alpha"]),
                    "alpha_double": ga.get("drug_double", sel_cfg["alpha"]),
                    "val_gain": sel_cfg["gain"],
                    "auto_aux_weight": prof["auto_aux_weight"],
                    "auto_beta_0": prof["auto_beta_0"],
                    "entity_support": prof["entity_support"],
                    "mean_w_D": float(w_full[:, 0].mean()),
                    "mean_w_M": float(w_full[:, 1].mean()),
                    "mean_w_L": float(w_full[:, 2].mean()),
                    "mean_beta_regime": float(out_te["regime_betas"]["synadapt_full"].mean()),
                    "mean_epistemic_sd": float(out_te["spreads"]["synadapt_full"].mean()),
                    "fallback": sel_cfg["arm"] == "base" or (sel_cfg["alpha"] == 0.0 and not any(v > 0 for v in ga.values())),
                }
            )

    # --- Phase 4: Aggregate reports ---
    rep_dir = ds_root / "report"
    rep_dir.mkdir(parents=True, exist_ok=True)
    df_seed = pd.DataFrame(metric_rows)
    df_seed.to_csv(rep_dir / "per_seed.csv", index=False)

    num_cols = [
        "AP",
        "AP_prior10",
        "PR_AUC_trapz",
        "AUROC",
        "P_at_5pct",
        "EF_at_5pct",
        "Cell_P_at_5pct",
        "Brier",
        "MCC",
        "RMSE",
        "MAE",
    ]
    df_fold = df_seed.groupby(["dataset", "model", "group", "split"], as_index=False)[num_cols].mean()
    df_fold.to_csv(rep_dir / "per_fold.csv", index=False)

    df_sum = df_fold.groupby(["dataset", "model", "group"], as_index=False)[num_cols].mean()
    df_sum.to_csv(rep_dir / "summary.csv", index=False)

    df_adapt = pd.DataFrame(adapt_rows)
    df_adapt.to_csv(rep_dir / "adaptation_telemetry.csv", index=False)

    elapsed_min = round((time.monotonic() - t_ds_start) / 60.0, 2)
    adopt_rate = 1.0 - float(df_adapt["fallback"].mean()) if len(df_adapt) else 0.0
    md_lines = [
        f"# SynAdapt Evaluation Report ({ds_name} | mode={mode})",
        "",
        f"- Seeds: `{seeds}` | Splits: `{len(splits)}` | Adoption rate: **{adopt_rate*100:.1f}%** | Elapsed: **{elapsed_min} min**",
        "- Framework: Quad-Adaptation (Biological Bilinear + Zero-Floor Sparse LLM Gate + Epistemic Dual-Regime + Automatic Cohort-Quality Adaptation).",
        "",
        "## Summary Metrics",
        "",
        "```text",
        df_sum[["model", "group", "AP", "AP_prior10", "AUROC", "P_at_5pct", "Cell_P_at_5pct", "Brier", "RMSE"]].to_string(
            index=False, float_format=lambda x: f"{x:.4f}"
        ),
        "```",
    ]
    (rep_dir / "RESULTS.md").write_text("\n".join(md_lines), encoding="utf-8")

    write_json(
        ds_root / "evaluation_complete.json",
        {
            "complete": True,
            "model": "SynAdapt",
            "dataset": ds_name,
            "mode": mode,
            "smoke": mode == "smoke",
            "elapsed_minutes": elapsed_min,
            "freeze_sha": freeze_sha,
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    zip_path = build_review_zip(run_dir, ds_name, mode)
    print(f"\n=== [REVIEW_READY] {zip_path} ({elapsed_min} min) ===", flush=True)
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="SynAdapt Experiment Driver")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--mode", choices=["smoke", "fast_probe", "single_seed_all", "formal"], default="single_seed_all")
    parser.add_argument("--datasets", default="")
    parser.add_argument("--seeds", default="")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reuse-base", action="store_true")
    parser.add_argument("--max-splits", type=int, default=0)
    args = parser.parse_args()

    cfg = read_json(Path(args.config))
    run_dir = Path(args.run).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.seeds:
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    elif args.mode in ("smoke", "fast_probe", "single_seed_all"):
        seeds = cfg.get("fast_probe_seeds", [42])
    else:
        seeds = cfg.get("seeds", [42, 123, 3407])

    all_ds = {d["name"]: d for d in cfg["datasets"]}
    if args.datasets:
        target_names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    elif args.mode in ("smoke", "fast_probe"):
        target_names = [cfg["datasets"][0]["name"]]
    else:
        target_names = [d["name"] for d in cfg["datasets"]]

    state_path = run_dir / "state.json"
    reviews = []
    for ds_name in target_names:
        if ds_name not in all_ds:
            raise ValueError(f"Unknown dataset '{ds_name}'. Available: {list(all_ds)}")
        write_json(
            state_path,
            {
                "status": "running",
                "version": "SynAdapt",
                "dataset": ds_name,
                "mode": args.mode,
                "device": args.device,
                "seeds": seeds,
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        )
        zp = run_dataset(
            run_dir=run_dir,
            ds_cfg=all_ds[ds_name],
            cfg=cfg,
            seeds=seeds,
            mode=args.mode,
            device=args.device,
            reuse_base=args.reuse_base,
            max_splits=args.max_splits,
        )
        reviews.append(str(zp))

    write_json(
        state_path,
        {
            "status": "all_complete",
            "version": "SynAdapt",
            "mode": args.mode,
            "reviews": reviews,
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    print("ALL_COMPLETE", json.dumps(reviews), flush=True)


if __name__ == "__main__":
    main()
