#!/usr/bin/env python3
"""Preflight check for SynAdapt on the GPU-server dual-A100 server (non-blocking)."""
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from gpu_selector import query_gpus, select_best_gpu


def main() -> None:
    parser = argparse.ArgumentParser(description="SynAdapt server preflight check")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parent / "config.json"))
    parser.add_argument("--datasets", default="")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    py = Path(cfg["python"])
    if not py.is_file():
        raise FileNotFoundError(f"Configured Python interpreter not found: {py}")

    mf = Path(cfg["molformer"])
    if not mf.is_dir() or not (mf / "config.json").is_file():
        raise FileNotFoundError(f"Local MoLFormer-XL directory missing: {mf}")
    print(f"MOLFORMER_OK {mf}", flush=True)

    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    subprocess.run(
        [
            str(py),
            "-c",
            "import torch, transformers, numpy, pandas, scipy, sklearn; print('DEPS_OK', torch.__version__, transformers.__version__)",
        ],
        env=env,
        check=True,
    )

    target_ds = [x.strip() for x in args.datasets.split(",") if x.strip()] if args.datasets else None
    for ds in cfg["datasets"]:
        if target_ds and ds["name"] not in target_ds:
            continue
        p = Path(ds["data"])
        if not (p / "dataset.json").is_file():
            raise FileNotFoundError(f"Missing dataset.json for {ds['name']}: {p}")
        meta = json.loads((p / "dataset.json").read_text(encoding="utf-8"))
        if meta.get("synthetic"):
            raise ValueError(f"Refusing to run formal benchmark on synthetic dataset: {ds['name']}")
        for feat in ("drug_features.npz", "cell_features.npz", "semantic.npz"):
            if not (p / feat).is_file():
                raise FileNotFoundError(f"Missing {feat} in {p}")
        for sp in meta["splits"]:
            for phase in ("train", "val", "test"):
                f = p / "splits" / sp["name"] / f"{phase}.csv"
                if not f.is_file():
                    raise FileNotFoundError(f"Missing split file: {f}")
        print(f"DATASET_OK {ds['name']} ({len(meta['splits'])} splits)", flush=True)

    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    Path(cfg["molformer_cache"]).mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(out).free / (1024 ** 3)
    print(f"DISK_OK {out} free={free_gib:.1f} GiB", flush=True)
    if free_gib < 10.0:
        raise RuntimeError(f"Insufficient disk space on NAS ({free_gib:.1f} GiB < 10 GiB)")

    try:
        chosen = select_best_gpu(query_gpus())
        print(
            f"GPU_SELECT_OK chosen=GPU{chosen['index']} "
            f"free={chosen['memory_free_mib']:.0f}MiB util={chosen['utilization_gpu']:.0f}% "
            f"procs={chosen['active_processes']} (non-blocking)",
            flush=True,
        )
    except Exception as exc:
        print(f"[WARN] GPU query failed ({exc}); CPU fallback would be used.", flush=True)

    print("PREFLIGHT_SYNADAPT_PASSED", flush=True)


if __name__ == "__main__":
    main()
