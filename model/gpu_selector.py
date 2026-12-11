#!/usr/bin/env python3
"""Non-blocking best-effort GPU selector for multi-GPU servers (e.g., 2x A100).

Design principle:
- Never block or hang on hard memory/utilization thresholds.
- Always inspect live nvidia-smi telemetry (free memory, GPU utilization, active process count).
- Immediately pick the GPU with the most available resources so new experiments launch smoothly
  even while another job (e.g., v22_refit on GPU1) is actively running.
"""
import argparse
import json
import os
import subprocess
import sys
from typing import Dict, List, Any


def query_gpus() -> List[Dict[str, Any]]:
    """Query live GPU metrics via nvidia-smi."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.free,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.PIPE)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"nvidia-smi unavailable: {exc}") from exc

    # Query active compute processes per GPU UUID
    proc_counts: Dict[str, int] = {}
    proc_cmd = [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,used_memory",
        "--format=csv,noheader,nounits",
    ]
    try:
        p_out = subprocess.check_output(proc_cmd, text=True, stderr=subprocess.DEVNULL)
        for line in p_out.splitlines():
            parts = [v.strip() for v in line.split(",")]
            if len(parts) >= 2 and parts[0]:
                proc_counts[parts[0]] = proc_counts.get(parts[0], 0) + 1
    except Exception:
        pass

    gpus: List[Dict[str, Any]] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = [v.strip() for v in line.split(",")]
        if len(parts) < 7:
            continue
        idx = int(parts[0])
        uuid = parts[1]
        name = parts[2]
        mem_free = float(parts[3])
        mem_total = float(parts[4])
        mem_used = float(parts[5])
        util = float(parts[6])
        gpus.append(
            {
                "index": idx,
                "uuid": uuid,
                "name": name,
                "memory_free_mib": mem_free,
                "memory_total_mib": mem_total,
                "memory_used_mib": mem_used,
                "memory_free_ratio": round(mem_free / max(mem_total, 1.0), 4),
                "utilization_gpu": util,
                "active_processes": proc_counts.get(uuid, 0),
            }
        )
    return gpus


def select_best_gpu(gpus: List[Dict[str, Any]], allow_indices: List[int] = None) -> Dict[str, Any]:
    """Select the GPU with the most remaining resources without any hard blocking threshold.

    Ranking rule:
    1. Bucket free memory into 2048 MiB tiers (descending) so substantially freer GPUs always win.
    2. Within a similar free-memory tier, prefer lower GPU utilization (ascending).
    3. Then prefer fewer active compute processes (ascending).
    4. Finally break ties by exact free memory (descending) and GPU index (ascending).
    """
    candidates = gpus
    if allow_indices:
        filtered = [g for g in gpus if g["index"] in allow_indices]
        if filtered:
            candidates = filtered

    if not candidates:
        raise RuntimeError("No CUDA GPUs detected.")

    ranked = sorted(
        candidates,
        key=lambda g: (
            -int(g["memory_free_mib"] // 2048),
            g["utilization_gpu"],
            g["active_processes"],
            -g["memory_free_mib"],
            g["index"],
        ),
    )
    chosen = dict(ranked[0])
    chosen["selection_policy"] = "non_blocking_max_free_resource"
    chosen["all_gpus"] = gpus
    chosen["shared_mode_warning"] = (
        chosen["active_processes"] > 0 or chosen["utilization_gpu"] > 20.0
    )
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Select GPU with most remaining resources (non-blocking).")
    parser.add_argument("--format", choices=["index", "uuid", "env", "json", "human"], default="index")
    parser.add_argument("--allow", default="", help="Comma-separated allowed GPU indices, e.g. 0,1")
    parser.add_argument("--mock-json", default="", help="Optional JSON string of GPU list for offline testing.")
    args = parser.parse_args()

    allow = [int(x.strip()) for x in args.allow.split(",") if x.strip()] if args.allow else None

    if args.mock_json:
        gpus = json.loads(args.mock_json)
    else:
        try:
            gpus = query_gpus()
        except RuntimeError as exc:
            if args.format == "json":
                print(json.dumps({"device": "cpu", "error": str(exc)}, indent=2))
            else:
                print("", file=sys.stdout)
            sys.exit(1)

    chosen = select_best_gpu(gpus, allow_indices=allow)

    if args.format == "index":
        print(chosen["index"])
    elif args.format == "uuid":
        print(chosen["uuid"])
    elif args.format == "env":
        print(f"export CUDA_VISIBLE_DEVICES={chosen['index']}")
    elif args.format == "json":
        print(json.dumps(chosen, indent=2, ensure_ascii=False))
    elif args.format == "human":
        print("=== Live GPU Inventory ===")
        for g in gpus:
            mark = "  <-- SELECTED" if g["index"] == chosen["index"] else ""
            print(
                f"GPU {g['index']} ({g['name']}): "
                f"Free {g['memory_free_mib']:.0f}/{g['memory_total_mib']:.0f} MiB "
                f"({g['memory_free_ratio']*100:.1f}%), "
                f"Util {g['utilization_gpu']:.0f}%, Procs {g['active_processes']}{mark}"
            )
        if chosen["shared_mode_warning"]:
            print("[INFO] Selected GPU currently has background load; running in non-blocking shared mode with adaptive OOM batch fallback.")


if __name__ == "__main__":
    main()
