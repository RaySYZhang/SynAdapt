#!/usr/bin/env python3
"""Inspect live progress, GPU telemetry, completed units, and summary results for a SynAdapt run."""
import argparse
import json
import os
from pathlib import Path

from gpu_selector import query_gpus, select_best_gpu


def main() -> None:
    parser = argparse.ArgumentParser(description="Check SynAdapt run status")
    parser.add_argument("--run", default="")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parent / "config.json"))
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.run:
        run_dir = Path(args.run)
    else:
        latest_file = Path(cfg["output"]) / "latest"
        if not latest_file.is_file():
            print(f"No latest SynAdapt run found at {latest_file}")
            return
        run_dir = Path(latest_file.read_text(encoding="utf-8").strip())

    print(f"=== SynAdapt Status: {run_dir} ===")
    pid_file = run_dir / "pid.txt"
    if pid_file.is_file():
        pid = int(pid_file.read_text().strip())
        alive = False
        try:
            os.kill(pid, 0)
            alive = True
        except OSError:
            alive = False
        print(f"Process PID : {pid} ({'RUNNING' if alive else 'STOPPED'})")

    state_file = run_dir / "state.json"
    if state_file.is_file():
        print("State       :", json.dumps(json.loads(state_file.read_text(encoding="utf-8")), ensure_ascii=False))

    for ds in cfg["datasets"]:
        ds_dir = run_dir / ds["name"]
        if not ds_dir.is_dir():
            continue
        done_units = len(list((ds_dir / "units").glob("*/*/done.json"))) if (ds_dir / "units").is_dir() else 0
        test_units = len(list((ds_dir / "units").glob("*/*/test_done.json"))) if (ds_dir / "units").is_dir() else 0
        comp = (ds_dir / "evaluation_complete.json").is_file()
        print(f"Dataset [{ds['name']}]: train_done={done_units}, test_done={test_units}, complete={comp}")
        rep = ds_dir / "report" / "RESULTS.md"
        if rep.is_file():
            print(rep.read_text(encoding="utf-8"))

    try:
        chosen = select_best_gpu(query_gpus())
        print(f"\nLive freest GPU right now: GPU {chosen['index']} (Free {chosen['memory_free_mib']:.0f} MiB, Util {chosen['utilization_gpu']:.0f}%)")
    except Exception:
        pass


if __name__ == "__main__":
    main()
