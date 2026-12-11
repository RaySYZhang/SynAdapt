#!/usr/bin/env bash
# SynAdapt One-Command Launcher for GPU-server Dual-A100 Server
# - Dataset-Agnostic Quad-Adaptation (zero manual per-dataset tuning)
# - GPU-resident fast trainer + Non-blocking GPU selector
set -euo pipefail

PKG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="$PKG_DIR/config.json"

MODE="single_seed_all"
DATASETS=""
SEEDS=""
RESUME_DIR=""
REUSE_BASE=""
CHECK_ONLY=0
FOREGROUND=0
GPU_OVERRIDE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --smoke) MODE="smoke"; shift ;;
    --fast-probe) MODE="fast_probe"; shift ;;
    --single-seed-all) MODE="single_seed_all"; shift ;;
    --formal) MODE="formal"; shift ;;
    --datasets) DATASETS="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --resume) RESUME_DIR="$2"; shift 2 ;;
    --reuse-base) REUSE_BASE="--reuse-base"; shift ;;
    --gpu) GPU_OVERRIDE="$2"; shift 2 ;;
    --check-only) CHECK_ONLY=1; shift ;;
    --foreground) FOREGROUND=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: bash start.sh [OPTIONS]
  --smoke               2-minute interface & zero-leakage sanity check
  --fast-probe          ALMANAC-COSMIC full 10 splits x 1 seed (42) (~55 min)
  --single-seed-all     (Default) All 3 datasets x 1 seed (42) (~2.5 hours total!)
  --formal              All 3 datasets x 3 seeds (42,123,3407) — run after single-seed SOTA confirmed
  --datasets NAMES      Comma-separated override, e.g. oneil_cosmic,drugcomb
  --seeds SEEDS         Comma-separated seeds override
  --reuse-base          Reuse sealed base.pt from SynAdapt/v3/v2/v1 or benchmark_seeds_1202
  --resume RUN_DIR      Resume an interrupted run directory
  --gpu INDEX           Optional manual GPU index override (default: auto-select freest GPU)
  --check-only          Run preflight check & print live GPU status without starting training
  --foreground          Run in foreground instead of background nohup
EOF
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

PY_BIN="$(python3 -c "import json; print(json.load(open('$CONFIG_FILE'))['python'])")"
OUT_BASE="$(python3 -c "import json; print(json.load(open('$CONFIG_FILE'))['output'])")"

echo "=== [1/3] Running SynAdapt Preflight Check ==="
PREFLIGHT_ARGS=(--config "$CONFIG_FILE")
[[ -n "$DATASETS" ]] && PREFLIGHT_ARGS+=(--datasets "$DATASETS")
"$PY_BIN" "$PKG_DIR/preflight.py" "${PREFLIGHT_ARGS[@]}"

echo "=== [2/3] Auto-Detecting Best Available GPU (Non-Blocking) ==="
"$PY_BIN" "$PKG_DIR/gpu_selector.py" --format human || true
if [[ -n "$GPU_OVERRIDE" ]]; then
  CHOSEN_GPU="$GPU_OVERRIDE"
  echo "[INFO] Using manual GPU override: CUDA_VISIBLE_DEVICES=$CHOSEN_GPU"
else
  CHOSEN_GPU="$("$PY_BIN" "$PKG_DIR/gpu_selector.py" --format index || echo "")"
  echo "[INFO] Auto-selected GPU: CUDA_VISIBLE_DEVICES=${CHOSEN_GPU:-CPU}"
fi

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo "CHECK_ONLY_DONE"
  exit 0
fi

if [[ -n "$RESUME_DIR" ]]; then
  RUN_DIR="$RESUME_DIR"
else
  STAMP="$(date +%Y%m%dT%H%M%S)_${MODE}"
  RUN_DIR="$OUT_BASE/runs/$STAMP"
  mkdir -p "$RUN_DIR"
  cp -r "$PKG_DIR/synadapt" "$RUN_DIR/synadapt"
  cp "$CONFIG_FILE" "$RUN_DIR/config.json"
  cp "$PKG_DIR/gpu_selector.py" "$RUN_DIR/gpu_selector.py"
fi

mkdir -p "$OUT_BASE"
echo "$RUN_DIR" > "$OUT_BASE/latest"
LOG_FILE="$RUN_DIR/chain.log"

export CUDA_VISIBLE_DEVICES="${CHOSEN_GPU}"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TMPDIR="$RUN_DIR/tmp"
export HF_HOME="$RUN_DIR/tmp/hf"
mkdir -p "$TMPDIR" "$HF_HOME"

CMD=("$PY_BIN" -m synadapt.driver --config "$RUN_DIR/config.json" --run "$RUN_DIR" --mode "$MODE")
[[ -n "$DATASETS" ]] && CMD+=(--datasets "$DATASETS")
[[ -n "$SEEDS" ]] && CMD+=(--seeds "$SEEDS")
[[ -n "$REUSE_BASE" ]] && CMD+=(--reuse-base)
[[ -z "$CHOSEN_GPU" ]] && CMD+=(--device cpu)

echo "=== [3/3] Launching SynAdapt ==="
echo "RUN_DIR : $RUN_DIR"
echo "GPU     : ${CHOSEN_GPU:-CPU}"
echo "MODE    : $MODE"
echo "LOG     : $LOG_FILE"

if [[ "$FOREGROUND" -eq 1 ]]; then
  (cd "$RUN_DIR" && "${CMD[@]}") 2>&1 | tee -a "$LOG_FILE"
else
  nohup bash -c "cd '$RUN_DIR' && $(printf '%q ' "${CMD[@]}")" >> "$LOG_FILE" 2>&1 < /dev/null &
  PID=$!
  echo "$PID" > "$RUN_DIR/pid.txt"
  echo "PID     : $PID"
  echo "Monitor : tail -f $LOG_FILE"
  echo "Status  : $PY_BIN $PKG_DIR/status.py --run $RUN_DIR"
fi
