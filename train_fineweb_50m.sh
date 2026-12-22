#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CONFIG=${CONFIG:-$ROOT/config/train_fineweb_50m.py}
DATASET=${DATASET:-fineweb_edu}
OUT_DIR=${OUT_DIR:-$ROOT/out-fineweb-50m-o200k-split-300k}
DATA_DIR="$ROOT/data/$DATASET"
PID_FILE="$OUT_DIR/train.pid"
LOG_FILE="$OUT_DIR/train.log"
GPUS=${GPUS:-3,4,5,6}
CONDA_ENV=fineweb50m

usage() {
    cat <<'EOF'
Usage: bash train_fineweb_50m.sh COMMAND [TRAIN_ARG ...]

Commands:
  start       Start training from scratch in the background
  resume      Resume from out-fineweb-50m-o200k-split-300k/ckpt.pt
  stop        Stop the training process group
  status      Show the current training process
  logs        Follow the training log
  sync        Sync completed offline WandB runs after training stops

Environment:
  GPUS        Comma-separated GPU IDs; default: 3,4,5,6
  DATASET     Dataset directory under data/; default: fineweb_edu
  OUT_DIR     Output directory; default: out-fineweb-50m-o200k-split-300k

Examples:
  bash train_fineweb_50m.sh start
  bash train_fineweb_50m.sh resume
  GPUS=3,4,5,6 bash train_fineweb_50m.sh start
  bash train_fineweb_50m.sh start --compile=False
EOF
}

fail() {
    echo "Error: $*" >&2
    exit 1
}

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
PYTHON="$CONDA_PREFIX/bin/python"
WANDB="$CONDA_PREFIX/bin/wandb"

read_pid() {
    [[ -f "$PID_FILE" ]] || return 1
    local pid
    pid=$(<"$PID_FILE")
    [[ "$pid" =~ ^[0-9]+$ ]] || return 1
    printf '%s\n' "$pid"
}

is_running() {
    kill -0 "$1" 2>/dev/null
}

validate_training_pid() {
    local args
    args=$(ps -p "$1" -o args= 2>/dev/null || true)
    [[ "$args" == *"$ROOT/train.py"* ]]
}

preflight() {
    [[ -f "$CONFIG" ]] || fail "Missing config: $CONFIG"
    [[ -s "$DATA_DIR/train.bin" ]] || fail "Missing training data: $DATA_DIR/train.bin"
    [[ -s "$DATA_DIR/val.bin" ]] || fail "Missing validation data: $DATA_DIR/val.bin"
    [[ -s "$DATA_DIR/meta.pkl" ]] || fail "Missing metadata: $DATA_DIR/meta.pkl"
    [[ -s "$DATA_DIR/verified.json" ]] || fail "Data verification is incomplete: $DATA_DIR/verified.json"
    command -v setsid >/dev/null || fail "setsid is required"
    CONFIG_ACCUMULATION=$("$PYTHON" -c 'import runpy, sys; print(runpy.run_path(sys.argv[1])["gradient_accumulation_steps"])' "$CONFIG")
    [[ "$CONFIG_ACCUMULATION" =~ ^[1-9][0-9]*$ ]] || fail "Invalid gradient_accumulation_steps: $CONFIG_ACCUMULATION"
}

launch() {
    local init_from=$1
    shift
    preflight
    mkdir -p "$OUT_DIR"
    local existing_pid
    if existing_pid=$(read_pid) && is_running "$existing_pid"; then
        fail "Training is already running with PID $existing_pid"
    fi
    rm -f "$PID_FILE"
    if [[ "$init_from" == scratch && -e "$OUT_DIR/ckpt.pt" ]]; then
        fail "A checkpoint already exists; use resume or choose another output directory"
    fi
    if [[ "$init_from" == resume && ! -s "$OUT_DIR/ckpt.pt" ]]; then
        fail "Cannot resume without $OUT_DIR/ckpt.pt"
    fi

    local -a gpu_list
    IFS=',' read -r -a gpu_list <<< "$GPUS"
    local num_gpus=${#gpu_list[@]}
    (( num_gpus > 0 )) || fail "GPUS is empty"
    (( CONFIG_ACCUMULATION % num_gpus == 0 )) || fail "The GPU count must divide the configured gradient accumulation ($CONFIG_ACCUMULATION)"
    command -v nvidia-smi >/dev/null || fail "nvidia-smi is required"
    local gpu
    for gpu in "${gpu_list[@]}"; do
        [[ "$gpu" =~ ^[0-9]+$ ]] || fail "Invalid GPU ID: $gpu"
        nvidia-smi --id="$gpu" --query-gpu=index --format=csv,noheader >/dev/null || fail "GPU $gpu is unavailable"
    done

    export CUDA_VISIBLE_DEVICES="$GPUS"
    export PYTHONUNBUFFERED=1
    export WANDB_MODE=offline
    export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
    cd "$ROOT"
    {
        echo
        echo "==== $(date '+%F %T') init_from=$init_from gpus=$GPUS ===="
    } >> "$LOG_FILE"
    nohup setsid "$PYTHON" -m torch.distributed.run \
        --standalone \
        --nproc_per_node="$num_gpus" \
        "$ROOT/train.py" "$CONFIG" \
        "--dataset=$DATASET" \
        "--out_dir=$OUT_DIR" \
        "--init_from=$init_from" \
        "$@" >> "$LOG_FILE" 2>&1 &
    local pid=$!
    echo "$pid" > "$PID_FILE"
    echo "Started PID $pid with GPUs $GPUS"
    echo "Log: $LOG_FILE"
    sleep 5
    if ! is_running "$pid"; then
        tail -n 50 "$LOG_FILE" >&2 || true
        rm -f "$PID_FILE"
        fail "Training exited during startup"
    fi
}

stop_training() {
    local pid
    pid=$(read_pid) || fail "No active PID file at $PID_FILE"
    if ! is_running "$pid"; then
        rm -f "$PID_FILE"
        echo "Training is not running; removed stale PID file"
        return
    fi
    validate_training_pid "$pid" || fail "PID $pid does not belong to this training project"
    echo "Stopping training process group $pid"
    kill -TERM -- "-$pid"
    for ((i = 0; i < 60; i++)); do
        if ! kill -0 -- "-$pid" 2>/dev/null; then
            rm -f "$PID_FILE"
            echo "Training stopped"
            return
        fi
        sleep 1
    done
    echo "Training did not stop within 60 seconds; sending SIGKILL" >&2
    kill -KILL -- "-$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
}

show_status() {
    local pid
    if pid=$(read_pid) && is_running "$pid"; then
        validate_training_pid "$pid" || fail "PID $pid does not belong to this training project"
        ps -p "$pid" -o pid,ppid,etime,args
        echo "Log: $LOG_FILE"
        tail -n 5 "$LOG_FILE" 2>/dev/null || true
    else
        echo "Training is not running"
        if [[ -f "$LOG_FILE" ]]; then
            tail -n 5 "$LOG_FILE"
        fi
    fi
}

sync_wandb() {
    local pid
    if pid=$(read_pid) && is_running "$pid"; then
        fail "Stop training before syncing WandB runs"
    fi
    local -a runs
    mapfile -t runs < <(find "$OUT_DIR" -type d -name 'offline-run-*' -print | sort)
    (( ${#runs[@]} > 0 )) || fail "No offline WandB runs found under $OUT_DIR"
    local run
    for run in "${runs[@]}"; do
        "$WANDB" sync "$run"
    done
}

command_name=${1:-}
if [[ $# -gt 0 ]]; then
    shift
fi
case "$command_name" in
    start)
        launch scratch "$@"
        ;;
    resume)
        launch resume "$@"
        ;;
    stop)
        stop_training
        ;;
    status)
        show_status
        ;;
    logs)
        [[ -f "$LOG_FILE" ]] || fail "No log file at $LOG_FILE"
        tail -n 50 -f "$LOG_FILE"
        ;;
    sync)
        sync_wandb
        ;;
    *)
        usage
        exit 2
        ;;
esac
