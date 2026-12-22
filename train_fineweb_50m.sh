#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TRAIN_MODE=${TRAIN_MODE:-full}
case "$TRAIN_MODE" in
    full)
        CONFIG=${CONFIG:-$ROOT/config/train_fineweb_50m_300k_lr2e-2.py}
        DEFAULT_OUT_DIR="$ROOT/out-fineweb-50m-o200k-split-300k"
        ;;
    first50)
        CONFIG=${CONFIG:-$ROOT/config/train_fineweb_50m_first50.py}
        DEFAULT_OUT_DIR="$ROOT/out-fineweb-50m-first50"
        ;;
    *)
        echo "Error: TRAIN_MODE must be full or first50" >&2
        exit 1
        ;;
esac
DATASET=${DATASET:-fineweb_edu}
OUT_DIR=${OUT_DIR:-$DEFAULT_OUT_DIR}
DATA_DIR=${DATA_DIR:-"$ROOT/data/$DATASET"}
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
  TRAIN_MODE  full for the complete dataset, or first50 for the bundled sample
  CONFIG     Training configuration; selected automatically for TRAIN_MODE
  DATASET     Dataset name; default: fineweb_edu
  DATA_DIR    Optional external prepared-data directory
  OUT_DIR     Output directory; selected automatically for TRAIN_MODE
  REQUIRE_FREE_GPUS  Set to 1 to refuse GPUs with any allocated memory

Examples:
  TRAIN_MODE=first50 bash train_fineweb_50m.sh start
  TRAIN_MODE=first50 GPUS=0 REQUIRE_FREE_GPUS=1 bash train_fineweb_50m.sh start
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
    [[ -d "$DATA_DIR" ]] || fail "Missing data directory: $DATA_DIR"
    DATA_DIR=$(cd -- "$DATA_DIR" && pwd)
    local -a config_values
    mapfile -t config_values < <("$PYTHON" -c '
import runpy, sys
cfg = runpy.run_path(sys.argv[1])
print(cfg["gradient_accumulation_steps"])
print(cfg.get("replay_batches", False))
' "$CONFIG")
    CONFIG_ACCUMULATION=${config_values[0]}
    CONFIG_REPLAY=${config_values[1]}
    [[ "$CONFIG_ACCUMULATION" =~ ^[1-9][0-9]*$ ]] || fail "Invalid gradient_accumulation_steps: $CONFIG_ACCUMULATION"
    [[ "$CONFIG_REPLAY" == True || "$CONFIG_REPLAY" == False ]] || fail "Invalid replay_batches setting: $CONFIG_REPLAY"
    [[ -s "$DATA_DIR/val.bin" ]] || fail "Missing validation data: $DATA_DIR/val.bin"
    [[ -s "$DATA_DIR/meta.pkl" ]] || fail "Missing metadata: $DATA_DIR/meta.pkl"
    if [[ "$CONFIG_REPLAY" == True ]]; then
        [[ -s "$DATA_DIR/manifest.json" ]] || fail "Missing sample manifest: $DATA_DIR/manifest.json"
        local rank
        for rank in 0 1 2 3; do
            [[ -s "$DATA_DIR/first_50_steps/rank$rank.npz" ]] || fail "Missing sample batch file: $DATA_DIR/first_50_steps/rank$rank.npz"
        done
    else
        [[ -s "$DATA_DIR/train.bin" ]] || fail "Missing full train.bin. Set DATA_DIR to a complete prepared dataset, or use TRAIN_MODE=first50"
        [[ -s "$DATA_DIR/verified.json" ]] || fail "Data verification is incomplete: $DATA_DIR/verified.json"
    fi
    command -v setsid >/dev/null || fail "setsid is required"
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
    if [[ "$CONFIG_REPLAY" == True && "$num_gpus" != 1 && "$num_gpus" != 4 ]]; then
        fail "Recorded batches require one GPU or four DDP ranks"
    fi
    command -v nvidia-smi >/dev/null || fail "nvidia-smi is required"
    local gpu
    for gpu in "${gpu_list[@]}"; do
        [[ "$gpu" =~ ^[0-9]+$ ]] || fail "Invalid GPU ID: $gpu"
        nvidia-smi --id="$gpu" --query-gpu=index --format=csv,noheader >/dev/null || fail "GPU $gpu is unavailable"
    done

    if [[ "${REQUIRE_FREE_GPUS:-0}" == 1 ]]; then
        for gpu in "${gpu_list[@]}"; do
            used_memory=$(nvidia-smi --id="$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
            (( used_memory == 0 )) || fail "GPU $gpu has ${used_memory} MiB allocated; choose a free GPU"
        done
    fi

    export CUDA_VISIBLE_DEVICES="$GPUS"
    export NANOGPT_DATA_DIR="$DATA_DIR"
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
