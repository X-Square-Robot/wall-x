#!/usr/bin/env bash
# Launch from an activated environment. Does not source credentials or tune networking.
set -euo pipefail
usage() {
    cat <<'EOF'
Usage: run_qwen35_training.sh --config FILE [--dlc] [--dry-run] [-- TRAINER_ARGS...]
Single node: NPROC_PER_NODE=8 bash scripts/run_qwen35_training.sh --config train.yml
DLC: run the same command with --dlc on every node.
Other clusters: set NNODES, NODE_RANK, MASTER_ADDR and MASTER_PORT explicitly.
Optional: PYTHON, NPROC_PER_NODE (default 8), OMP_NUM_THREADS (default 4).
W&B is controlled by the YAML and your existing WANDB_* environment/login.
EOF
}
CONFIG=""
DLC=0
DRY_RUN=0
EXTRA_ARGS=()
while (($#)); do
    case "$1" in
        --config)
            [[ $# -ge 2 ]] || { usage >&2; exit 2; }
            CONFIG="$2"; shift 2 ;;
        --dlc) DLC=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; EXTRA_ARGS=("$@"); break ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ -f "$CONFIG" ]] || { echo "--config must name an existing YAML file" >&2; exit 2; }
if [[ "$DLC" == 1 ]]; then
    NNODES="${WORLD_SIZE:?DLC must provide the node count in WORLD_SIZE}"
    NODE_RANK="${RANK:?DLC must provide the node rank in RANK}"
    : "${MASTER_ADDR:?DLC must provide MASTER_ADDR}"
    : "${MASTER_PORT:?DLC must provide MASTER_PORT}"
else
    NNODES="${NNODES:-1}"
    NODE_RANK="${NODE_RANK:-0}"
    if [[ "$NNODES" != 1 ]]; then
        : "${MASTER_ADDR:?Multi-node training requires MASTER_ADDR}"
        : "${MASTER_PORT:?Multi-node training requires MASTER_PORT}"
    fi
fi
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
for value in "$NNODES" "$NODE_RANK" "$NPROC_PER_NODE" "$MASTER_PORT"; do
    [[ "$value" =~ ^(0|[1-9][0-9]*)$ ]] || {
        echo "Node, GPU and port values must be decimal integers" >&2; exit 2;
    }
done
(( NNODES > 0 && NODE_RANK < NNODES && NPROC_PER_NODE > 0 &&
   MASTER_PORT > 0 && MASTER_PORT <= 65535 )) || {
    echo "Invalid node count, rank, GPU count or master port" >&2; exit 2;
}
if (( NNODES > 1 )) && [[ "$MASTER_ADDR" == localhost || "$MASTER_ADDR" == 127.0.0.1 ]]; then
    echo "Multi-node training requires a reachable master address" >&2
    exit 2
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
if [[ -d "$SOURCE_ROOT/wall_x" ]]; then
    export PYTHONPATH="$SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
COMMAND=("${PYTHON:-python}" -m torch.distributed.run
    --nnodes="$NNODES" --nproc_per_node="$NPROC_PER_NODE"
    --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR"
    --master_port="$MASTER_PORT" --max_restarts=0
    --module wall_x.trainer.fsdp_trainer.train_fsdp
    --config "$CONFIG" "${EXTRA_ARGS[@]}")
echo "Training: nodes=$NNODES GPUs/node=$NPROC_PER_NODE node_rank=$NODE_RANK config=$CONFIG"
if [[ "$DRY_RUN" == 1 ]]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi
exec "${COMMAND[@]}"
