#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash scripts/run_serving.sh --checkpoint-path /path/to/checkpoint [options]

Required:
  --checkpoint-path PATH         Checkpoint file, directory, or WALL-OSS-1.0 Hub root.

Common options:
  --train-config-path PATH       Training config used by the checkpoint.
  --port PORT                    WebSocket port. Default: 32195.
  --host HOST                    Bind host. Default: 127.0.0.1.
  --env X2ROBOT|LIBERO           Serving environment. Default: X2ROBOT.
  --cuda-id ID                   Sets CUDA_VISIBLE_DEVICES. Default: 0.
  --image-passing-mode MODE      base64 or numpy. Default: base64.
  --num-inference-timesteps N   Denoising steps (default 10).
  --model-device DEVICE          Model device (default cuda).
  --action-horizon N             Model action horizon. Default: 32.
  --robot-type TYPE              teletwin_desktop (default), quanta_x1_pro, or turtle (Wall-OSS-0.5 only).
  --raw-actions                  Alias for --no-serialize-actions.
  --serialize-actions            Return robot-serialized actions.
  --no-serialize-actions         Return raw chunks (Wall-OSS-0.5 default only).
  --selfcheck PATH               Verify WALL-OSS-1.0 with a robot-specific RGB v2 fixture before serving.
  --enable-rtc                   Enable session-based row pinning for WALL-OSS-1.0.
  --max-inference-delay N        Future RTC rows, 1..6 (default 4).
  --accelerate MODE              WALL-OSS-1.0: none (default), cached, cuda_graph.
  --control-mode MODE            WALL-OSS-1.0: auto (default), arms_only, or full_body.
  --response-profile PROFILE     WALL-OSS-1.0: x2robot_sync (default, 31 rows) or standard (32).
  --robot-id ID                  Override the WALL-OSS-1.0 prompt robot ID.
  --max-batch-size N             Enable dynamic batching.
  --enable-cuda-graph            Enable CUDA graph in the serving runtime.
  --enable-experimental-engine   Enable the experimental inference engine.
  --debug                        Enable debug logging.
  --dry-run                      Print the command without running it.

Additional arguments after "--" are forwarded to launch_serving.py, for example:
  bash scripts/run_serving.sh --checkpoint-path /ckpt -- \
    --model-config.norm-key libero_all

Environment variables can also be used, e.g. CHECKPOINT_PATH,
TRAIN_CONFIG_PATH, WALLX_HOST, PORT, CUDA_ID, ACTION_HORIZON, WALLX_ENV.
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -d "${SOURCE_ROOT}/wall_x" ]]; then
    export PYTHONPATH="${SOURCE_ROOT}:${PYTHONPATH:-}"
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
TRAIN_CONFIG_PATH="${TRAIN_CONFIG_PATH:-}"
PORT="${PORT:-32195}"
# Conda toolchains sometimes export HOST as a compiler target.
case "${HOST:-}" in
    *-conda-*|*-conda_cos*-*) HOST="" ;;
esac
HOST="${WALLX_HOST:-${HOST:-127.0.0.1}}"
WALLX_ENV="${WALLX_ENV:-X2ROBOT}"
CUDA_ID="${CUDA_ID:-0}"
IMAGE_PASSING_MODE="${IMAGE_PASSING_MODE:-base64}"
ACTION_HORIZON="${ACTION_HORIZON:-32}"
ROBOT_TYPE="${ROBOT_TYPE:-teletwin_desktop}"
ROBOT_ACTION_INTERPOLATE_MULTIPLIER="${ROBOT_ACTION_INTERPOLATE_MULTIPLIER:-1}"
ROBOT_ACTION_END_RATIO="${ROBOT_ACTION_END_RATIO:-1.0}"
NFE=10
MODEL_DEVICE="${MODEL_DEVICE:-cuda}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-}"
DEFAULT_PROMPT="${DEFAULT_PROMPT:-}"
SERIALIZE_ACTIONS="${SERIALIZE_ACTIONS:-auto}"
ENABLE_CUDA_GRAPH="${ENABLE_CUDA_GRAPH:-0}"
ENABLE_EXPERIMENTAL_ENGINE="${ENABLE_EXPERIMENTAL_ENGINE:-0}"
DEBUG="${DEBUG:-0}"
DRY_RUN=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --checkpoint-path)
            CHECKPOINT_PATH="${2:?missing value for --checkpoint-path}"
            shift 2
            ;;
        --checkpoint-path=*)
            CHECKPOINT_PATH="${1#*=}"
            shift
            ;;
        --train-config-path)
            TRAIN_CONFIG_PATH="${2:?missing value for --train-config-path}"
            shift 2
            ;;
        --train-config-path=*)
            TRAIN_CONFIG_PATH="${1#*=}"
            shift
            ;;
        --port)
            PORT="${2:?missing value for --port}"
            shift 2
            ;;
        --port=*)
            PORT="${1#*=}"
            shift
            ;;
        --host)
            HOST="${2:?missing value for --host}"
            shift 2
            ;;
        --host=*)
            HOST="${1#*=}"
            shift
            ;;
        --env)
            WALLX_ENV="${2:?missing value for --env}"
            shift 2
            ;;
        --env=*)
            WALLX_ENV="${1#*=}"
            shift
            ;;
        --cuda-id)
            CUDA_ID="${2:?missing value for --cuda-id}"
            shift 2
            ;;
        --cuda-id=*)
            CUDA_ID="${1#*=}"
            shift
            ;;
        --image-passing-mode)
            IMAGE_PASSING_MODE="${2:?missing value for --image-passing-mode}"
            shift 2
            ;;
        --image-passing-mode=*)
            IMAGE_PASSING_MODE="${1#*=}"
            shift
            ;;
        --action-horizon)
            ACTION_HORIZON="${2:?missing value for --action-horizon}"
            shift 2
            ;;
        --action-horizon=*)
            ACTION_HORIZON="${1#*=}"
            shift
            ;;
        --robot-type)
            ROBOT_TYPE="${2:?missing value for --robot-type}"
            shift 2
            ;;
        --robot-type=*)
            ROBOT_TYPE="${1#*=}"
            shift
            ;;
        --robot-action-interpolate-multiplier)
            ROBOT_ACTION_INTERPOLATE_MULTIPLIER="${2:?missing value for --robot-action-interpolate-multiplier}"
            shift 2
            ;;
        --robot-action-interpolate-multiplier=*)
            ROBOT_ACTION_INTERPOLATE_MULTIPLIER="${1#*=}"
            shift
            ;;
        --robot-action-end-ratio)
            ROBOT_ACTION_END_RATIO="${2:?missing value for --robot-action-end-ratio}"
            shift 2
            ;;
        --robot-action-end-ratio=*)
            ROBOT_ACTION_END_RATIO="${1#*=}"
            shift
            ;;
        --num-inference-timesteps|--num-inference-timesteps=*)
            if [[ "$1" == --num-inference-timesteps ]]; then
                NFE="${2:?missing value for --num-inference-timesteps}"
                shift 2
            else
                NFE="${1#*=}"
                shift
            fi
            [[ "$NFE" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive value for --num-inference-timesteps" >&2; exit 2; }
            ;;
        --model-device)
            MODEL_DEVICE="${2:?missing value for --model-device}"
            shift 2
            ;;
        --model-device=*)
            MODEL_DEVICE="${1#*=}"
            shift
            ;;
        --max-batch-size)
            MAX_BATCH_SIZE="${2:?missing value for --max-batch-size}"
            shift 2
            ;;
        --max-batch-size=*)
            MAX_BATCH_SIZE="${1#*=}"
            shift
            ;;
        --default-prompt)
            DEFAULT_PROMPT="${2:?missing value for --default-prompt}"
            shift 2
            ;;
        --default-prompt=*)
            DEFAULT_PROMPT="${1#*=}"
            shift
            ;;
        --enable-rtc)
            EXTRA_ARGS+=("--model-config.enable-rtc")
            shift
            ;;
        --max-inference-delay|--accelerate|--control-mode|--response-profile|--robot-id|--selfcheck)
            EXTRA_ARGS+=("--model-config.${1#--}" "${2:?missing option value}")
            shift 2
            ;;
        --max-inference-delay=*|--accelerate=*|--control-mode=*|--response-profile=*|--robot-id=*|--selfcheck=*)
            EXTRA_ARGS+=("--model-config.${1#--}")
            shift
            ;;
        --serialize-actions)
            SERIALIZE_ACTIONS=1
            shift
            ;;
        --no-serialize-actions|--raw-actions)
            SERIALIZE_ACTIONS=0
            shift
            ;;
        --enable-cuda-graph)
            ENABLE_CUDA_GRAPH=1
            shift
            ;;
        --enable-experimental-engine)
            ENABLE_EXPERIMENTAL_ENGINE=1
            shift
            ;;
        --debug)
            DEBUG=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

if [[ -z "${CHECKPOINT_PATH}" ]]; then
    echo "error: --checkpoint-path is required." >&2
    echo >&2
    usage >&2
    exit 2
fi

if [[ ! "$PORT" =~ ^[0-9]{1,5}$ ]] || (( 10#$PORT < 1 || 10#$PORT > 65535 )); then
    echo "error: --port must be between 1 and 65535." >&2
    exit 2
fi
case "$SERIALIZE_ACTIONS" in
    1|true|True) SERIALIZE_ACTIONS=1 ;;
    0|false|False) SERIALIZE_ACTIONS=0 ;;
    auto) ;;
    *) echo "error: SERIALIZE_ACTIONS must be auto, true, false, 1 or 0." >&2; exit 2 ;;
esac

case "$ROBOT_TYPE" in
    desktop) ROBOT_TYPE=teletwin_desktop ;;
    ex001) ROBOT_TYPE=quanta_x1_pro ;;
    teletwin_desktop|quanta_x1_pro|turtle) ;;
    libero_panda) echo "LIBERO requires WallOSSPolicy or scripts/eval_libero_oss10.py" >&2; exit 2 ;;
    *) echo "Expected --robot-type teletwin_desktop, quanta_x1_pro or turtle" >&2; exit 2 ;;
esac

export CUDA_VISIBLE_DEVICES="${CUDA_ID}"
export ENABLE_FAST_PREPROCESS="${ENABLE_FAST_PREPROCESS:-false}"

CMD=(
    "${PYTHON_BIN}" -m wall_x._vendor.harrix.serving.launch_serving
    --env "${WALLX_ENV}"
    --host "${HOST}"
    --port "${PORT}"
    --image-passing-mode "${IMAGE_PASSING_MODE}"
)

if [[ "${SERIALIZE_ACTIONS}" == "auto" ]]; then
    CMD+=(--auto-serialize-actions)
elif [[ "${SERIALIZE_ACTIONS}" == "1" ]]; then
    CMD+=(--serialize-actions)
else
    CMD+=(--no-serialize-actions)
fi
if [[ -n "${MAX_BATCH_SIZE}" ]]; then
    CMD+=(--max-batch-size "${MAX_BATCH_SIZE}")
fi
if [[ -n "${DEFAULT_PROMPT}" ]]; then
    CMD+=(--default-prompt "${DEFAULT_PROMPT}")
fi
if [[ "${ENABLE_CUDA_GRAPH}" == "1" ]]; then
    CMD+=(--enable-cuda-graph)
fi
if [[ "${ENABLE_EXPERIMENTAL_ENGINE}" == "1" ]]; then
    CMD+=(--enable-experimental-engine)
fi
if [[ "${DEBUG}" == "1" ]]; then
    CMD+=(--debug)
fi

CMD+=(
    model-config:server-model-config
    --model-config.checkpoint-path "${CHECKPOINT_PATH}"
    --model-config.action-horizon "${ACTION_HORIZON}"
    --model-config.robot-type "${ROBOT_TYPE}"
    --model-config.robot-action-interpolate-multiplier "${ROBOT_ACTION_INTERPOLATE_MULTIPLIER}"
    --model-config.robot-action-end-ratio "${ROBOT_ACTION_END_RATIO}"
    --model-config.num-inference-timesteps "$NFE"
    --model-config.model-device "${MODEL_DEVICE}"
)

if [[ -n "${TRAIN_CONFIG_PATH}" ]]; then
    CMD+=(--model-config.train-config-path "${TRAIN_CONFIG_PATH}")
fi

CMD+=("${EXTRA_ARGS[@]}")

printf 'Launching Wall-X serving:\n'
printf '  %q' "${CMD[@]}"
printf '\n'

if [[ "${DRY_RUN}" == "1" ]]; then
    exit 0
fi

exec "${CMD[@]}"
