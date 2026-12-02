#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CHECK_ONLY=0
if [[ "${1:-}" == "--check" ]]; then
  CHECK_ONLY=1
  shift
fi

CKPT="${1:-checkpoints/lawa_libero.pt}"
SUITES_TEXT="${2:-${SUITES:-libero_spatial,libero_object,libero_goal,libero_10}}"
GPU_IDS_TEXT="${3:-${GPU_IDS:-0,1,2,3,4,5,6,7}}"
NUM_TRIALS="${NUM_TRIALS:-1}"
LAWA_PYTHON="${LAWA_PYTHON:-python}"
EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-evaluate_results}"
TASK_LIMIT="${TASK_LIMIT:-}"
MAX_EPISODE_STEPS="${MAX_EPISODE_STEPS:-}"
SAVE_ATTENTION_MAPS="${SAVE_ATTENTION_MAPS:-0}"

[[ -f "$CKPT" ]] || { echo "Missing checkpoint: $CKPT" >&2; exit 2; }
[[ -f checkpoints/libero_dataset_stats.json ]] || { echo "Missing LIBERO dataset stats" >&2; exit 2; }
[[ -d third_party/LIBERO-plus/libero/libero ]] || { echo "Install LIBERO-plus under third_party/LIBERO-plus" >&2; exit 2; }
command -v "$LAWA_PYTHON" >/dev/null || { echo "Missing LAWA_PYTHON: $LAWA_PYTHON" >&2; exit 2; }

read -r -a SUITE_LIST <<< "${SUITES_TEXT//,/ }"
read -r -a GPU_LIST <<< "${GPU_IDS_TEXT//,/ }"
((${#SUITE_LIST[@]} > 0 && ${#GPU_LIST[@]} > 0)) || { echo "At least one suite and GPU are required." >&2; exit 2; }
for suite in "${SUITE_LIST[@]}"; do
  case "$suite" in
    libero_spatial|libero_object|libero_goal|libero_10) ;;
    *) echo "Unsupported LIBERO suite: $suite" >&2; exit 2 ;;
  esac
done
for gpu in "${GPU_LIST[@]}"; do
  [[ "$gpu" =~ ^[0-9]+$ ]] || { echo "Invalid GPU id: $gpu" >&2; exit 2; }
done
for ((index=0; index<${#GPU_LIST[@]}; index++)); do
  for ((other=index+1; other<${#GPU_LIST[@]}; other++)); do
    [[ "${GPU_LIST[index]}" != "${GPU_LIST[other]}" ]] || { echo "Duplicate GPU id: ${GPU_LIST[index]}" >&2; exit 2; }
  done
done
[[ "$NUM_TRIALS" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_TRIALS must be positive." >&2; exit 2; }
[[ -z "$TASK_LIMIT" || "$TASK_LIMIT" =~ ^[1-9][0-9]*$ ]] || { echo "TASK_LIMIT must be positive." >&2; exit 2; }
[[ -z "$MAX_EPISODE_STEPS" || "$MAX_EPISODE_STEPS" =~ ^[1-9][0-9]*$ ]] || { echo "MAX_EPISODE_STEPS must be positive." >&2; exit 2; }
[[ "$SAVE_ATTENTION_MAPS" == 0 || "$SAVE_ATTENTION_MAPS" == 1 ]] || { echo "SAVE_ATTENTION_MAPS must be 0 or 1." >&2; exit 2; }

if [[ -n "${WORKERS_PER_SUITE:-}" ]]; then
  WORKERS_PER_SUITE_VALUE="$WORKERS_PER_SUITE"
else
  (( ${#GPU_LIST[@]} % ${#SUITE_LIST[@]} == 0 )) || { echo "GPU count must be divisible by suite count." >&2; exit 2; }
  WORKERS_PER_SUITE_VALUE=$(( ${#GPU_LIST[@]} / ${#SUITE_LIST[@]} ))
fi
[[ "$WORKERS_PER_SUITE_VALUE" =~ ^[1-9][0-9]*$ ]] || { echo "WORKERS_PER_SUITE must be positive." >&2; exit 2; }
(( ${#GPU_LIST[@]} == ${#SUITE_LIST[@]} * WORKERS_PER_SUITE_VALUE )) || {
  echo "Need one GPU per worker: ${#SUITE_LIST[@]} suites x $WORKERS_PER_SUITE_VALUE workers != ${#GPU_LIST[@]} GPUs." >&2; exit 2;
}
MAX_WORKERS_VALUE="${MAX_WORKERS:-${#GPU_LIST[@]}}"
[[ "$MAX_WORKERS_VALUE" =~ ^[1-9][0-9]*$ ]] || { echo "MAX_WORKERS must be positive." >&2; exit 2; }
(( MAX_WORKERS_VALUE <= ${#GPU_LIST[@]} )) || { echo "MAX_WORKERS exceeds GPU count." >&2; exit 2; }

echo "LIBERO-Plus plan: ${#SUITE_LIST[@]} suites, ${#GPU_LIST[@]} GPUs, $WORKERS_PER_SUITE_VALUE workers per suite."
gpu_index=0
for suite in "${SUITE_LIST[@]}"; do
  for ((worker=0; worker<WORKERS_PER_SUITE_VALUE; worker++)); do
    echo "  $suite worker $worker -> GPU ${GPU_LIST[gpu_index]}"
    gpu_index=$((gpu_index + 1))
  done
done
if (( CHECK_ONLY )); then
  echo "LIBERO-Plus evaluation inputs and launch plan are ready."
  exit 0
fi

export PYTHONPATH="$ROOT/src:$ROOT:$ROOT/experiments/libero:${PYTHONPATH:-}"
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-checkpoints}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export HDF5_USE_FILE_LOCKING=FALSE

EXTRA=()
if [[ -n "$TASK_LIMIT" || -n "$MAX_EPISODE_STEPS" ]]; then
  EXTRA+=(--extra)
  [[ -z "$TASK_LIMIT" ]] || EXTRA+=("MULTIRUN.task_limit=$TASK_LIMIT")
  [[ -z "$MAX_EPISODE_STEPS" ]] || EXTRA+=("+EVALUATION.max_steps=$MAX_EPISODE_STEPS")
fi
ATTENTION_ARGS=()
if (( SAVE_ATTENTION_MAPS )); then
  ATTENTION_ARGS+=(--save-attention-maps --attention-last-n-layers 1 --attention-save-every 1 --attention-max-maps-per-episode 0)
fi
if ((${#SUITE_LIST[@]} == 1)); then
  suite_tag="${SUITE_LIST[0]}"
else
  suite_tag="multi_suite"
fi

"$LAWA_PYTHON" experiments/libero_plus/run_libero_plus_parallel_manager.py \
  --task libero \
  --ckpt "$CKPT" \
  --output-dir "$EVAL_OUTPUT_DIR/libero_plus/${suite_tag}/$(date +%Y%m%d_%H%M%S)" \
  --num-trials "$NUM_TRIALS" \
  --suites "${SUITE_LIST[@]}" \
  --gpus "${GPU_LIST[@]}" \
  --workers-per-suite "$WORKERS_PER_SUITE_VALUE" \
  --max-workers "$MAX_WORKERS_VALUE" \
  "${ATTENTION_ARGS[@]}" \
  "${EXTRA[@]}"
