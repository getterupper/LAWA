#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CHECK_ONLY=0
if [[ "${1:-}" == "--check" ]]; then
  CHECK_ONLY=1
  shift
fi

CKPT="${1:-checkpoints/lawa_robocasa_full.pt}"
STATS="${2:-checkpoints/robocasa_dataset_stats.json}"
LAWA_PYTHON="${LAWA_PYTHON:-python}"
ROBOCASA_PYTHON="${ROBOCASA_PYTHON:-python}"
NUM_GPUS="${NUM_GPUS:-8}"
START_GPU_ID="${START_GPU_ID:-0}"
BASE_PORT="${BASE_PORT:-6400}"
N_EPISODES="${N_EPISODES:-50}"
N_ENVS="${N_ENVS:-1}"
MAX_EPISODE_STEPS="${MAX_EPISODE_STEPS:-720}"
N_ACTION_STEPS="${N_ACTION_STEPS:-12}"
TASKS_FILE="${TASKS_FILE:-experiments/robotcasa/tasks.txt}"
EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-evaluate_results}"
SERVER_READY_TIMEOUT="${SERVER_READY_TIMEOUT:-300}"
SERVER_POLL_INTERVAL="${SERVER_POLL_INTERVAL:-2}"

for file in "$CKPT" "$STATS" "$TASKS_FILE"; do
  [[ -f "$file" ]] || { echo "Missing file: $file" >&2; exit 2; }
done
command -v "$LAWA_PYTHON" >/dev/null || { echo "Missing LAWA_PYTHON: $LAWA_PYTHON" >&2; exit 2; }
command -v "$ROBOCASA_PYTHON" >/dev/null || { echo "Missing ROBOCASA_PYTHON: $ROBOCASA_PYTHON" >&2; exit 2; }
for value in "$NUM_GPUS" "$START_GPU_ID" "$BASE_PORT" "$N_EPISODES" "$N_ENVS" "$MAX_EPISODE_STEPS" "$N_ACTION_STEPS" "$SERVER_READY_TIMEOUT" "$SERVER_POLL_INTERVAL"; do
  [[ "$value" =~ ^[0-9]+$ ]] || { echo "Expected nonnegative integer, got: $value" >&2; exit 2; }
done
(( NUM_GPUS > 0 && N_EPISODES > 0 && N_ENVS > 0 && MAX_EPISODE_STEPS > 0 && N_ACTION_STEPS > 0 && SERVER_READY_TIMEOUT > 0 && SERVER_POLL_INTERVAL > 0 )) || {
  echo "GPU count, episode settings, and server timeouts must be positive." >&2; exit 2;
}
(( BASE_PORT + START_GPU_ID + NUM_GPUS - 1 < 65536 )) || { echo "Port range exceeds 65535." >&2; exit 2; }

TASKS=()
while IFS= read -r task || [[ -n "$task" ]]; do
  task="${task%$'\r'}"
  [[ -n "$task" && "$task" != \#* ]] || continue
  TASKS+=("$task")
done < "$TASKS_FILE"
((${#TASKS[@]} > 0)) || { echo "No tasks in $TASKS_FILE" >&2; exit 2; }

export PYTHONPATH="$ROOT/src:$ROOT/experiments/robotcasa:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "RoboCasa plan: ${#TASKS[@]} tasks, $NUM_GPUS GPUs, $(( (${#TASKS[@]} + NUM_GPUS - 1) / NUM_GPUS )) waves."
for ((index=0; index<${#TASKS[@]}; index++)); do
  gpu=$((START_GPU_ID + index % NUM_GPUS))
  echo "  GPU $gpu port $((BASE_PORT + gpu)): ${TASKS[index]}"
done
if (( CHECK_ONLY )); then
  echo "RoboCasa evaluation inputs and launch plan are ready."
  exit 0
fi

RUN_DIR="$EVAL_OUTPUT_DIR/robocasa/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
SERVER_PIDS=()
ENV_PIDS=()
ENV_NAMES=()
cleanup() {
  trap - EXIT
  for pid in "${ENV_PIDS[@]:-}" "${SERVER_PIDS[@]:-}"; do
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
  done
  sleep 2
  for pid in "${ENV_PIDS[@]:-}" "${SERVER_PIDS[@]:-}"; do
    [[ -n "$pid" ]] || continue
    kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for ((index=0; index<NUM_GPUS; index++)); do
  gpu=$((START_GPU_ID + index))
  port=$((BASE_PORT + gpu))
  CUDA_VISIBLE_DEVICES="$gpu" "$LAWA_PYTHON" experiments/robotcasa/deployment/model_server/server_policy.py \
    --ckpt_path "$CKPT" \
    --dataset_stats_path "$STATS" \
    --sim_cfg_name sim_robocasa.yaml \
    --sim_task robocasa_full \
    --port "$port" \
    --save_root "$RUN_DIR/forward_outputs" \
    --task_name "eval_gpu${gpu}" \
    > "$RUN_DIR/server_gpu${gpu}_port${port}.log" 2>&1 &
  SERVER_PIDS+=("$!")
done

for ((index=0; index<NUM_GPUS; index++)); do
  gpu=$((START_GPU_ID + index))
  port=$((BASE_PORT + gpu))
  pid="${SERVER_PIDS[index]}"
  deadline=$((SECONDS + SERVER_READY_TIMEOUT))
  ready=0
  while (( SECONDS < deadline )); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "Policy server on GPU $gpu exited before becoming ready." >&2
      tail -n 40 "$RUN_DIR/server_gpu${gpu}_port${port}.log" >&2
      exit 1
    fi
    if (: > /dev/tcp/127.0.0.1/"$port") 2>/dev/null; then
      ready=1
      break
    fi
    sleep "$SERVER_POLL_INTERVAL"
  done
  (( ready )) || { echo "Timed out waiting for policy server on GPU $gpu port $port." >&2; exit 1; }
done

run_task() {
  local task="$1" gpu="$2" port="$3" slug="${1//\//_}"
  mkdir -p "$RUN_DIR/videos/$slug"
  CUDA_VISIBLE_DEVICES="$gpu" "$ROBOCASA_PYTHON" experiments/robotcasa/Robocasa_tabletop/eval_files/simulation_env.py \
    --args.env_name "$task" \
    --args.port "$port" \
    --args.n_episodes "$N_EPISODES" \
    --args.n_envs "$N_ENVS" \
    --args.max_episode_steps "$MAX_EPISODE_STEPS" \
    --args.n_action_steps "$N_ACTION_STEPS" \
    --args.dataset_stats_path "$STATS" \
    --args.sim_task robocasa_full \
    --args.video_out_path "$RUN_DIR/videos/$slug" \
    --args.pretrained_path "$CKPT" \
    > "$RUN_DIR/$slug.log" 2>&1
}

wait_wave() {
  local failed=0 index
  for ((index=0; index<${#ENV_PIDS[@]}; index++)); do
    if wait "${ENV_PIDS[index]}"; then
      echo "Finished: ${ENV_NAMES[index]}"
    else
      echo "Failed: ${ENV_NAMES[index]} (see $RUN_DIR/${ENV_NAMES[index]//\//_}.log)" >&2
      failed=1
    fi
  done
  ENV_PIDS=()
  ENV_NAMES=()
  return "$failed"
}

failed=0
for ((index=0; index<${#TASKS[@]}; index++)); do
  gpu=$((START_GPU_ID + index % NUM_GPUS))
  port=$((BASE_PORT + gpu))
  run_task "${TASKS[index]}" "$gpu" "$port" &
  ENV_PIDS+=("$!")
  ENV_NAMES+=("${TASKS[index]}")
  if (( ${#ENV_PIDS[@]} == NUM_GPUS || index + 1 == ${#TASKS[@]} )); then
    if ! wait_wave; then
      failed=1
      break
    fi
  fi
done

"$LAWA_PYTHON" experiments/robotcasa/summarize_robocasa_eval.py "$RUN_DIR"
echo "Results: $RUN_DIR"
(( failed == 0 )) || exit 1
