import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from experiments.libero_plus.bootstrap import setup_libero_plus

setup_libero_plus()

from libero.libero import benchmark  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Launch LIBERO-plus workers in parallel using multiprocessing.")
    parser.add_argument("--task", required=True, help="Hydra task config choice, e.g. libero_uncond_2cam224_1e-4")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-trials", type=int, default=1)
    parser.add_argument("--suites", nargs="+", default=["libero_10", "libero_object", "libero_spatial", "libero_goal"])
    parser.add_argument("--gpus", nargs="+", default=["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15"])
    parser.add_argument("--workers-per-suite", type=int, default=2)
    parser.add_argument("--max-workers", type=int, default=None, help="Max concurrent processes. Default: number of assignments (one per GPU).")
    parser.add_argument(
        "--save-attention-maps",
        action="store_true",
        help="Save action-token to first-frame vision-token attention maps.",
    )
    parser.add_argument(
        "--attention-last-n-layers",
        type=int,
        default=1,
        help="Average the final N MoT layers before video-token rollout.",
    )
    parser.add_argument(
        "--attention-alpha",
        type=float,
        default=0.55,
        help="Heatmap overlay opacity in [0,1].",
    )
    parser.add_argument(
        "--attention-colormap",
        default="turbo",
        help="Matplotlib colormap used for attention overlays.",
    )
    parser.add_argument(
        "--attention-save-every",
        type=int,
        default=1,
        help="Capture every N policy replans.",
    )
    parser.add_argument(
        "--attention-max-maps-per-episode",
        type=int,
        default=1,
        help="Maximum maps per episode; 0 means unlimited.",
    )
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    return parser.parse_args()


def build_attention_overrides(args: argparse.Namespace) -> list[str]:
    if args.attention_last_n_layers <= 0:
        raise ValueError("--attention-last-n-layers must be positive.")
    if not 0.0 <= args.attention_alpha <= 1.0:
        raise ValueError("--attention-alpha must be in [0,1].")
    if args.attention_save_every <= 0:
        raise ValueError("--attention-save-every must be positive.")
    if args.attention_max_maps_per_episode < 0:
        raise ValueError("--attention-max-maps-per-episode must be >= 0.")
    if not args.save_attention_maps:
        return []
    return [
        "EVALUATION.save_attention_maps=true",
        f"EVALUATION.attention_last_n_layers={args.attention_last_n_layers}",
        f"EVALUATION.attention_alpha={args.attention_alpha}",
        f"EVALUATION.attention_colormap={args.attention_colormap}",
        f"EVALUATION.attention_save_every={args.attention_save_every}",
        (
            "EVALUATION.attention_max_maps_per_episode="
            f"{args.attention_max_maps_per_episode}"
        ),
    ]


def chunk_ranges(n_tasks: int, chunks: int):
    base = n_tasks // chunks
    rem = n_tasks % chunks
    start = 0
    for idx in range(chunks):
        size = base + (1 if idx < rem else 0)
        end = start + size
        yield start, end
        start = end


def run_worker(cmd: str, log_file: str, assignment: dict):
    """Run a single worker subprocess and wait for it to complete."""
    suite = assignment["suite"]
    gpu = assignment["gpu"]
    worker_idx = assignment["worker_idx"]

    # Ensure log directory exists
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYOPENGL_PLATFORM"] = "osmesa"
    env["MUJOCO_GL"] = "osmesa"

    start_time = time.time()
    print(f"[START] GPU{gpu} | {suite} worker {worker_idx} | tasks [{assignment['task_start']}, {assignment['task_end']})")

    with open(log_file, "w", encoding="utf-8") as f:
        # Write header
        f.write(f"# Worker: GPU{gpu} | {suite} | tasks [{assignment['task_start']}, {assignment['task_end']})\n")
        f.write(f"# Command: {cmd}\n")
        f.write(f"# Started at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")
        f.flush()

        proc = subprocess.Popen(
            cmd,
            shell=True,
            stdout=f,
            stderr=subprocess.STDOUT,
            cwd=str(project_root),
            env=env,
        )

        try:
            returncode = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise

    elapsed = time.time() - start_time
    status = "SUCCESS" if returncode == 0 else f"FAILED (code {returncode})"
    print(f"[DONE] GPU{gpu} | {suite} worker {worker_idx} | {status} | {elapsed:.1f}s")

    return {
        "assignment": assignment,
        "returncode": returncode,
        "elapsed": elapsed,
        "log_file": log_file,
    }


def main():
    args = parse_args()
    attention_overrides = build_attention_overrides(args)
    output_dir = Path(args.output_dir).expanduser().resolve()
    log_dir = output_dir / "worker_logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    total_workers = len(args.suites) * args.workers_per_suite
    if len(args.gpus) < total_workers:
        raise ValueError(f"Need at least {total_workers} GPUs, got {len(args.gpus)}: {args.gpus}")

    benchmark_dict = benchmark.get_benchmark_dict()
    assignments = []
    gpu_index = 0
    for suite in args.suites:
        task_suite = benchmark_dict[suite](task_order_index=0)
        n_tasks = int(task_suite.n_tasks)
        for worker_idx, (start, end) in enumerate(chunk_ranges(n_tasks, args.workers_per_suite)):
            gpu = str(args.gpus[gpu_index])
            gpu_index += 1
            assignments.append(
                {
                    "suite": suite,
                    "worker_idx": worker_idx,
                    "gpu": gpu,
                    "task_start": start,
                    "task_end": end,
                    "task_limit": end - start,
                    "n_tasks": n_tasks,
                }
            )

    with (output_dir / "assignments.json").open("w", encoding="utf-8") as f:
        json.dump(assignments, f, indent=2)

    # Build commands
    commands = []
    for item in assignments:
        suite = item["suite"]
        gpu = item["gpu"]
        start = item["task_start"]
        limit = item["task_limit"]
        log_file = str(log_dir / f"gpu{gpu}_{suite}_{start}_{item['task_end']}.log")
        worker_args = [
            sys.executable,
            "experiments/libero_plus/eval_libero_plus_worker.py",
            f"task={args.task}",
            f"ckpt={args.ckpt}",
            f"gpu_id={gpu}",
            f"EVALUATION.task_suite_name={suite}",
            f"EVALUATION.num_trials={args.num_trials}",
            f"EVALUATION.output_dir={output_dir}",
            f"MULTIRUN.task_start={start}",
            f"MULTIRUN.task_limit={limit}",
            *attention_overrides,
            *args.extra,
        ]
        cmd = shlex.join(worker_args)
        commands.append({"assignment": item, "log_file": log_file, "command": cmd})

    with (output_dir / "launch_commands.json").open("w", encoding="utf-8") as f:
        json.dump(commands, f, indent=2)

    # Launch workers in parallel using ProcessPoolExecutor
    max_workers = args.max_workers if args.max_workers is not None else len(assignments)
    print(f"Launching {len(assignments)} workers with max concurrency = {max_workers}")
    print(f"Output dir: {output_dir}")
    print(f"Save attention maps: {args.save_attention_maps}")
    if args.save_attention_maps:
        print(
            "Attention config: "
            f"last_n_layers={args.attention_last_n_layers}, "
            f"save_every={args.attention_save_every}, "
            f"max_per_episode={args.attention_max_maps_per_episode}, "
            f"alpha={args.attention_alpha}, "
            f"colormap={args.attention_colormap}"
        )
    for item in assignments:
        print(
            f"  GPU{item['gpu']}: {item['suite']} "
            f"[{item['task_start']}, {item['task_end']}) / {item['n_tasks']}"
        )
    print("-" * 60)

    results = []
    overall_start = time.time()

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(run_worker, c["command"], c["log_file"], c["assignment"]): c
            for c in commands
        }

        for future in as_completed(futures):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                cmd_info = futures[future]
                print(f"[ERROR] GPU{cmd_info['assignment']['gpu']} | {cmd_info['assignment']['suite']} worker {cmd_info['assignment']['worker_idx']}: {e}")
                results.append({
                    "assignment": cmd_info["assignment"],
                    "returncode": -1,
                    "elapsed": 0,
                    "log_file": cmd_info["log_file"],
                    "error": str(e),
                })

    overall_elapsed = time.time() - overall_start

    # Summary
    success_count = sum(1 for r in results if r.get("returncode") == 0)
    fail_count = len(results) - success_count

    print("=" * 60)
    print(f"All workers finished. Total time: {overall_elapsed:.1f}s")
    print(f"  Success: {success_count}/{len(results)}")
    print(f"  Failed:  {fail_count}/{len(results)}")

    if fail_count > 0:
        print("\nFailed workers:")
        for r in results:
            if r.get("returncode") != 0:
                a = r["assignment"]
                print(f"  - GPU{a['gpu']} {a['suite']} [{a['task_start']}, {a['task_end']}): log={r['log_file']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
