import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from experiments.libero_plus.bootstrap import setup_libero_plus

setup_libero_plus()

from libero.libero import benchmark  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Launch persistent LIBERO-plus workers.")
    parser.add_argument("--task", required=True, help="Hydra task config choice, e.g. libero_uncond_2cam224_1e-4")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-trials", type=int, default=1)
    parser.add_argument("--suites", nargs="+", default=["libero_10", "libero_object", "libero_spatial", "libero_goal"])
    parser.add_argument("--gpus", nargs="+", default=["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15"])
    parser.add_argument("--workers-per-suite", type=int, default=2)
    parser.add_argument("--session", default="libero_plus_persistent")
    parser.add_argument("--kill-existing", action="store_true")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    return parser.parse_args()


def chunk_ranges(n_tasks: int, chunks: int):
    base = n_tasks // chunks
    rem = n_tasks % chunks
    start = 0
    for idx in range(chunks):
        size = base + (1 if idx < rem else 0)
        end = start + size
        yield start, end
        start = end


def main():
    args = parse_args()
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

    if args.kill_existing:
        subprocess.run(["tmux", "kill-session", "-t", args.session], check=False)

    subprocess.run(["tmux", "new-session", "-d", "-s", args.session, "bash"], check=True)

    commands = []
    for idx, item in enumerate(assignments):
        suite = item["suite"]
        gpu = item["gpu"]
        start = item["task_start"]
        limit = item["task_limit"]
        window_name = f"gpu{gpu}_{suite}_{start}_{item['task_end']}"
        log_file = log_dir / f"gpu{gpu}_{suite}_{start}_{item['task_end']}.log"
        worker_args = [
            "python",
            "experiments/libero_plus/eval_libero_plus_worker.py",
            f"task={args.task}",
            f"ckpt={args.ckpt}",
            f"gpu_id={gpu}",
            f"EVALUATION.task_suite_name={suite}",
            f"EVALUATION.num_trials={args.num_trials}",
            f"EVALUATION.output_dir={output_dir}",
            f"MULTIRUN.task_start={start}",
            f"MULTIRUN.task_limit={limit}",
            *args.extra,
        ]
        cmd = (
            f"cd {shlex.quote(str(project_root))} && "
            f"CUDA_VISIBLE_DEVICES={shlex.quote(gpu)} "
            f"PYOPENGL_PLATFORM=osmesa MUJOCO_GL=osmesa "
            + shlex.join(worker_args)
            + f" > {shlex.quote(str(log_file))} 2>&1"
        )
        commands.append({"assignment": item, "log_file": str(log_file), "command": cmd})
        if idx == 0:
            subprocess.run(["tmux", "rename-window", "-t", f"{args.session}:0", window_name], check=True)
            target = f"{args.session}:0"
        else:
            subprocess.run(["tmux", "new-window", "-t", args.session, "-n", window_name, "bash"], check=True)
            target = f"{args.session}:{idx}"
        subprocess.run(["tmux", "send-keys", "-t", target, cmd, "C-m"], check=True)

    with (output_dir / "launch_commands.json").open("w", encoding="utf-8") as f:
        json.dump(commands, f, indent=2)

    print(f"Launched {len(assignments)} persistent workers in tmux session: {args.session}")
    print(f"Output dir: {output_dir}")
    for item in assignments:
        print(
            f"GPU{item['gpu']}: {item['suite']} "
            f"[{item['task_start']}, {item['task_end']}) / {item['n_tasks']}"
        )


if __name__ == "__main__":
    main()
