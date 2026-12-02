import copy
import gc
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
libero_eval_dir = project_root / "experiments" / "libero"
if str(libero_eval_dir) not in sys.path:
    sys.path.insert(0, str(libero_eval_dir))

from experiments.libero_plus.bootstrap import setup_libero_plus

setup_libero_plus()

from experiments.libero_plus.eval_libero_plus_single import (  # noqa: E402
    NumpyEncoder,
    _load_model_checkpoint,
    _mixed_precision_to_model_dtype,
    _resolve_dataset_stats_path,
    _resolve_eval_device,
    _validate_visualize_future_video_cfg,
    run_single_task,
)
from lawa.datasets.lerobot.processors.lawa_processor import LAWAProcessor  # noqa: E402
from lawa.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json  # noqa: E402
from lawa.utils.pytorch_utils import set_global_seed  # noqa: E402
from libero.libero import benchmark  # noqa: E402

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _atomic_json_dump(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, cls=NumpyEncoder)
    os.replace(tmp, path)


def _task_cfg(base_cfg: DictConfig, suite_name: str, task_id: int) -> DictConfig:
    cfg = copy.deepcopy(base_cfg)
    with open_dict(cfg):
        cfg.EVALUATION.task_suite_name = suite_name
        cfg.EVALUATION.task_id = int(task_id)
        cfg.gpu_id = int(base_cfg.gpu_id)
    return cfg


def _as_list(value) -> list[str]:
    if isinstance(value, (list, tuple, ListConfig)):
        return [str(x) for x in value]
    if value is None:
        return []
    return [x.strip() for x in str(value).split(",") if x.strip()]


def _worker_cfg(cfg: DictConfig) -> DictConfig:
    return cfg.get("WORKER", OmegaConf.create({}))


def _resolve_suite_names(cfg: DictConfig) -> list[str]:
    worker = _worker_cfg(cfg)
    if worker.get("task_suite_names") is not None:
        names = _as_list(worker.task_suite_names)
    else:
        names = _as_list(cfg.MULTIRUN.task_suite_names)
    if not names:
        raise ValueError("No LIBERO-plus task suites configured.")
    return names


def _resolve_task_range(cfg: DictConfig, n_tasks: int) -> tuple[int, int]:
    worker = _worker_cfg(cfg)
    start = max(int(worker.get("task_start", cfg.MULTIRUN.get("task_start", 0))), 0)
    limit = worker.get("task_limit", cfg.MULTIRUN.get("task_limit", None))
    end = n_tasks if limit is None else min(n_tasks, start + int(limit))
    if end < start:
        end = start
    return start, end


def _build_global_tasks(cfg: DictConfig) -> list[dict]:
    benchmark_dict = benchmark.get_benchmark_dict()
    tasks = []
    global_idx = 0
    for suite_name in _resolve_suite_names(cfg):
        task_suite = benchmark_dict[suite_name](
            task_order_index=int(cfg.EVALUATION.get("task_order_index", 0))
        )
        task_start, task_end = _resolve_task_range(cfg, int(task_suite.n_tasks))
        for task_id in range(task_start, task_end):
            tasks.append(
                {
                    "global_index": global_idx,
                    "suite": suite_name,
                    "task_id": int(task_id),
                    "suite_n_tasks": int(task_suite.n_tasks),
                }
            )
            global_idx += 1
    return tasks


def _load_existing_result(output_dir: Path, suite_name: str, task_id: int):
    suite_dir = output_dir / suite_name
    matches = sorted(suite_dir.glob(f"gpu*_task{task_id}_results.json"))
    for path in matches:
        try:
            with path.open("r", encoding="utf-8") as f:
                return path, json.load(f)
        except Exception:
            logging.warning("Could not read existing result %s; ignoring it.", path)
    return None, None


def _write_status(
    path: Path,
    *,
    status: str,
    worker_id: int,
    num_workers: int,
    gpu_id: int,
    assigned_tasks: int,
    completed: int,
    failed: int,
    successes: int,
    total_episodes: int,
    skipped_existing: int,
    started_at: float,
    current_task: dict | None = None,
) -> None:
    payload = {
        "status": status,
        "worker_id": worker_id,
        "num_workers": num_workers,
        "gpu_id": gpu_id,
        "assigned_tasks": assigned_tasks,
        "completed_tasks": completed,
        "failed_tasks": failed,
        "successes": successes,
        "total_episodes": total_episodes,
        "skipped_existing": skipped_existing,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": time.time() - started_at,
    }
    if current_task is not None:
        payload["current_task"] = current_task
    _atomic_json_dump(path, payload)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero_plus.yaml")
def main(cfg: DictConfig):
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")
    started_at = time.time()
    worker = _worker_cfg(cfg)
    worker_id = int(worker.get("worker_id", os.environ.get("WORKER_ID", 0)))
    num_workers = int(worker.get("num_workers", os.environ.get("NUM_WORKERS", 1)))
    if worker_id < 0 or worker_id >= num_workers:
        raise ValueError(f"Invalid worker_id={worker_id}; expected 0 <= worker_id < {num_workers}.")

    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed) + worker_id, get_worker_init_fn=False)
    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None.")
    _validate_visualize_future_video_cfg(cfg)

    env_num = int(cfg.EVALUATION.get("env_num", 1))
    if env_num != 1:
        raise ValueError("Sharded LIBERO-plus worker supports only EVALUATION.env_num=1.")

    gpu_id = int(cfg.gpu_id)
    output_root = Path(cfg.EVALUATION.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    all_tasks = _build_global_tasks(cfg)
    assigned_tasks = [task for task in all_tasks if task["global_index"] % num_workers == worker_id]
    assignment_file = output_root / "worker_assignments" / f"worker{worker_id:04d}_gpu{gpu_id}.json"
    _atomic_json_dump(
        assignment_file,
        {
            "worker_id": worker_id,
            "num_workers": num_workers,
            "gpu_id": gpu_id,
            "assigned_tasks": assigned_tasks,
            "total_global_tasks": len(all_tasks),
        },
    )
    if bool(worker.get("create_only", False)):
        logging.info(
            "WORKER.create_only=true; wrote assignment for worker=%s/%s and exiting.",
            worker_id,
            num_workers,
        )
        return

    status_file = output_root / "worker_status" / f"worker{worker_id:04d}_gpu{gpu_id}.json"
    failure_file = output_root / "worker_failures" / f"worker{worker_id:04d}_gpu{gpu_id}.jsonl"
    _write_status(
        status_file,
        status="initializing",
        worker_id=worker_id,
        num_workers=num_workers,
        gpu_id=gpu_id,
        assigned_tasks=len(assigned_tasks),
        completed=0,
        failed=0,
        successes=0,
        total_episodes=0,
        skipped_existing=0,
        started_at=started_at,
    )

    model_device = _resolve_eval_device(cfg)
    model_dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    logging.info(
        "Sharded worker starting: worker=%s/%s gpu=%s assigned=%s global_tasks=%s device=%s",
        worker_id,
        num_workers,
        gpu_id,
        len(assigned_tasks),
        len(all_tasks),
        model_device,
    )

    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
    _load_model_checkpoint(model, str(cfg.ckpt))
    model = model.to(model_device).eval()

    dataset_stats_path = _resolve_dataset_stats_path(cfg)
    dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
    processor: LAWAProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(dataset_stats)
    logging.info("Using dataset stats: %s", dataset_stats_path)

    action_horizon_cfg = cfg.EVALUATION.get("action_horizon", None)
    action_horizon = int(cfg.data.train.num_frames) - 1 if action_horizon_cfg is None else int(action_horizon_cfg)
    if action_horizon <= 0:
        raise ValueError(f"EVALUATION.action_horizon must be positive, got {action_horizon}")

    video_size = cfg.data.train.get("video_size", [224, 224])
    if len(video_size) != 2:
        raise ValueError(f"data.train.video_size must be [H, W], got {video_size}")
    input_h = int(video_size[0])
    input_w = int(video_size[1])

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite_cache = {}
    completed = 0
    failed = 0
    successes = 0
    total_episodes = 0
    skipped_existing = 0

    for item in assigned_tasks:
        suite_name = item["suite"]
        task_id = int(item["task_id"])
        task_started_at = time.time()
        current_task = {"suite": suite_name, "task_id": task_id, "global_index": item["global_index"]}
        _write_status(
            status_file,
            status="running",
            worker_id=worker_id,
            num_workers=num_workers,
            gpu_id=gpu_id,
            assigned_tasks=len(assigned_tasks),
            completed=completed,
            failed=failed,
            successes=successes,
            total_episodes=total_episodes,
            skipped_existing=skipped_existing,
            started_at=started_at,
            current_task=current_task,
        )

        output_dir = output_root / suite_name
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"gpu{gpu_id}_task{task_id}_results.json"
        existing_path, existing_results = _load_existing_result(output_root, suite_name, task_id)
        if existing_results is not None:
            completed += 1
            skipped_existing += 1
            if existing_results.get("error"):
                failed += 1
            successes += int(existing_results.get("successes", 0))
            total_episodes += int(existing_results.get("total_episodes", int(cfg.EVALUATION.num_trials)))
            logging.info("Skipping existing result for %s task %s: %s", suite_name, task_id, existing_path)
            continue

        task_cfg = _task_cfg(cfg, suite_name, task_id)
        results = {
            "task_suite": suite_name,
            "task_id": task_id,
            "task_description": None,
            "successes": 0,
            "total_episodes": int(cfg.EVALUATION.num_trials),
            "gpu_id": gpu_id,
            "worker_id": worker_id,
            "num_workers": num_workers,
            "global_task_index": int(item["global_index"]),
            "success_episodes": [],
            "failure_episodes": [],
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration": 0,
        }

        try:
            if suite_name not in task_suite_cache:
                task_suite_cache[suite_name] = benchmark_dict[suite_name](
                    task_order_index=int(cfg.EVALUATION.get("task_order_index", 0))
                )
            task_suite = task_suite_cache[suite_name]
            task = task_suite.get_task(task_id)
            initial_states = task_suite.get_task_init_states(task_id)
            while len(initial_states) < int(cfg.EVALUATION.num_trials):
                need = int(cfg.EVALUATION.num_trials) - len(initial_states)
                initial_states.extend(initial_states[:need])

            video_dir = output_root / suite_name / "videos"
            video_dir.mkdir(parents=True, exist_ok=True)
            predicted_video_dir = output_root / suite_name / "predicted_videos"
            if bool(cfg.EVALUATION.get("visualize_future_video", False)):
                predicted_video_dir.mkdir(parents=True, exist_ok=True)

            logging.info(
                "Running suite=%s task=%s global=%s worker=%s gpu=%s",
                suite_name,
                task_id,
                item["global_index"],
                worker_id,
                gpu_id,
            )
            task_results = run_single_task(
                task=task,
                initial_states=initial_states,
                model=model,
                processor=processor,
                cfg=task_cfg,
                video_dir=video_dir,
                predicted_video_dir=predicted_video_dir,
                action_horizon=action_horizon,
                input_w=input_w,
                input_h=input_h,
                model_device=model_device,
            )
            results.update(task_results)
            successes += int(results.get("successes", 0))
            total_episodes += int(results.get("total_episodes", int(cfg.EVALUATION.num_trials)))
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            failed += 1
            results["error"] = repr(exc)
            results["traceback"] = traceback.format_exc()
            total_episodes += int(cfg.EVALUATION.num_trials)
            failure_file.parent.mkdir(parents=True, exist_ok=True)
            with failure_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(results, cls=NumpyEncoder) + "\n")
            logging.exception("Task failed but worker will continue: %s task %s", suite_name, task_id)
        finally:
            results["duration"] = time.time() - task_started_at
            _atomic_json_dump(output_file, results)
            completed += 1
            _write_status(
                status_file,
                status="running",
                worker_id=worker_id,
                num_workers=num_workers,
                gpu_id=gpu_id,
                assigned_tasks=len(assigned_tasks),
                completed=completed,
                failed=failed,
                successes=successes,
                total_episodes=total_episodes,
                skipped_existing=skipped_existing,
                started_at=started_at,
                current_task=current_task,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    _write_status(
        status_file,
        status="complete",
        worker_id=worker_id,
        num_workers=num_workers,
        gpu_id=gpu_id,
        assigned_tasks=len(assigned_tasks),
        completed=completed,
        failed=failed,
        successes=successes,
        total_episodes=total_episodes,
        skipped_existing=skipped_existing,
        started_at=started_at,
    )
    logging.info(
        "Sharded worker complete: worker=%s/%s gpu=%s completed=%s failed=%s successes=%s/%s skipped=%s",
        worker_id,
        num_workers,
        gpu_id,
        completed,
        failed,
        successes,
        total_episodes,
        skipped_existing,
    )


if __name__ == "__main__":
    main()
