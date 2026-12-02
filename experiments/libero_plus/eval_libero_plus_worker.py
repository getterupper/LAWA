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
from omegaconf import DictConfig, OmegaConf, open_dict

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


def _atomic_json_dump(path: Path, payload: dict) -> None:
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


def _resolve_range(cfg: DictConfig, n_tasks: int) -> tuple[int, int]:
    start = max(int(cfg.MULTIRUN.get("task_start", 0)), 0)
    limit = cfg.MULTIRUN.get("task_limit", None)
    if limit is None:
        end = n_tasks
    else:
        end = min(n_tasks, start + int(limit))
    if end < start:
        end = start
    return start, end


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero_plus.yaml")
def main(cfg: DictConfig):
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")
    started_at = time.time()

    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None.")
    _validate_visualize_future_video_cfg(cfg)

    env_num = int(cfg.EVALUATION.get("env_num", 1))
    if env_num != 1:
        raise ValueError("Persistent LIBERO-plus worker supports only EVALUATION.env_num=1.")

    suite_name = str(cfg.EVALUATION.task_suite_name)
    gpu_id = int(cfg.gpu_id)
    output_root = Path(cfg.EVALUATION.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[suite_name](
        task_order_index=int(cfg.EVALUATION.get("task_order_index", 0))
    )
    n_tasks = int(task_suite.n_tasks)
    task_start, task_end = _resolve_range(cfg, n_tasks)
    total_assigned = max(task_end - task_start, 0)

    status_file = output_root / "worker_status" / f"gpu{gpu_id}_{suite_name}_{task_start}_{task_end}.json"
    failure_file = output_root / "worker_failures" / f"gpu{gpu_id}_{suite_name}_{task_start}_{task_end}.jsonl"
    _atomic_json_dump(
        status_file,
        {
            "status": "initializing",
            "gpu_id": gpu_id,
            "suite": suite_name,
            "task_start": task_start,
            "task_end": task_end,
            "assigned_tasks": total_assigned,
            "completed_tasks": 0,
            "failed_tasks": 0,
            "successes": 0,
            "total_episodes": 0,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )

    model_device = _resolve_eval_device(cfg)
    model_dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    logging.info(
        "Worker starting: gpu=%s suite=%s range=[%s,%s) tasks=%s device=%s",
        gpu_id,
        suite_name,
        task_start,
        task_end,
        total_assigned,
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
    if action_horizon_cfg is None:
        action_horizon = int(cfg.data.train.num_frames) - 1
    else:
        action_horizon = int(action_horizon_cfg)
    if action_horizon <= 0:
        raise ValueError(f"EVALUATION.action_horizon must be positive, got {action_horizon}")

    video_size = cfg.data.train.get("video_size", [224, 224])
    if len(video_size) != 2:
        raise ValueError(f"data.train.video_size must be [H, W], got {video_size}")
    input_h = int(video_size[0])
    input_w = int(video_size[1])

    video_dir = output_root / suite_name / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    predicted_video_dir = output_root / suite_name / "predicted_videos"
    if bool(cfg.EVALUATION.get("visualize_future_video", False)):
        predicted_video_dir.mkdir(parents=True, exist_ok=True)

    completed = 0
    failed = 0
    successes = 0
    total_episodes = 0
    skipped_existing = 0

    for task_id in range(task_start, task_end):
        task_started_at = time.time()
        task_cfg = _task_cfg(cfg, suite_name, task_id)
        output_dir = output_root / suite_name
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"gpu{gpu_id}_task{task_id}_results.json"

        existing_output_file = output_file
        if not existing_output_file.exists():
            matches = sorted(output_dir.glob(f"gpu*_task{task_id}_results.json"))
            if matches:
                existing_output_file = matches[0]

        if existing_output_file.exists():
            try:
                with existing_output_file.open("r", encoding="utf-8") as f:
                    existing_results = json.load(f)
                completed += 1
                skipped_existing += 1
                if existing_results.get("error"):
                    failed += 1
                successes += int(existing_results.get("successes", 0))
                total_episodes += int(existing_results.get("total_episodes", int(cfg.EVALUATION.num_trials)))
                logging.info("Skipping existing result for %s task %s on gpu %s", suite_name, task_id, gpu_id)
                _atomic_json_dump(
                    status_file,
                    {
                        "status": "running",
                        "gpu_id": gpu_id,
                        "suite": suite_name,
                        "task_start": task_start,
                        "task_end": task_end,
                        "assigned_tasks": total_assigned,
                        "completed_tasks": completed,
                        "failed_tasks": failed,
                        "successes": successes,
                        "total_episodes": total_episodes,
                        "skipped_existing": skipped_existing,
                        "last_task_id": int(task_id),
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "elapsed_seconds": time.time() - started_at,
                    },
                )
                continue
            except Exception:
                logging.warning("Could not read existing result for %s task %s; rerunning.", suite_name, task_id)

        results = {
            "task_suite": suite_name,
            "task_id": int(task_id),
            "task_description": None,
            "successes": 0,
            "total_episodes": int(cfg.EVALUATION.num_trials),
            "gpu_id": gpu_id,
            "success_episodes": [],
            "failure_episodes": [],
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration": 0,
            "worker_task_start": task_start,
            "worker_task_end": task_end,
        }

        try:
            logging.info("Running %s task %s on gpu %s", suite_name, task_id, gpu_id)
            task = task_suite.get_task(task_id)
            initial_states = task_suite.get_task_init_states(task_id)
            while len(initial_states) < int(cfg.EVALUATION.num_trials):
                need = int(cfg.EVALUATION.num_trials) - len(initial_states)
                initial_states.extend(initial_states[:need])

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
            _atomic_json_dump(
                status_file,
                {
                    "status": "running",
                    "gpu_id": gpu_id,
                    "suite": suite_name,
                    "task_start": task_start,
                    "task_end": task_end,
                    "assigned_tasks": total_assigned,
                    "completed_tasks": completed,
                    "failed_tasks": failed,
                    "successes": successes,
                    "total_episodes": total_episodes,
                    "skipped_existing": skipped_existing,
                    "last_task_id": int(task_id),
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "elapsed_seconds": time.time() - started_at,
                },
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    _atomic_json_dump(
        status_file,
        {
            "status": "complete",
            "gpu_id": gpu_id,
            "suite": suite_name,
            "task_start": task_start,
            "task_end": task_end,
            "assigned_tasks": total_assigned,
            "completed_tasks": completed,
            "failed_tasks": failed,
            "successes": successes,
            "total_episodes": total_episodes,
            "skipped_existing": skipped_existing,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_seconds": time.time() - started_at,
        },
    )
    logging.info(
        "Worker complete: gpu=%s suite=%s range=[%s,%s) completed=%s failed=%s successes=%s/%s",
        gpu_id,
        suite_name,
        task_start,
        task_end,
        completed,
        failed,
        successes,
        total_episodes,
    )


if __name__ == "__main__":
    main()
