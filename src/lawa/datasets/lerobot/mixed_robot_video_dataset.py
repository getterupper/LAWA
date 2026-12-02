from __future__ import annotations

import hashlib
import os
from typing import Optional

import numpy as np
import torch
import torchvision.transforms.functional as transforms_F
from accelerate import PartialState
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from lawa.datasets.dataset_utils import CenterCrop, Normalize, ResizeSmallestSideAspectPreserving
from lawa.utils import misc
from lawa.utils.logging_config import get_logger

from .aligned_lerobot_dataset import AlignedLeRobotDataset
from .robot_video_dataset import DEFAULT_PROMPT
from .utils.normalizer import load_dataset_stats_from_json, save_dataset_stats_to_json

logger = get_logger(__name__)


class MixedRobotVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        datasets,
        shape_meta,
        num_frames=33,
        video_size=None,
        camera_key=None,
        processor=None,
        text_embedding_cache_dir=None,
        context_len=128,
        pretrained_norm_stats=None,
        val_set_proportion=0.05,
        is_training_set=False,
        global_sample_stride=1,
        action_video_freq_ratio: int = 1,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: str = "horizontal",
        override_instruction: Optional[str] = None,
    ):
        self.datasets = []
        self.dataset_weights = []
        self.num_frames = int(num_frames)
        self.action_video_freq_ratio = int(action_video_freq_ratio)
        self.video_size = [384, 640] if video_size is None else list(video_size)
        self.camera_key = camera_key
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = int(context_len)
        self.skip_padding_as_possible = bool(skip_padding_as_possible)
        self.max_padding_retry = int(max_padding_retry)
        self.concat_multi_camera = concat_multi_camera
        self.override_instruction = override_instruction
        self.is_training_set = bool(is_training_set)

        assert (self.num_frames - 1) % self.action_video_freq_ratio == 0
        assert ((self.num_frames - 1) // self.action_video_freq_ratio) % 4 == 0
        self.video_sample_indices = list(range(0, self.num_frames, self.action_video_freq_ratio))

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(args={"mean": 0.5, "std": 0.5})

        for dataset_id, dataset_cfg in enumerate(datasets):
            cfg = OmegaConf.to_container(dataset_cfg, resolve=True)
            weight = float(cfg.get("weight", 1.0))
            self.dataset_weights.append(weight)
            dataset_name = cfg.get("dataset_name") or os.path.basename(str(cfg["dataset_dirs"][0]))
            dataset_action_state_transforms = cfg.get("action_state_transforms")
            if dataset_action_state_transforms is not None:
                instantiated_transforms = []
                for transform_cfg in dataset_action_state_transforms:
                    if isinstance(transform_cfg, (dict, DictConfig)):
                        instantiated_transforms.append(instantiate(transform_cfg))
                    else:
                        instantiated_transforms.append(transform_cfg)
                dataset_action_state_transforms = instantiated_transforms
            lerobot_dataset = AlignedLeRobotDataset(
                dataset_dirs=list(cfg["dataset_dirs"]),
                shape_meta=cfg["shape_meta"],
                obs_size=self.num_frames,
                action_size=self.num_frames - 1,
                val_set_proportion=float(cfg.get("val_set_proportion", val_set_proportion)),
                is_training_set=bool(cfg.get("is_training_set", is_training_set)),
                global_sample_stride=int(cfg.get("global_sample_stride", global_sample_stride)),
                task_prompt_field=str(cfg.get("task_prompt_field", "task")),
                alignment_profile=str(cfg["alignment_profile"]),
                dataset_name=dataset_name,
                dataset_id=dataset_id,
                action_state_transforms=dataset_action_state_transforms,
            )
            lerobot_dataset.pretrained_norm_stats = cfg.get("pretrained_norm_stats")
            lerobot_dataset._set_return_images(True)
            self.datasets.append(lerobot_dataset)

        weight_sum = sum(self.dataset_weights)
        if weight_sum <= 0:
            raise ValueError("Dataset weights must sum to a positive value.")
        self.dataset_probs = [w / weight_sum for w in self.dataset_weights]
        self.cumulative_sizes = np.cumsum([len(dataset) for dataset in self.datasets]).tolist()
        self.shape_meta = OmegaConf.to_container(shape_meta, resolve=True)

        self.processor = None
        if processor is not None:
            if isinstance(processor, DictConfig):
                processor = instantiate(processor)
            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError("pretrained_norm_stats must be provided for validation/test sets.")
                if PartialState().is_main_process:
                    logger.info("Preparing mixed dataset stats for normalization...")
                    dataset_stats = self.get_dataset_stats(processor)
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
                else:
                    dataset_stats = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                if PartialState().is_main_process:
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
            processor.set_normalizer_from_stats(dataset_stats)
            for dataset in self.datasets:
                dataset.set_processor(processor)
            self.processor = processor

    @staticmethod
    def _sanitize_stats_name(name: str) -> str:
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in name)
        return safe.strip("._") or "dataset"

    def _default_sub_stats_path(self, dataset) -> str:
        work_dir = misc.get_work_dir()
        dataset_name = getattr(dataset, "dataset_name", None) or f"dataset_{getattr(dataset, 'dataset_id', 0)}"
        filename = f"{self._sanitize_stats_name(dataset_name)}_dataset_stats.json"
        return os.path.join(work_dir, filename)

    def _load_or_compute_subdataset_stats(self, dataset, processor):
        pretrained_norm_stats = getattr(dataset, "pretrained_norm_stats", None)
        stats_save_path = self._default_sub_stats_path(dataset)

        if pretrained_norm_stats:
            logger.info(
                "Using sub-dataset stats for `%s`: %s",
                getattr(dataset, "dataset_name", "unknown"),
                pretrained_norm_stats,
            )
            dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
        else:
            logger.info(
                "Calculating sub-dataset stats for `%s`...",
                getattr(dataset, "dataset_name", "unknown"),
            )
            dataset_stats = dataset.get_dataset_stats(processor)

        save_dataset_stats_to_json(dataset_stats, stats_save_path)
        return dataset_stats

    def __len__(self):
        return sum(len(dataset) for dataset in self.datasets)

    def _sample_train_index(self, idx: int) -> tuple[int, int]:
        rng = np.random.default_rng(seed=int(idx) + 17)
        dataset_index = int(rng.choice(len(self.datasets), p=self.dataset_probs))
        local_index = int(rng.integers(len(self.datasets[dataset_index])))
        return dataset_index, local_index

    def _resolve_eval_index(self, idx: int) -> tuple[int, int]:
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds {len(self)}.")
        dataset_index = int(np.searchsorted(self.cumulative_sizes, idx, side="right"))
        prev_cum_size = 0 if dataset_index == 0 else self.cumulative_sizes[dataset_index - 1]
        return dataset_index, idx - prev_cum_size

    def _select_sample(self, idx: int):
        if self.is_training_set:
            dataset_index, local_index = self._sample_train_index(idx)
        else:
            dataset_index, local_index = self._resolve_eval_index(idx)
        return self.datasets[dataset_index], dataset_index, local_index

    def _format_video(self, sample):
        image_is_pad = sample["image_is_pad"]
        video = sample["pixel_values"]
        num_cameras = 1
        if video.ndim == 5:
            video = video[:, self.video_sample_indices, :, :, :]
            num_cameras, t_video, c, _, _ = video.shape
        else:
            video = video[self.video_sample_indices, :, :, :]
            t_video, c, _, _ = video.shape
        image_is_pad = image_is_pad[self.video_sample_indices]

        video = video.view(num_cameras, t_video, c, video.shape[-2], video.shape[-1])
        if self.concat_multi_camera == "robotwin":
            if num_cameras != 3:
                raise ValueError("`concat_multi_camera='robotwin'` requires exactly 3 cameras.")
            cam_top = transforms_F.resize(video[0], size=[256, 320], interpolation=transforms_F.InterpolationMode.BILINEAR, antialias=True)
            cam_left = transforms_F.resize(video[1], size=[128, 160], interpolation=transforms_F.InterpolationMode.BILINEAR, antialias=True)
            cam_right = transforms_F.resize(video[2], size=[128, 160], interpolation=transforms_F.InterpolationMode.BILINEAR, antialias=True)
            video = torch.cat([cam_top, torch.cat([cam_left, cam_right], dim=-1)], dim=-2)
        elif num_cameras > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-1)
            elif self.concat_multi_camera == "vertical":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-2)
            else:
                raise ValueError(f"Invalid concat_multi_camera: {self.concat_multi_camera}")
        else:
            video = video.squeeze(0)

        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)
        return video.permute(1, 0, 2, 3), image_is_pad

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        os.makedirs(self.text_embedding_cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(
            self.text_embedding_cache_dir,
            f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt",
        )
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/precompute_text_embeds.py first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()
        context[~context_mask] = 0.0
        context_mask = torch.ones_like(context_mask)
        return context, context_mask

    def __getitem__(self, idx):
        dataset, dataset_index, local_index = self._select_sample(idx)
        sample_idx = local_index
        sample = None
        for attempt in range(self.max_padding_retry + 1):
            sample = dataset[sample_idx]
            if not self.skip_padding_as_possible:
                break
            has_pad = bool(sample["action_is_pad"].any().item()) or bool(sample["image_is_pad"].any().item()) or bool(sample["proprio_is_pad"].any().item())
            if not has_pad or attempt >= self.max_padding_retry:
                break
            sample_idx = (sample_idx + 1) % len(dataset)

        video, image_is_pad = self._format_video(sample)
        action = sample["action"]
        proprio = sample["proprio"][:-1, :]
        task = sample["instruction"]
        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = DEFAULT_PROMPT.format(task=task)
        context, context_mask = self._get_cached_text_context(instruction)

        return {
            "video": video,
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "context": context,
            "context_mask": context_mask,
            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["proprio_is_pad"][:-1],
            "action_dim_is_pad": sample["action_dim_is_pad"],
            "proprio_dim_is_pad": sample["proprio_dim_is_pad"],
            "dataset_id": torch.tensor(dataset_index, dtype=torch.long),
        }

    def get_dataset_stats(self, processor):
        stats_list = [self._load_or_compute_subdataset_stats(dataset, processor) for dataset in self.datasets]
        merged = {"state": {}, "action": {}, "num_episodes": 0, "num_transition": 0}
        merged["num_episodes"] = sum(int(stats["num_episodes"]) for stats in stats_list)
        merged["num_transition"] = sum(int(stats["num_transition"]) for stats in stats_list)

        def _merge_key_stats(modality: str, key: str):
            available = [stats[modality][key] for stats in stats_list if key in stats[modality]]
            if not available:
                raise KeyError(f"Missing stats for {modality}.{key}")
            weights = torch.tensor(
                [
                    float(stats[modality][key].get("valid_count", stats["num_transition"]))
                    for stats in stats_list
                    if key in stats[modality]
                ],
                dtype=torch.float32,
            )
            weights = weights / weights.sum().clamp_min(1.0)
            first = available[0]
            merged_key = {
                "stepwise_min": torch.stack([item["stepwise_min"] for item in available]).amin(0),
                "stepwise_max": torch.stack([item["stepwise_max"] for item in available]).amax(0),
                "stepwise_q01": torch.stack([item["stepwise_q01"] for item in available]).amin(0),
                "stepwise_q99": torch.stack([item["stepwise_q99"] for item in available]).amax(0),
            }
            merged_key["global_min"] = merged_key["stepwise_min"].amin(0)
            merged_key["global_max"] = merged_key["stepwise_max"].amax(0)
            merged_key["global_q01"] = merged_key["stepwise_q01"].amin(0)
            merged_key["global_q99"] = merged_key["stepwise_q99"].amax(0)

            stepwise_mean = torch.zeros_like(first["stepwise_mean"])
            stepwise_second = torch.zeros_like(first["stepwise_mean"])
            global_mean = torch.zeros_like(first["global_mean"])
            global_second = torch.zeros_like(first["global_mean"])
            for weight, item in zip(weights, available):
                stepwise_mean = stepwise_mean + item["stepwise_mean"] * weight
                stepwise_second = stepwise_second + (item["stepwise_std"] ** 2 + item["stepwise_mean"] ** 2) * weight
                global_mean = global_mean + item["global_mean"] * weight
                global_second = global_second + (item["global_std"] ** 2 + item["global_mean"] ** 2) * weight
            merged_key["stepwise_mean"] = stepwise_mean
            merged_key["stepwise_std"] = (stepwise_second - stepwise_mean**2).clamp_min(0.0).sqrt()
            merged_key["global_mean"] = global_mean
            merged_key["global_std"] = (global_second - global_mean**2).clamp_min(0.0).sqrt()
            return merged_key

        for meta in processor.shape_meta["state"]:
            merged["state"][meta["key"]] = _merge_key_stats("state", meta["key"])
        for meta in processor.shape_meta["action"]:
            merged["action"][meta["key"]] = _merge_key_stats("action", meta["key"])
        return merged
