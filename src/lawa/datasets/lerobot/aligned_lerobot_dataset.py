from __future__ import annotations

import traceback
from collections import defaultdict
from typing import Any, Dict, Optional

import numpy as np
import torch
from tqdm import tqdm

from lawa.utils.logging_config import get_logger

from .base_lerobot_dataset import BaseLerobotDataset, MAX_GETITEM_ATTEMPT
from .schema_alignment import (
    align_action_to_union,
    align_state_to_union,
    build_key_dim_pad_mask,
)

logger = get_logger(__name__)


class AlignedLeRobotDataset(BaseLerobotDataset):
    def __init__(
        self,
        *args,
        alignment_profile: str,
        dataset_name: Optional[str] = None,
        dataset_id: Optional[int] = None,
        action_state_transforms: Optional[list[Any]] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.alignment_profile = alignment_profile
        self.dataset_name = dataset_name or str(self.dataset_dirs[0])
        self.dataset_id = -1 if dataset_id is None else int(dataset_id)
        self.action_state_transforms = action_state_transforms

    def _extract_task_prompt(self, lerobot_sample: Dict[str, Any]) -> str:
        task_value = lerobot_sample.get("task")
        if task_value is not None:
            task_text = str(task_value)
            if task_text.strip():
                return task_text

        dataset_index = lerobot_sample.get("dataset_index")
        episode_index = lerobot_sample.get("episode_index")
        if dataset_index is not None and episode_index is not None:
            dataset = self.multi_dataset._datasets[int(dataset_index.item())]
            cur_episode_idx = int(episode_index.item())
            episode_meta = dataset.meta.episodes.get(cur_episode_idx, {})
            for field in ("remarks", "task", "tasks"):
                value = episode_meta.get(field)
                if isinstance(value, str) and value.strip():
                    return value
                if isinstance(value, (list, tuple)):
                    for item in value:
                        text = str(item).strip()
                        if text:
                            return text

        return self.dataset_name

    def _build_dim_pad_dict(self, reference: torch.Tensor) -> Dict[str, torch.Tensor]:
        return build_key_dim_pad_mask(
            profile=self.alignment_profile,
            reference=reference,
        )

    def _align_sample(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        if self.action_state_transforms is not None:
            for transform in self.action_state_transforms:
                sample = transform.forward(sample)
        state_reference = next(iter(sample["state"].values()))
        sample["action"] = align_action_to_union(sample["action"], profile=self.alignment_profile)
        sample["state"] = align_state_to_union(sample["state"], profile=self.alignment_profile)
        sample["action_dim_is_pad_dict"] = self._build_dim_pad_dict(reference=state_reference)
        sample["state_dim_is_pad_dict"] = self._build_dim_pad_dict(reference=state_reference)
        sample["dataset_name"] = self.dataset_name
        sample["dataset_id"] = self.dataset_id
        return sample

    def _build_sample(self, sample_idx: int, lerobot_sample: Dict[str, Any]) -> Dict[str, Any]:
        sample = {
            "idx": sample_idx,
            "task": self._extract_task_prompt(lerobot_sample),
            "action": {},
            "state": {},
            "images": {},
        }
        for meta in self.state_meta:
            sample["state"][meta["key"]] = self._get_state(meta, lerobot_sample)
        for meta in self.action_meta:
            sample["action"][meta["key"]] = self._get_action(meta, lerobot_sample)
        for meta in self.image_meta:
            sample["images"][meta["key"]] = self._get_image(meta, lerobot_sample)

        sample["action_is_pad"] = lerobot_sample[f"{self.action_meta[0]['lerobot_key']}_is_pad"]
        sample["state_is_pad"] = lerobot_sample[f"{self.state_meta[0]['lerobot_key']}_is_pad"]
        sample["image_is_pad"] = lerobot_sample[f"{self.image_meta[0]['lerobot_key']}_is_pad"]
        sample = self._align_sample(sample)
        sample = self._get_additional_data(sample, lerobot_sample)

        for key in lerobot_sample:
            if key not in sample and "observation" not in key and "action" not in key:
                sample[key] = lerobot_sample[key]
        return sample

    def _get_episode_data(self, episode_idx):
        lerobot_sample = self.multi_dataset.get_episode_data(episode_idx)
        lerobot_sample = self._split_lerobot_sample(lerobot_sample)
        sample = {
            "action": {},
            "state": {},
        }
        for meta in self.state_meta:
            state = self._get_state(meta, lerobot_sample)
            sample["state"][meta["key"]] = sliding_window_with_replication(state, self.obs_size).float()
        for meta in self.action_meta:
            action = self._get_action(meta, lerobot_sample)
            action = sliding_window_with_replication(action, self.action_size)
            sample["action"][meta["key"]] = action.float()

        sample = self._align_sample(sample)
        return sample

    def __getitem__(self, idx):
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds {len(self)}.")

        sample_idx = idx
        attempt = 0
        last_exception: Optional[Exception] = None
        while attempt < MAX_GETITEM_ATTEMPT:
            try:
                lerobot_sample = self.multi_dataset[sample_idx]
                lerobot_sample = self._split_lerobot_sample(lerobot_sample)
                break
            except Exception as err:
                attempt += 1
                last_exception = err
                logger.warning(
                    f"Error loading sample {sample_idx} (attempt {attempt}). "
                    "Retrying with a random index. "
                    f"Error: {err}"
                )
                sample_idx = np.random.randint(len(self))
                print(traceback.format_exc())
        else:
            raise RuntimeError(
                f"Failed to load a valid sample after {MAX_GETITEM_ATTEMPT} attempts "
                f"for index {idx}."
            ) from last_exception

        sample = self._build_sample(sample_idx=sample_idx, lerobot_sample=lerobot_sample)
        if self.processor is not None:
            sample = self.processor.preprocess(sample)
        return sample

    def _default_stats_for_key(self, time_dim: int, dim: int) -> Dict[str, torch.Tensor]:
        stepwise_zero = torch.zeros((time_dim, dim), dtype=torch.float32)
        global_zero = torch.zeros((dim,), dtype=torch.float32)
        stepwise_one = torch.ones((time_dim, dim), dtype=torch.float32)
        global_one = torch.ones((dim,), dtype=torch.float32)
        return {
            "stepwise_min": stepwise_zero.clone(),
            "stepwise_max": stepwise_zero.clone(),
            "global_min": global_zero.clone(),
            "global_max": global_zero.clone(),
            "stepwise_q01": stepwise_zero.clone(),
            "stepwise_q99": stepwise_zero.clone(),
            "global_q01": global_zero.clone(),
            "global_q99": global_zero.clone(),
            "stepwise_mean": stepwise_zero.clone(),
            "stepwise_std": stepwise_one.clone(),
            "global_mean": global_zero.clone(),
            "global_std": global_one.clone(),
            "valid_count": torch.tensor(0.0, dtype=torch.float32),
        }

    def get_dataset_stats(self, preprocessor):
        state_min = defaultdict(list)
        state_max = defaultdict(list)
        state_mean = defaultdict(list)
        state_var = defaultdict(list)
        state_q01 = defaultdict(list)
        state_q99 = defaultdict(list)

        action_min = defaultdict(list)
        action_max = defaultdict(list)
        action_mean = defaultdict(list)
        action_var = defaultdict(list)
        action_q01 = defaultdict(list)
        action_q99 = defaultdict(list)

        def _collect(modality: str, meta_list, batch, store):
            value_store_min, value_store_max, value_store_mean, value_store_var, value_store_q01, value_store_q99 = store
            dim_mask_key = f"{modality}_dim_is_pad_dict"
            for meta in meta_list:
                key = meta["key"]
                cur_value: torch.Tensor = batch[modality][key]
                dim_is_pad = batch[dim_mask_key][key].to(dtype=torch.bool, device=cur_value.device)
                if bool(dim_is_pad.all().item()):
                    continue
                if bool(dim_is_pad.any().item()):
                    raise ValueError(
                        f"Partial dim padding within key `{key}` is not supported for stats aggregation."
                    )
                value_store_min[key].append(cur_value.amin(0))
                value_store_max[key].append(cur_value.amax(0))
                value_store_mean[key].append(cur_value.mean(0))
                value_store_var[key].append(cur_value.var(0))
                value_store_q01[key].append(torch.quantile(cur_value, 0.01, dim=0, keepdim=False))
                value_store_q99[key].append(torch.quantile(cur_value, 0.99, dim=0, keepdim=False))

        for episode_idx in tqdm(
            range(self.multi_dataset.num_episodes),
            desc="Iterating aligned dataset to get normalization",
        ):
            batch = self._get_episode_data(episode_idx)
            batch = preprocessor.action_state_transform(batch)
            _collect(
                "state",
                preprocessor.shape_meta["state"],
                batch,
                (state_min, state_max, state_mean, state_var, state_q01, state_q99),
            )
            _collect(
                "action",
                preprocessor.shape_meta["action"],
                batch,
                (action_min, action_max, action_mean, action_var, action_q01, action_q99),
            )

        def _get_mean_std(means, vars_):
            means = torch.stack(means)
            vars_ = torch.stack(vars_)
            stepwise_mean = means.mean(0)
            stepwise_std = (vars_ + (means - stepwise_mean) ** 2).mean(0).sqrt()
            global_mean = means.mean((0, 1))
            global_std = (vars_ + (means - global_mean) ** 2).mean((0, 1)).sqrt()
            return stepwise_mean, stepwise_std, global_mean, global_std

        stats = {
            "state": defaultdict(dict),
            "action": defaultdict(dict),
            "num_episodes": self.multi_dataset.num_episodes,
            "num_transition": self.multi_dataset.num_frames,
        }

        for meta in preprocessor.shape_meta["state"]:
            key = meta["key"]
            if not state_min[key]:
                stats["state"][key] = self._default_stats_for_key(self.obs_size, meta["shape"])
                continue
            stats["state"][key]["stepwise_min"] = torch.stack(state_min[key]).amin(0)
            stats["state"][key]["stepwise_max"] = torch.stack(state_max[key]).amax(0)
            stats["state"][key]["global_min"] = stats["state"][key]["stepwise_min"].amin(0)
            stats["state"][key]["global_max"] = stats["state"][key]["stepwise_max"].amax(0)
            stats["state"][key]["stepwise_q01"] = torch.stack(state_q01[key]).amin(0)
            stats["state"][key]["stepwise_q99"] = torch.stack(state_q99[key]).amax(0)
            stats["state"][key]["global_q01"] = stats["state"][key]["stepwise_q01"].amin(0)
            stats["state"][key]["global_q99"] = stats["state"][key]["stepwise_q99"].amax(0)
            (
                stats["state"][key]["stepwise_mean"],
                stats["state"][key]["stepwise_std"],
                stats["state"][key]["global_mean"],
                stats["state"][key]["global_std"],
            ) = _get_mean_std(state_mean[key], state_var[key])
            stats["state"][key]["valid_count"] = torch.tensor(
                float(self.multi_dataset.num_frames),
                dtype=torch.float32,
            )

        for meta in preprocessor.shape_meta["action"]:
            key = meta["key"]
            if not action_min[key]:
                stats["action"][key] = self._default_stats_for_key(self.action_size, meta["shape"])
                continue
            stats["action"][key]["stepwise_min"] = torch.stack(action_min[key]).amin(0)
            stats["action"][key]["stepwise_max"] = torch.stack(action_max[key]).amax(0)
            stats["action"][key]["global_min"] = stats["action"][key]["stepwise_min"].amin(0)
            stats["action"][key]["global_max"] = stats["action"][key]["stepwise_max"].amax(0)
            stats["action"][key]["stepwise_q01"] = torch.stack(action_q01[key]).amin(0)
            stats["action"][key]["stepwise_q99"] = torch.stack(action_q99[key]).amax(0)
            stats["action"][key]["global_q01"] = stats["action"][key]["stepwise_q01"].amin(0)
            stats["action"][key]["global_q99"] = stats["action"][key]["stepwise_q99"].amax(0)
            (
                stats["action"][key]["stepwise_mean"],
                stats["action"][key]["stepwise_std"],
                stats["action"][key]["global_mean"],
                stats["action"][key]["global_std"],
            ) = _get_mean_std(action_mean[key], action_var[key])
            stats["action"][key]["valid_count"] = torch.tensor(
                float(self.multi_dataset.num_frames),
                dtype=torch.float32,
            )

        return stats


from .base_lerobot_dataset import sliding_window_with_replication
