import torch
import numpy as np
import json
from pathlib import Path
from typing import List, Literal, Dict, Optional, Any, DefaultDict
from tqdm import tqdm
from .lerobot.lerobot_dataset import LeRobotDatasetMetadata, MultiLeRobotDataset

from concurrent.futures import ThreadPoolExecutor, as_completed
import traceback
from lawa.utils.logging_config import get_logger
from .processors.base_processor import BaseProcessor

logger = get_logger(__name__)

MAX_GETITEM_ATTEMPT = 5

class BaseLerobotDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dirs: List[str],

        # shapes
        shape_meta: Dict[str, Any],
        action_size: int = 1, 
        past_action_size: int = 0, # Excludes the current frame
        obs_size: int = 1, # should be 
        past_obs_size: int = 0,

        # train vs val
        val_set_proportion: float = 0.05, 
        is_training_set: bool = False,
        seed: int = 42,
        enable_fewshot: bool = False,
        fewshot_ratio: Optional[float] = None,
        fewshot_seed: int = 42,

        # sampling
        global_sample_stride: int = 1,
        task_prompt_field: str = "task",
    ):
        assert len(dataset_dirs) > 0, "At least one dataset directory is required"
        assert past_action_size == 0
        assert past_obs_size == 0
        assert action_size == obs_size - 1, "In this dataset, action_size should be obs_size - 1"
        
        self.dataset_dirs = dataset_dirs
        self.shape_meta = shape_meta
        self.action_size = action_size
        self.past_action_size = past_action_size
        self.obs_size = obs_size
        self.processor = None  # Will be set externally
        metas = []
        for ds_dir in dataset_dirs:
            ds_root = Path(ds_dir)
            repo_id = ds_dir
            meta = LeRobotDatasetMetadata(repo_id=repo_id, root=ds_root)
            metas.append(meta)

        fps_list = [m.fps for m in metas]
        assert len(set(fps_list)) == 1, f"All dataset_dirs must have the same fps, got {fps_list}"
        fps = fps_list[0]
        
        self.global_sample_stride = global_sample_stride
        self.task_prompt_field = task_prompt_field

        self.val_set_proportion = val_set_proportion
        self.is_training_set = is_training_set
        self.enable_fewshot = bool(enable_fewshot)
        if self.enable_fewshot:
            if fewshot_ratio is None or not (0.0 < fewshot_ratio <= 1.0):
                raise ValueError(f"fewshot_ratio must be in (0, 1] when enable_fewshot=True, got {fewshot_ratio}")
            self.fewshot_ratio = float(fewshot_ratio)
        else:
            self.fewshot_ratio = 1.0
        self.fewshot_seed = int(fewshot_seed)

        self.image_meta = shape_meta["images"]
        self.state_meta = shape_meta["state"]
        self.action_meta = shape_meta["action"]

        self._apply_modality_mapping_from_meta(dataset_dirs)

        delta_timestamps = {}
        for meta in self.image_meta:
            key = meta["key"]
            meta["lerobot_key"] = f"observation.images.{key}" if key != "default" else "observation.images"
            delta_timestamps[meta["lerobot_key"]] = [
                (t * global_sample_stride) / fps for t in range(-past_obs_size, -past_obs_size + obs_size)
            ]
        
        for meta in self.state_meta:
            key = meta["key"]
            if "source_lerobot_key" in meta:
                meta["lerobot_key"] = meta["source_lerobot_key"]
            else:
                meta["lerobot_key"] = f"observation.state.{key}" if key != "default" else "observation.state"
            delta_timestamps[meta["lerobot_key"]] = [
                (t * global_sample_stride) / fps for t in range(-past_obs_size, -past_obs_size + obs_size)
            ]
        
        for meta in self.action_meta:
            key = meta["key"]
            if "source_lerobot_key" in meta:
                meta["lerobot_key"] = meta["source_lerobot_key"]
            else:
                meta["lerobot_key"] = f"action.{key}" if key != "default" else "action"
            delta_timestamps[meta["lerobot_key"]] = [(t * global_sample_stride) / fps for t in range(-past_action_size, -past_action_size + action_size)]

        def _apply_fewshot_subset(selected_episodes: list[int]) -> list[int]:
            if not (self.is_training_set and self.enable_fewshot and self.fewshot_ratio < 1.0):
                return selected_episodes
            fewshot_rng = np.random.default_rng(self.fewshot_seed)
            fewshot_rng.shuffle(selected_episodes)
            num_keep = max(1, int(len(selected_episodes) * self.fewshot_ratio))
            return selected_episodes[:num_keep]

        episodes = {}
        if val_set_proportion < 1e-6:
            for meta in metas:
                selected_episodes = list(range(meta.total_episodes))
                selected_episodes = _apply_fewshot_subset(selected_episodes)
                episodes.update({meta.repo_id: selected_episodes})
        else:
            for meta in metas:
                split_idx = int(meta.total_episodes * (1 - val_set_proportion))
                # random shuffle episode indices before splitting
                episode_indices = list(range(meta.total_episodes))
                rng = np.random.default_rng(seed)
                rng.shuffle(episode_indices)
                if self.is_training_set:
                    selected_episodes = [episode_indices[i] for i in range(split_idx)]
                    selected_episodes = _apply_fewshot_subset(selected_episodes)
                    episodes.update({meta.repo_id: selected_episodes})
                else:
                    episodes.update({meta.repo_id: [episode_indices[i] for i in range(split_idx, meta.total_episodes)]})

        self.multi_dataset = MultiLeRobotDataset(
            dataset_dirs=self.dataset_dirs,
            episodes=episodes,
            delta_timestamps=delta_timestamps,
        )
        
        # HACK: lerobot 3.0 will fix this
        episode_data_index = []
        end_index = 0
        for dataset in self.multi_dataset._datasets:
            multi_episode_data_index = {
                "from": dataset.episode_data_index["from"] + end_index,
                "to": dataset.episode_data_index["to"] + end_index,
            }
            episode_data_index.append(multi_episode_data_index)
            end_index = multi_episode_data_index["to"][-1]

        self.episode_data_index = {
            "from": torch.cat([dataset["from"] for dataset in episode_data_index]),
            "to": torch.cat([dataset["to"] for dataset in episode_data_index]),
        }

    @staticmethod
    def _strip_prefixed_key(key: str, modality: str) -> str:
        prefix = f"{modality}."
        if key.startswith(prefix):
            return key[len(prefix):]
        if "." in key:
            raise ValueError(
                f"Invalid key '{key}' for modality '{modality}'. "
                f"Expected prefix '{prefix}' or a bare key."
            )
        return key

    @staticmethod
    def _load_modality_meta(dataset_dir: str) -> Dict[str, Any]:
        modality_path = Path(dataset_dir) / "meta" / "modality.json"
        if not modality_path.exists():
            raise FileNotFoundError(f"Missing modality metadata file: {modality_path}")
        with modality_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _apply_modality_mapping_from_meta(self, dataset_dirs: List[str]) -> None:
        modality_metas = [self._load_modality_meta(ds_dir) for ds_dir in dataset_dirs]

        for modality, metas in [("state", self.state_meta), ("action", self.action_meta)]:
            for meta in metas:
                key = meta["key"]
                short_key = self._strip_prefixed_key(key, modality)
                if short_key == "default":
                    # "default" uses the original flattened tensor without slicing.
                    continue
                source_lerobot_key = None
                slice_start = None
                slice_end = None
                for modality_meta in modality_metas:
                    if modality not in modality_meta:
                        raise KeyError(
                            f"'{modality}' section missing in modality metadata. "
                            "Expected keys like state/action/video."
                        )
                    if short_key not in modality_meta[modality]:
                        raise KeyError(
                            f"Missing key '{short_key}' in modality metadata section '{modality}'."
                        )
                    entry = modality_meta[modality][short_key]
                    for required_field in ["original_key", "start", "end"]:
                        if required_field not in entry:
                            raise KeyError(
                                f"Missing field '{required_field}' for '{modality}.{short_key}' in modality metadata."
                            )
                    cur_source = entry["original_key"]
                    cur_start = int(entry["start"])
                    cur_end = int(entry["end"])

                    if source_lerobot_key is None:
                        source_lerobot_key = cur_source
                        slice_start = cur_start
                        slice_end = cur_end
                    else:
                        assert source_lerobot_key == cur_source, (
                            f"Inconsistent original_key for '{modality}.{short_key}': "
                            f"{source_lerobot_key} vs {cur_source}"
                        )
                        assert slice_start == cur_start and slice_end == cur_end, (
                            f"Inconsistent slice range for '{modality}.{short_key}': "
                            f"[{slice_start}, {slice_end}) vs [{cur_start}, {cur_end})"
                        )

                assert source_lerobot_key is not None and slice_start is not None and slice_end is not None
                assert slice_end > slice_start, f"Invalid slice range [{slice_start}, {slice_end}) for '{key}'."
                expected_dim = slice_end - slice_start
                assert expected_dim == meta["raw_shape"], (
                    f"meta raw_shape mismatch for '{key}': expected {expected_dim}, got {meta['raw_shape']}"
                )
                assert expected_dim == meta["shape"], (
                    f"meta shape mismatch for '{key}': expected {expected_dim}, got {meta['shape']}"
                )

                meta["source_lerobot_key"] = source_lerobot_key
                meta["slice_start"] = slice_start
                meta["slice_end"] = slice_end

    def _get_action(self, meta, lerobot_sample) -> torch.Tensor:
        key, lerobot_key, raw_shape = meta["key"], meta["lerobot_key"], meta["raw_shape"]
        action: torch.Tensor = lerobot_sample[lerobot_key] # [T, action_dim]
        if action.ndim == 1: # for shape of 1, like gripper
            action = action.unsqueeze(-1)
        if "slice_start" in meta and "slice_end" in meta:
            action = action[..., meta["slice_start"]: meta["slice_end"]]
        assert action.shape[-1] == raw_shape, f"Action '{key}' shape {action.shape[-1]} mismatch with meta {raw_shape}."
        return action

    def _get_state(self, meta, lerobot_sample) -> torch.Tensor:
        key, lerobot_key, raw_shape = meta["key"], meta["lerobot_key"], meta["raw_shape"]
        state: torch.Tensor = lerobot_sample[lerobot_key]
        if state.ndim == 1: # for shape of 1, like gripper
            state = state.unsqueeze(-1)
        if "slice_start" in meta and "slice_end" in meta:
            state = state[..., meta["slice_start"]: meta["slice_end"]]
        # state = state[..., :-1, :]  # use state_{t} as observation_t
        assert state.shape[-1] == raw_shape, f"State '{key}' shape {state.shape[-1]} mismatch with meta {raw_shape}."
        return state
    
    def _get_image(self, meta, lerobot_sample) -> torch.Tensor:
        key, lerobot_key, raw_shape = meta["key"], meta["lerobot_key"], meta["raw_shape"]
        image: torch.Tensor = lerobot_sample[lerobot_key]
        if image.ndim == 3: # time dim will lost when obs_size is 1
            image = image.unsqueeze(0)        
        image = (image * 255).to(torch.uint8) # (1, 3, H, W)
        # For config simplication
        # assert image.shape[1:] == raw_shape, f"Image '{key}' shape {image.shape[1:]} mismatch with {raw_shape}."
        return image
    
    def _split_lerobot_sample(self, lerobot_sample) -> Dict[str, Any]:
        return lerobot_sample
    
    def _get_episode_data(self, episode_idx):
        lerobot_sample = self.multi_dataset.get_episode_data(episode_idx)
        lerobot_sample = self._split_lerobot_sample(lerobot_sample)
        state, action = {}, {}
        for meta in self.state_meta:
            s = self._get_state(meta, lerobot_sample)
            state[meta["key"]] = sliding_window_with_replication(s, self.obs_size).float()
        for meta in self.action_meta:
            a = self._get_action(meta, lerobot_sample)
            a = sliding_window_with_replication(a, self.action_size)
            action[meta["key"]] = a.float()
        return {"action": action, "state": state}

    def _set_return_images(self, flag: bool):
        self.return_images = flag
        self.multi_dataset.set_during_training(flag)

    def __len__(self):
        return self.multi_dataset.num_frames

    def _get_additional_data(self, sample, lerobot_sample):
        return sample

    def __getitem__(self, idx):
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds {len(self)}.")

        # Retry with random indices until we successfully load a frame.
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

        if self.task_prompt_field == "task":
            task_prompt = lerobot_sample["task"]
        else:
            if "dataset_index" not in lerobot_sample:
                raise KeyError(
                    "Missing `dataset_index` in lerobot sample. "
                    "Cannot map sample to the correct dataset metadata."
                )
            if "episode_index" not in lerobot_sample:
                raise KeyError(
                    "Missing `episode_index` in lerobot sample. "
                    "Cannot read episode-level prompt fields."
                )
            dataset_index = int(lerobot_sample["dataset_index"].item())
            episode_index = int(lerobot_sample["episode_index"].item())
            dataset = self.multi_dataset._datasets[dataset_index]
            if episode_index not in dataset.meta.episodes:
                raise KeyError(
                    f"Episode index {episode_index} not found in dataset meta.episodes "
                    f"for dataset index {dataset_index}."
                )
            episode_meta = dataset.meta.episodes[episode_index]
            if self.task_prompt_field not in episode_meta:
                raise KeyError(
                    f"Field `{self.task_prompt_field}` not found in "
                    f"meta.episodes[{episode_index}]. Available keys: {list(episode_meta.keys())}"
                )
            task_prompt = str(episode_meta[self.task_prompt_field])

        # Get data from lerobot, organized in nested dict
        sample = {
            "idx": sample_idx,
            "task": task_prompt,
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

        sample = self._get_additional_data(sample, lerobot_sample)

        for key in lerobot_sample:
            if key not in sample and "observation" not in key and "action" not in key:
                sample[key] = lerobot_sample[key]

        # Preprocess the sample using the processor
        # for quick data loading
        if self.processor is not None:
            sample = self.processor.preprocess(sample)

        return sample

    def set_processor(self, processor: BaseProcessor):
        """Set processor instance from external initialization."""
        self.processor = processor
        if self.is_training_set:
            self.processor.train()
        else:
            self.processor.eval()
        return self

    def get_dataset_stats(self, preprocessor: BaseProcessor):
        state_min = DefaultDict(list)
        state_max = DefaultDict(list)
        state_mean = DefaultDict(list)
        state_var = DefaultDict(list)
        state_q01 = DefaultDict(list)
        state_q99 = DefaultDict(list)

        action_min = DefaultDict(list)
        action_max = DefaultDict(list)
        action_mean = DefaultDict(list)
        action_var = DefaultDict(list)
        action_q01 = DefaultDict(list)
        action_q99 = DefaultDict(list)

        episodes_num = self.multi_dataset.num_episodes
        
        def process_episode(episode_idx):
            batch = self._get_episode_data(episode_idx) 
            batch = preprocessor.action_state_transform(batch)
            return batch
        
        multi_thread = True
        if not multi_thread:
            for episode_idx in tqdm(range(episodes_num), desc="Iterating dataset to get normalization"):
                batch = process_episode(episode_idx)
                for meta in self.state_meta:
                    key = meta["key"]
                    cur_state: torch.Tensor = batch["state"][key] # (B, T, dim)
                    state_min[key].append(cur_state.amin(0))
                    state_max[key].append(cur_state.amax(0))
                    state_mean[key].append(cur_state.mean(0))
                    state_var[key].append(cur_state.var(0))
                    state_q01[key].append(torch.quantile(cur_state, 0.01, dim=0, keepdim=False))
                    state_q99[key].append(torch.quantile(cur_state, 0.99, dim=0, keepdim=False))
                for meta in self.action_meta:
                    key = meta["key"]
                    cur_action: torch.Tensor = batch["action"][key] # (B, T, dim)
                    action_min[key].append(cur_action.amin(0))
                    action_max[key].append(cur_action.amax(0))
                    action_mean[key].append(cur_action.mean(0))
                    action_var[key].append(cur_action.var(0))
                    action_q01[key].append(torch.quantile(cur_action, 0.01, dim=0, keepdim=False))
                    action_q99[key].append(torch.quantile(cur_action, 0.99, dim=0, keepdim=False))
        
        else:
            with ThreadPoolExecutor() as executor:
                futures = [executor.submit(process_episode, num) for num in range(episodes_num)]
                
                for future in tqdm(as_completed(futures), total=episodes_num, desc="Iterating dataset to get normalization"):
                    try:
                        batch = future.result()
                        for meta in self.state_meta:
                            key = meta["key"]
                            cur_state: torch.Tensor = batch["state"][key] # (B, T, dim)
                            state_min[key].append(cur_state.amin(0))
                            state_max[key].append(cur_state.amax(0))
                            state_mean[key].append(cur_state.mean(0))
                            state_var[key].append(cur_state.var(0))
                            state_q01[key].append(torch.quantile(cur_state, 0.01, dim=0, keepdim=False))
                            state_q99[key].append(torch.quantile(cur_state, 0.99, dim=0, keepdim=False))

                        for meta in self.action_meta:
                            key = meta["key"]
                            cur_action: torch.Tensor = batch["action"][key] # (B, T, dim)
                            action_min[key].append(cur_action.amin(0))
                            action_max[key].append(cur_action.amax(0))
                            action_mean[key].append(cur_action.mean(0))
                            action_var[key].append(cur_action.var(0))
                            action_q01[key].append(torch.quantile(cur_action, 0.01, dim=0, keepdim=False))
                            action_q99[key].append(torch.quantile(cur_action, 0.99, dim=0, keepdim=False))

                    except Exception as e:
                        logger.error(f"Error processing episode: {e}")
                        print(traceback.format_exc())
                        raise e

        # assume that each minibatch has equal number of samples
        def get_mean_std(means, vars):
            means = torch.stack(means)
            vars = torch.stack(vars)
            stepwise_mean = means.mean(0)
            stepwise_std = (vars + (means - stepwise_mean) ** 2).mean(0).sqrt()
            global_mean = means.mean((0, 1))
            global_std = (vars + (means - global_mean) ** 2).mean((0, 1)).sqrt()
            return stepwise_mean, stepwise_std, global_mean, global_std

        stats = {"state": DefaultDict(dict), "action": DefaultDict(dict), "num_episodes": episodes_num, "num_transition": self.multi_dataset.num_frames}
        for meta in self.state_meta:
            key = meta["key"]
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
            ) = get_mean_std(state_mean[key], state_var[key])

        for meta in self.action_meta:
            key = meta["key"]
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
            ) = get_mean_std(action_mean[key], action_var[key])

        return stats


def sliding_window_with_replication(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Construct a sliding-window tensor from the input tensor x (shape: [N, D]).
    The output shape is [N, window_size, D].
    
    For each starting index i:
        out[i, j, :] =
            x[i + j, :]      if i + j < N
            x[-1, :]         otherwise (replicate the last row when out of bounds)
    
    Args:
        x (torch.Tensor): Input tensor of shape [N, D]
        window_size (int): Size of the sliding window
    
    Returns:
        torch.Tensor: Tensor of shape [N, window_size, D]
    """
    assert x.dim() == 2
    assert window_size > 0
    
    N, D = x.shape
    
    # shape [N, window_size]
    # indices[i, j] = i + j
    i_indices = torch.arange(N).unsqueeze(1)            # [N, 1]
    j_indices = torch.arange(window_size).unsqueeze(0)  # [1, window_size]
    indices = i_indices + j_indices                     # [N, window_size]

    # N-1
    # torch.clamp  [0, N-1]
    clamped_indices = torch.clamp(indices, min=0, max=N - 1)

    # clamped_indices [N, window_size]，x [N, D]
    # out[i, j, :] = x[clamped_indices[i, j], :]
    out = x[clamped_indices]  # [N, window_size, D]

    return out


if __name__ == "__main__":
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from lawa.utils import misc
    from .utils.normalizer import load_dataset_stats_from_json, save_dataset_stats_to_json
    import sys

    try:
        use_processor = sys.argv[1] == '1'
    except:
        use_processor = False   

    # print(use_processor);exit(0)

    num_samples = 3
    project_root = Path(__file__).resolve().parents[4]
    # config_path = project_root / "configs" / "data" / "robocasa_aug_joint.yaml"
    # config_path = project_root / "configs" / "data" / "robocasa_aug_joint_eef.yaml"
    # config_path = project_root / "configs" / "data" / "robocasa_aug_joint_debug.yaml"
    config_path = project_root / "configs" / "data" / "egodex_eef.yaml"
    cfg = OmegaConf.load(config_path)

    train_cfg = cfg.train
    dataset = BaseLerobotDataset(
        dataset_dirs=list(train_cfg.dataset_dirs),
        shape_meta=OmegaConf.to_container(train_cfg.shape_meta, resolve=True),
        obs_size=int(train_cfg.num_frames),
        action_size=int(train_cfg.num_frames) - 1,
        val_set_proportion=float(train_cfg.val_set_proportion),
        is_training_set=bool(train_cfg.is_training_set),
        global_sample_stride=int(train_cfg.global_sample_stride),
        task_prompt_field=train_cfg.get("task_prompt_field", "task"),
    )

    if use_processor:
        processor_cfg = OmegaConf.create(OmegaConf.to_container(train_cfg.processor, resolve=False))
        processor_cfg.shape_meta = OmegaConf.to_container(train_cfg.shape_meta, resolve=True)
        processor_cfg.num_obs_steps = int(train_cfg.num_frames)
        processor = instantiate(processor_cfg)

        pretrained_norm_stats = train_cfg.get("pretrained_norm_stats")
        # pretrained_norm_stats = 'runs/test_casa_eef_dataset_stats.json'
        if pretrained_norm_stats is not None:
            # assert False
            stats_path = Path(pretrained_norm_stats)
            if not stats_path.is_absolute():
                stats_path = (project_root / stats_path).resolve()
            dataset_stats = load_dataset_stats_from_json(str(stats_path))
            print(f"loaded dataset stats from {stats_path}")
        else:
            print("pretrained_norm_stats is null, calculating dataset stats...")
            dataset_stats = dataset.get_dataset_stats(processor)

        stats_save_path = Path(misc.get_work_dir()) / "test_casa_eef_dataset_stats.json"
        stats_save_path.parent.mkdir(parents=True, exist_ok=True)
        save_dataset_stats_to_json(dataset_stats, str(stats_save_path))
        print(f"saved dataset stats to {stats_save_path}")

        processor.set_normalizer_from_stats(dataset_stats)
        dataset.set_processor(processor)

    assert len(dataset) > 0, "Dataset is empty."
    load_count = min(num_samples, len(dataset))
    print(f"dataset len={len(dataset)}, loading {load_count} samples...")

    def _concat_modalities(modality_dict: Dict[str, torch.Tensor], modality_meta: List[Dict[str, Any]]) -> torch.Tensor:
        # Keep config order so concatenated layout is deterministic.
        return torch.cat([modality_dict[m["key"]] for m in modality_meta], dim=-1)

    def _tensor_stats_str(tensor: torch.Tensor) -> str:
        tensor = tensor.detach()
        if tensor.numel() == 0:
            return "empty"
        values = tensor.float()
        return (
            f"min={values.min().item():.6f}, "
            f"max={values.max().item():.6f}, "
            f"mean={values.mean().item():.6f}, "
            f"std={values.std(unbiased=False).item():.6f}"
        )

    indices = np.linspace(0, len(dataset) - 1, num=load_count, dtype=int)
    for idx in indices:
        idx=int(idx)
        sample = dataset[idx]
        if use_processor:
            assert "action" in sample and "proprio" in sample and "pixel_values" in sample
            print(
                f"idx={idx}, task={sample.get('task', 'N/A')}, "
                f"coarse_task={sample.get('coarse_task', 'N/A')}, "
                f"instruction={sample.get('instruction', 'N/A')}, "
                f"action_shape={tuple(sample['action'].shape)}, "
                f"action_stats=({_tensor_stats_str(sample['action'])}), "
                f"proprio_shape={tuple(sample['proprio'].shape)}, "
                f"proprio_stats=({_tensor_stats_str(sample['proprio'])}), "
                f"pixel_values_shape={tuple(sample['pixel_values'].shape)}")
        else:
            for key, modality_meta in [('action', dataset.action_meta), ('state', dataset.state_meta)]:
                sample[key] = _concat_modalities(sample[key], modality_meta)

            assert "action" in sample and "state" in sample and "images" in sample
            first_image_key = next(iter(sample["images"]))
            print(
                f"idx={idx}, task={sample['task']}, "
                f"coarse_task={sample.get('coarse_task', 'N/A')}, "
                f"action_shape={tuple(sample['action'].shape)}, "
                f"action_stats=({_tensor_stats_str(sample['action'])}), "
                f"state_shape={tuple(sample['state'].shape)}, "
                f"state_stats=({_tensor_stats_str(sample['state'])}), "
                f"image_shape={tuple(sample['images'][first_image_key].shape)}"
            )
