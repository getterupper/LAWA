import logging
import os
import sys
import time
import inspect
import json
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lawa.datasets.lerobot.processors.lawa_processor import LAWAProcessor
from lawa.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from lawa.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from lawa_policy.attention_visualization import save_action_attention_visualization

logger = logging.getLogger(__name__)


def _is_none_like(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"", "none", "null"}
    return False


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    raise ValueError(f"Cannot parse bool value: {value}")


def _parse_optional_int(value: Any) -> Optional[int]:
    if _is_none_like(value):
        return None
    return int(value)


def _parse_optional_float(value: Any) -> Optional[float]:
    if _is_none_like(value):
        return None
    return float(value)


def _normalize_mixed_precision(mixed_precision: str) -> str:
    key = str(mixed_precision).strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def _resolve_sim_cfg_name(sim_cfg_path: Optional[str], sim_cfg_name: Optional[str]) -> str:
    configs_root = (PROJECT_ROOT / "configs").resolve()
    if not _is_none_like(sim_cfg_path):
        cfg_path = Path(str(sim_cfg_path)).expanduser().resolve()
        try:
            relative = cfg_path.relative_to(configs_root)
        except ValueError as exc:
            raise ValueError(
                f"`sim_cfg_path` must be under {configs_root}, got: {cfg_path}"
            ) from exc
        return relative.as_posix()

    if _is_none_like(sim_cfg_name):
        return "sim_robocasa.yaml"
    return str(sim_cfg_name)


def _compose_sim_cfg(
    sim_cfg_path: Optional[str],
    sim_cfg_name: Optional[str],
    sim_task: Optional[str],
) -> DictConfig:
    config_name = _resolve_sim_cfg_name(sim_cfg_path=sim_cfg_path, sim_cfg_name=sim_cfg_name)
    configs_root = (PROJECT_ROOT / "configs").resolve()
    overrides = []
    if not _is_none_like(sim_task):
        overrides.append(f"task={str(sim_task)}")

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    with initialize_config_dir(version_base="1.3", config_dir=str(configs_root)):
        cfg = compose(config_name=config_name, overrides=overrides)
    return cfg


def _resolve_dataset_stats_path(dataset_stats_path: Optional[str]) -> Path:
    if _is_none_like(dataset_stats_path):
        raise FileNotFoundError(
            "`dataset_stats_path` is required. "
            "Please pass it from eval entrypoint overrides."
        )
    resolved = Path(str(dataset_stats_path)).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset stats path not found: {resolved}")
    return resolved


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    pil_image = Image.fromarray(image.astype(np.uint8), mode="RGB")
    resized = pil_image.resize(size_wh, resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


class WorldActionRobotWinPolicy:
    def __init__(
        self,
        model_cfg: DictConfig,
        processor_cfg: DictConfig,
        checkpoint_path: Optional[str],
        dataset_stats_path: Path,
        device: str,
        model_dtype: torch.dtype,
        action_horizon: int,
        replan_steps: int,
        num_inference_steps: int,
        sigma_shift: Optional[float],
        seed: Optional[int],
        text_cfg_scale: float,
        negative_prompt: str,
        rand_device: str,
        tiled: bool,
        latent_action_perturbation: str,
        latent_action_noise_std: float,
        timing_enabled: bool,
        num_video_frames: int,
        save_forward_outputs: bool,
        save_attention_maps: bool,
        attention_last_n_layers: int,
        attention_alpha: float,
        attention_colormap: str,
        attention_save_every: int,
        attention_max_maps_per_episode: int,
        save_root: Optional[str],
        task_name: Optional[str],
    ) -> None:
        model_cfg_copy = OmegaConf.create(OmegaConf.to_container(model_cfg, resolve=True))
        model_cfg_copy.load_text_encoder = True

        self.model = instantiate(model_cfg_copy, model_dtype=model_dtype, device=device)
        if checkpoint_path is not None:
            self.model.load_checkpoint(checkpoint_path)
        self.model = self.model.to(device).eval()

        self.processor: LAWAProcessor = instantiate(processor_cfg).eval()
        dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
        self.processor.set_normalizer_from_stats(dataset_stats)

        self.action_horizon = int(action_horizon)
        self.replan_steps = int(max(1, min(replan_steps, action_horizon)))
        self.num_inference_steps = int(num_inference_steps)
        self.sigma_shift = sigma_shift
        self.seed = seed
        self.text_cfg_scale = float(text_cfg_scale)
        self.negative_prompt = str(negative_prompt)
        self.rand_device = str(rand_device)
        self.tiled = bool(tiled)
        self.latent_action_perturbation = (
            str(latent_action_perturbation).strip().lower().replace("-", "_")
        )
        if self.latent_action_perturbation not in {
            "none",
            "baseline",
            "original",
            "gaussian",
            "gaussian_noise",
            "noise",
            "zero",
            "zeros",
            "shuffle",
            "temporal_shuffle",
            "shuffle_t",
        }:
            raise ValueError(
                "Unsupported latent_action_perturbation: "
                f"{latent_action_perturbation!r}."
            )
        self.latent_action_noise_std = float(latent_action_noise_std)
        if (
            not np.isfinite(self.latent_action_noise_std)
            or self.latent_action_noise_std < 0.0
        ):
            raise ValueError("latent_action_noise_std must be finite and non-negative.")
        self.timing_enabled = bool(timing_enabled)
        self._num_video_frames = int(num_video_frames)
        self.save_forward_outputs = bool(save_forward_outputs)
        self.save_attention_maps = bool(save_attention_maps)
        self.attention_last_n_layers = int(attention_last_n_layers)
        self.attention_alpha = float(attention_alpha)
        self.attention_colormap = str(attention_colormap)
        self.attention_save_every = int(attention_save_every)
        self.attention_max_maps_per_episode = int(attention_max_maps_per_episode)
        if self.attention_last_n_layers <= 0:
            raise ValueError("attention_last_n_layers must be positive.")
        if not 0.0 <= self.attention_alpha <= 1.0:
            raise ValueError("attention_alpha must be in [0,1].")
        if self.attention_save_every <= 0:
            raise ValueError("attention_save_every must be positive.")
        if self.attention_max_maps_per_episode < 0:
            raise ValueError("attention_max_maps_per_episode must be >= 0.")
        self.forward_step_count = 0
        save_root_resolved = Path(save_root).expanduser().resolve() if save_root else (PROJECT_ROOT / "outputs")
        if task_name:
            save_root_resolved = save_root_resolved / str(task_name)
        self.save_dir = save_root_resolved / "forward_outputs"
        self.attention_save_dir = save_root_resolved / "attention_maps"
        self._attention_inferences_this_episode = 0
        self._attention_maps_this_episode = 0
        self._forward_gt_frames: Optional[torch.Tensor] = None
        self._forward_gt_action: Optional[np.ndarray] = None
        self._stats_path = dataset_stats_path
        self._action_global_min: Optional[np.ndarray] = None
        self._action_global_max: Optional[np.ndarray] = None
        self._action_global_mean: Optional[np.ndarray] = None
        self._load_action_stats()

        self.pending_actions: deque[np.ndarray] = deque()
        self.episode_count = -1
        self.step_count = 0
        self._episode_started = False
        self._episode_has_predictions = False
        self._timing_rollout = {"infer_s": 0.0, "sim_s": 0.0}

        logger.info(
            "Initialized WorldActionRobotWinPolicy | ckpt=%s | stats=%s | horizon=%d | replan=%d | latent_action_perturbation=%s | latent_action_noise_std=%g | save_forward_outputs=%s | save_attention_maps=%s",
            checkpoint_path,
            dataset_stats_path,
            self.action_horizon,
            self.replan_steps,
            self.latent_action_perturbation,
            self.latent_action_noise_std,
            self.save_forward_outputs,
            self.save_attention_maps,
        )

    def _load_action_stats(self) -> None:
        """Load action global min/max/mean from the configured RoboCasa stats path."""
        try:
            with open(self._stats_path, "r", encoding="utf-8") as f:
                stats = json.load(f)
            action_default = stats["action"]["default"]
            self._action_global_min = np.asarray(action_default["global_min"], dtype=np.float32)
            self._action_global_max = np.asarray(action_default["global_max"], dtype=np.float32)
            self._action_global_mean = np.asarray(action_default["global_mean"], dtype=np.float32)
        except Exception as exc:
            logger.warning("Failed to load action stats from %s: %s", self._stats_path, exc)
            self._action_global_min = None
            self._action_global_max = None
            self._action_global_mean = None

    def _normalize_state(self, state: np.ndarray) -> torch.Tensor:
        state_meta = self.processor.shape_meta["state"]
        state_np = np.asarray(state, dtype=np.float32).reshape(-1)
        total_raw_dim = int(sum(int(meta["raw_shape"]) for meta in state_meta))
        total_shape_dim = int(sum(int(meta["shape"]) for meta in state_meta))

        if state_np.shape[0] == total_raw_dim:
            split_dims = [int(meta["raw_shape"]) for meta in state_meta]
            apply_transform = True
        elif state_np.shape[0] == total_shape_dim:
            split_dims = [int(meta["shape"]) for meta in state_meta]
            apply_transform = False
        else:
            raise ValueError(
                f"State dim mismatch: got {state_np.shape[0]}, "
                f"expected raw={total_raw_dim} or transformed={total_shape_dim}."
            )

        cursor = 0
        state_dict = {}
        for meta, dim in zip(state_meta, split_dims):
            key = meta["key"]
            state_dict[key] = torch.as_tensor(
                state_np[cursor: cursor + dim],
                dtype=torch.float32,
            ).unsqueeze(0)
            cursor += dim

        state_batch = {"state": state_dict}
        if apply_transform:
            state_batch = self.processor.action_state_transform(state_batch)
        state_batch = self.processor.normalizer.forward(state_batch)
        normalized_state = torch.cat(
            [state_batch["state"][meta["key"]] for meta in state_meta],
            dim=-1,
        )
        return normalized_state

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)
        if action.ndim != 3:
            raise ValueError(f"Expected action tensor [B,T,D], got {tuple(action.shape)}")

        action_meta = self.processor.shape_meta["action"]
        action_cpu = action.to(dtype=torch.float32, device="cpu")
        total_action_dim = int(sum(int(meta["shape"]) for meta in action_meta))
        if action_cpu.shape[-1] != total_action_dim:
            raise ValueError(
                f"Action dim mismatch: got {action_cpu.shape[-1]}, expected {total_action_dim}."
            )

        denorm_parts = []
        cursor = 0
        for meta in action_meta:
            key = meta["key"]
            dim = int(meta["shape"])
            part = action_cpu[:, :, cursor: cursor + dim]
            denorm_parts.append(self.processor.normalizer.normalizers["action"][key].backward(part))
            cursor += dim
        denorm = torch.cat(denorm_parts, dim=-1)
        return denorm.numpy()

    def _build_policy_image_tensor(self, observation: Dict[str, Any]) -> torch.Tensor:
        assert "image" in observation, "image not in observation"
        image = np.asarray(observation["image"], dtype=np.uint8)
        if image.ndim != 3:
            raise ValueError(f"Expected open-loop image [H,W,C], got shape={image.shape}")
        image=_resize_rgb(image, (224, 224))

        image_tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0).to(
            device=self.model.device,
            dtype=self.model.torch_dtype,
        )
        image_tensor = image_tensor * (2.0 / 255.0) - 1.0
        return image_tensor

    def _extract_state_vector(self, observation: Dict[str, Any]) -> np.ndarray:
        if "joint_action" in observation and isinstance(observation["joint_action"], dict):
            if "vector" in observation["joint_action"]:
                return np.asarray(observation["joint_action"]["vector"], dtype=np.float32)

        obs_data = observation.get("observation", observation)
        if "joint_action" in obs_data and isinstance(obs_data["joint_action"], dict):
            if "vector" in obs_data["joint_action"]:
                return np.asarray(obs_data["joint_action"]["vector"], dtype=np.float32)

        if "state" in observation:
            return np.asarray(observation["state"], dtype=np.float32)

        raise KeyError("Cannot locate state vector from observation payload.")

    def set_forward_ground_truth(self, gt_video: Optional[np.ndarray] = None) -> None:
        if gt_video is None:
            self._forward_gt_frames = None
            return
        gt_np = np.asarray(gt_video)
        if gt_np.ndim != 4 or gt_np.shape[-1] != 3:
            raise ValueError(f"Expected gt_video [F,H,W,C], got {gt_np.shape}")
        gt_frames = torch.from_numpy(gt_np.copy()).float().permute(0, 3, 1, 2)
        if gt_frames.max().item() > 1.0:
            gt_frames = gt_frames / 255.0
        self._forward_gt_frames = gt_frames

    def set_forward_ground_truth_action(self, gt_action: Optional[np.ndarray] = None) -> None:
        if gt_action is None:
            self._forward_gt_action = None
            return
        gt_np = np.asarray(gt_action, dtype=np.float32)
        if gt_np.ndim != 2:
            raise ValueError(f"Expected gt_action [F,D], got {gt_np.shape}")
        # Open-loop client sends GT in real action space already; keep as-is.
        self._forward_gt_action = gt_np

    @staticmethod
    def _tensor_to_uint8_hwc(image: torch.Tensor) -> np.ndarray:
        image = image.detach().cpu().float()
        if image.ndim == 4 and image.shape[0] == 1:
            image = image[0]
        if image.ndim != 3:
            raise ValueError(f"Expected image [C,H,W], got {tuple(image.shape)}")
        if image.min().item() < 0:
            image = (image + 1.0) / 2.0
        image = image.clamp(0, 1)
        return (image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

    def _resolve_save_dir(self, timestamp: Optional[str] = None) -> Path:
        save_dir = self.save_dir
        if timestamp:
            save_dir = save_dir / timestamp
        save_dir.mkdir(parents=True, exist_ok=True)
        return save_dir

    def _should_capture_attention(self) -> bool:
        if not self.save_attention_maps:
            return False
        inference_index = self._attention_inferences_this_episode
        self._attention_inferences_this_episode += 1
        if (
            self.attention_max_maps_per_episode > 0
            and self._attention_maps_this_episode
            >= self.attention_max_maps_per_episode
        ):
            return False
        return inference_index % self.attention_save_every == 0

    def _save_action_attention(
        self,
        condition_frame: torch.Tensor,
        attention_payload: Dict[str, Any],
        instruction: str,
    ) -> dict[str, str]:
        weights = attention_payload.get("weights")
        grid_size = attention_payload.get("grid_size")
        if weights is None or grid_size is None:
            raise ValueError(
                "Attention payload must contain both `weights` and `grid_size`."
            )
        if isinstance(weights, torch.Tensor):
            weights_np = weights.detach().cpu().float().numpy()
        else:
            weights_np = np.asarray(weights, dtype=np.float32)
        direct_weights = attention_payload.get("direct_weights")
        if isinstance(direct_weights, torch.Tensor):
            direct_weights_np = direct_weights.detach().cpu().float().numpy()
        elif direct_weights is None:
            direct_weights_np = None
        else:
            direct_weights_np = np.asarray(direct_weights, dtype=np.float32)

        # Query contrast must use the direct MoT action-to-video block. Fall
        # back to weights only for older models without direct_weights.
        rendered_weights_np = (
            direct_weights_np if direct_weights_np is not None else weights_np
        )

        observation_rgb = self._tensor_to_uint8_hwc(condition_frame)
        attention_index = self._attention_maps_this_episode
        sample_name = (
            f"episode_{self.episode_count:04d}_step_{self.step_count:06d}_"
            f"attention_{attention_index:06d}"
        )
        output_prefix = self.attention_save_dir / sample_name
        paths = save_action_attention_visualization(
            observation_rgb=observation_rgb,
            action_to_vision_attention=rendered_weights_np,
            grid_size=(int(grid_size[0]), int(grid_size[1])),
            output_prefix=output_prefix,
            alpha=self.attention_alpha,
            colormap=self.attention_colormap,
        )
        self._attention_maps_this_episode += 1
        return paths

    def _save_prediction_grid(
        self,
        condition_frame: torch.Tensor,
        predicted_frames: torch.Tensor,
        save_path: Path,
        ground_truth_frames: Optional[torch.Tensor] = None,
    ) -> None:
        def add_label(panel: np.ndarray, label: str) -> np.ndarray:
            labeled = Image.fromarray(panel.copy())
            draw = ImageDraw.Draw(labeled)
            draw.rectangle([(0, 0), (150, 24)], fill=(0, 0, 0))
            draw.text((6, 5), label, fill=(255, 255, 255))
            return np.asarray(labeled, dtype=np.uint8)

        condition = self._tensor_to_uint8_hwc(condition_frame)
        if ground_truth_frames is None:
            pred_count = int(predicted_frames.shape[0])
            panels = [add_label(condition, "Condition")]
            for idx in range(pred_count):
                pred_panel = self._tensor_to_uint8_hwc(predicted_frames[idx])
                panels.append(add_label(pred_panel, f"Pred {idx:02d}"))
            grid = np.concatenate(panels, axis=1)
        else:
            gt_count = int(ground_truth_frames.shape[0])
            pred_count = int(predicted_frames.shape[0])
            n_steps = max(gt_count, pred_count)
            top_panels = [add_label(condition, "Condition")]
            bottom_panels = [add_label(condition.copy(), "Condition")]
            blank = np.zeros_like(condition)
            for idx in range(n_steps):
                gt_panel = self._tensor_to_uint8_hwc(ground_truth_frames[idx]) if idx < gt_count else blank
                pred_panel = self._tensor_to_uint8_hwc(predicted_frames[idx]) if idx < pred_count else blank
                top_panels.append(add_label(gt_panel, f"GT {idx:02d}"))
                bottom_panels.append(add_label(pred_panel, f"Pred {idx:02d}"))
            grid = np.concatenate([np.concatenate(top_panels, axis=1), np.concatenate(bottom_panels, axis=1)], axis=0)
        Image.fromarray(grid).save(save_path)

    def _save_ground_truth_grid(
        self,
        condition_frame: torch.Tensor,
        ground_truth_frames: torch.Tensor,
        save_path: Path,
    ) -> None:
        def add_label(panel: np.ndarray, label: str) -> np.ndarray:
            labeled = Image.fromarray(panel.copy())
            draw = ImageDraw.Draw(labeled)
            draw.rectangle([(0, 0), (150, 24)], fill=(0, 0, 0))
            draw.text((6, 5), label, fill=(255, 255, 255))
            return np.asarray(labeled, dtype=np.uint8)

        condition = self._tensor_to_uint8_hwc(condition_frame)
        gt_count = int(ground_truth_frames.shape[0])
        panels = [add_label(condition, "Condition")]
        for idx in range(gt_count):
            gt_panel = self._tensor_to_uint8_hwc(ground_truth_frames[idx])
            panels.append(add_label(gt_panel, f"GT {idx:02d}"))
        grid = np.concatenate(panels, axis=1)
        Image.fromarray(grid).save(save_path)

    def _save_action_plot(
        self,
        pred_actions: np.ndarray,
        save_path: Path,
        gt_actions: Optional[np.ndarray] = None,
    ) -> None:
        if pred_actions.ndim != 2:
            raise ValueError(f"Expected pred action shape [chunk, dim], got {pred_actions.shape}")
        action_dim = int(pred_actions.shape[1])
        ncols = int(np.ceil(np.sqrt(action_dim)))
        nrows = int(np.ceil(action_dim / ncols))
        gt_to_plot = None
        if gt_actions is not None:
            if gt_actions.ndim != 2:
                raise ValueError(f"Expected gt action shape [chunk, dim], got {gt_actions.shape}")
            common_len = min(int(pred_actions.shape[0]), int(gt_actions.shape[0]))
            common_dim = min(action_dim, int(gt_actions.shape[1]))
            pred_actions = pred_actions[:common_len, :common_dim]
            gt_to_plot = gt_actions[:common_len, :common_dim]
            action_dim = common_dim
            ncols = int(np.ceil(np.sqrt(action_dim)))
            nrows = int(np.ceil(action_dim / ncols))
        x = np.arange(pred_actions.shape[0])
        fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.2 * nrows), sharex=True)
        axes_flat = np.array(axes).reshape(-1)
        for dim_idx in range(action_dim):
            ax = axes_flat[dim_idx]
            ax.plot(x, pred_actions[:, dim_idx], color="#ff7f0e", linewidth=1.1, label="Pred")
            if gt_to_plot is not None:
                ax.plot(x, gt_to_plot[:, dim_idx], color="#1f77b4", linewidth=1.1, label="GT")
            if self._action_global_min is not None and dim_idx < int(self._action_global_min.shape[0]):
                ax.axhline(
                    float(self._action_global_min[dim_idx]),
                    color="#d62728",
                    linestyle="--",
                    linewidth=0.9,
                    label="Stat Min" if dim_idx == 0 else None,
                )
            if self._action_global_max is not None and dim_idx < int(self._action_global_max.shape[0]):
                ax.axhline(
                    float(self._action_global_max[dim_idx]),
                    color="#2ca02c",
                    linestyle="--",
                    linewidth=0.9,
                    label="Stat Max" if dim_idx == 0 else None,
                )
            if self._action_global_mean is not None and dim_idx < int(self._action_global_mean.shape[0]):
                ax.axhline(
                    float(self._action_global_mean[dim_idx]),
                    color="#9467bd",
                    linestyle=":",
                    linewidth=0.9,
                    label="Stat Mean" if dim_idx == 0 else None,
                )
            ax.set_title(f"axis_{dim_idx:02d}", fontsize=8)
            ax.grid(True, alpha=0.25)
            ax.legend(loc="upper right", fontsize=6)
        for idx in range(action_dim, len(axes_flat)):
            axes_flat[idx].axis("off")
        for ax in axes_flat:
            ax.tick_params(labelsize=7)
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)

    def _save_forward_outputs(
        self,
        condition_frame: torch.Tensor,
        predicted_frames: Optional[torch.Tensor],
        predicted_actions: Union[torch.Tensor, np.ndarray],
        instruction: str,
        num_inference_steps: int,
        timestamp: Optional[str] = None,
    ) -> None:
        if not self.save_forward_outputs:
            return

        forward_save_dir = self._resolve_save_dir(timestamp=timestamp)
        self.forward_step_count += 1
        sample_name = f"forward_{self.forward_step_count:06d}"
        action_path = forward_save_dir / f"{sample_name}_action.npy"
        action_plot_path = forward_save_dir / f"{sample_name}_action_plot.png"
        grid_path = forward_save_dir / f"{sample_name}.png"
        gt_grid_path = forward_save_dir / f"{sample_name}_gt.png"
        meta_path = forward_save_dir / f"{sample_name}.json"

        if predicted_actions.ndim == 2:  # [T, D]
            action_to_save = predicted_actions
        elif predicted_actions.ndim == 3:  # [B, T, D]
            action_to_save = predicted_actions[0]
        else:
            raise ValueError(
                f"Expected predicted action shape [T,D] or [B,T,D], got {tuple(predicted_actions.shape)}"
            )

        if isinstance(action_to_save, torch.Tensor):
            action_np = action_to_save.detach().cpu().float().numpy()
        else:
            action_np = np.asarray(action_to_save, dtype=np.float32)
        np.save(action_path, action_np)
        self._save_action_plot(action_np, action_plot_path, gt_actions=self._forward_gt_action)
        action_l1 = None
        action_l2 = None
        compare_len = 0
        compare_dim = 0
        if self._forward_gt_action is not None:
            compare_len = min(int(action_np.shape[0]), int(self._forward_gt_action.shape[0]))
            compare_dim = min(int(action_np.shape[1]), int(self._forward_gt_action.shape[1]))
            if compare_len > 0 and compare_dim > 0:
                pred_eval = action_np[:compare_len, :compare_dim]
                gt_eval = self._forward_gt_action[:compare_len, :compare_dim]
                diff = pred_eval - gt_eval
                action_l1 = float(np.mean(np.abs(diff)))
                action_l2 = float(np.mean(np.square(diff)))

        if predicted_frames is not None and predicted_frames.ndim == 5:
            frames_for_grid = predicted_frames
            if frames_for_grid.shape[1] == 3:  # [B,C,T,H,W] -> [B,T,C,H,W]
                frames_for_grid = frames_for_grid.permute(0, 2, 1, 3, 4)
            gt_frames = self._forward_gt_frames
            if gt_frames is not None:
                gt_frames = gt_frames.to(dtype=frames_for_grid.dtype)
            self._save_prediction_grid(
                condition_frame,
                frames_for_grid[0],
                grid_path,
                ground_truth_frames=gt_frames,
            )
        elif self._forward_gt_frames is not None:
            self._save_ground_truth_grid(
                condition_frame=condition_frame,
                ground_truth_frames=self._forward_gt_frames,
                save_path=gt_grid_path,
            )

        meta = {
            "sample_name": sample_name,
            "num_inference_steps": int(num_inference_steps),
            "instruction": instruction,
            "action_path": str(action_path),
            "action_plot_path": str(action_plot_path),
            "grid_path": str(grid_path) if grid_path.exists() else None,
            "gt_grid_path": str(gt_grid_path) if gt_grid_path.exists() else None,
            "action_shape": list(action_np.shape),
            "hardcoded_action_stats_path": str(self._stats_path),
            "gt_frame_count": int(self._forward_gt_frames.shape[0]) if self._forward_gt_frames is not None else 0,
            "gt_action_len": int(self._forward_gt_action.shape[0]) if self._forward_gt_action is not None else 0,
            "action_l1": action_l1,
            "action_l2": action_l2,
            "action_compare_len": int(compare_len),
            "action_compare_dim": int(compare_dim),
            "action_metric_space": "denormalized",
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        self._forward_gt_frames = None
        self._forward_gt_action = None

    def _infer_action_chunk(self, observation: Dict[str, Any], instruction: str) -> np.ndarray:
        image_tensor = self._build_policy_image_tensor(observation)
        state_vector = self._extract_state_vector(observation)
        proprio = self._normalize_state(state_vector)
        capture_attention = self._should_capture_attention()

        prompt = DEFAULT_PROMPT.format(task=instruction)
        infer_kwargs = {
            "prompt": prompt,
            "input_image": image_tensor,
            "action_horizon": self.action_horizon,
            "proprio": proprio,
            "negative_prompt": self.negative_prompt,
            "text_cfg_scale": self.text_cfg_scale,
            "num_inference_steps": self.num_inference_steps,
            "sigma_shift": self.sigma_shift,
            "seed": self.seed,
            "rand_device": self.rand_device,
            "tiled": self.tiled,
        }
        infer_parameters = inspect.signature(self.model.infer_action).parameters
        if "num_video_frames" in infer_parameters:
            infer_kwargs["num_video_frames"] = int(self._num_video_frames)
        if "latent_action_perturbation" in infer_parameters:
            infer_kwargs["latent_action_perturbation"] = (
                self.latent_action_perturbation
            )
            infer_kwargs["latent_action_noise_std"] = self.latent_action_noise_std
        elif self.latent_action_perturbation not in {
            "none",
            "baseline",
            "original",
        }:
            raise RuntimeError(
                f"{type(self.model).__name__}.infer_action does not support "
                "latent-action perturbation."
            )
        if capture_attention:
            if "return_action_attention" not in infer_parameters:
                logger.warning(
                    "Attention visualization was requested, but %s.infer_action "
                    "does not support `return_action_attention`; skipping capture.",
                    type(self.model).__name__,
                )
                capture_attention = False
            else:
                infer_kwargs["return_action_attention"] = True
                infer_kwargs["attention_last_n_layers"] = self.attention_last_n_layers
        infer_t0 = 0.0
        if self.timing_enabled: #if True: #
            if self.model.device.type == "cuda":
                torch.cuda.synchronize(self.model.device)
            infer_t0 = time.perf_counter()
        with torch.no_grad():
            pred = self.model.infer_action(**infer_kwargs)
        if self.timing_enabled: #if True: #
            if self.model.device.type == "cuda":
                torch.cuda.synchronize(self.model.device)
            infer_s = time.perf_counter() - infer_t0
            self._timing_rollout["infer_s"] += infer_s
            print(f"[Forward] infer_action: {infer_s * 1000.0:.2f} ms", flush=True)

        action_tensor = pred["action"]  # [T, D]
        denormalized_actions = self._denormalize_action(action_tensor)
        if capture_attention:
            attention_payload = pred.get("action_to_first_frame_attention")
            if attention_payload is None:
                logger.warning(
                    "Model attention capture was enabled but no "
                    "`action_to_first_frame_attention` payload was returned."
                )
            else:
                try:
                    paths = self._save_action_attention(
                        condition_frame=image_tensor[0],
                        attention_payload=attention_payload,
                        instruction=instruction,
                    )
                    logger.info(
                        "Saved action attention visualization: %s",
                        paths["query_contrast_overlay_path"],
                    )
                except Exception as exc:
                    logger.warning("Failed to save action attention visualization: %s", exc)
        predicted_frames = pred.get("video") if isinstance(pred, dict) else None
        if predicted_frames is None and isinstance(pred, dict):
            predicted_frames = pred.get("predicted_frames")
        try:
            self._save_forward_outputs(
                condition_frame=image_tensor[0],
                predicted_frames=predicted_frames,
                predicted_actions=denormalized_actions,
                instruction=instruction,
                num_inference_steps=self.num_inference_steps,
            )
        except Exception as exc:
            logger.warning("Failed to save forward outputs: %s", exc)
        action_chunk = denormalized_actions[0]  # [T, D]
        return action_chunk

    def infer_action_chunk(self, observation: Dict[str, Any], instruction: str) -> np.ndarray:
        return self._infer_action_chunk(observation=observation, instruction=instruction)

    def _fill_action_queue(self, observation: Dict[str, Any], instruction: str) -> None:
        action_chunk = self._infer_action_chunk(observation=observation, instruction=instruction)
        n_exec = min(self.replan_steps, action_chunk.shape[0])
        for i in range(n_exec):
            self.pending_actions.append(np.asarray(action_chunk[i], dtype=np.float32))

    def should_request_observation(self) -> bool:
        return not self.pending_actions

    def step(self, task_env, observation: Optional[Dict[str, Any]]) -> None:
        self.ensure_episode_started()
        if not self.pending_actions:
            if observation is None:
                raise ValueError(
                    "Observation is required when action queue is empty "
                    "(replan step for lawa)."
                )
            instruction = task_env.get_instruction()
            self._fill_action_queue(observation=observation, instruction=instruction)

        if not self.pending_actions:
            logger.warning("No action generated; skip current eval step.")
            return

        action = self.pending_actions.popleft()
        sim_t0 = time.perf_counter() if self.timing_enabled else 0.0
        task_env.take_action(action, action_type="qpos")
        if self.timing_enabled:
            self._timing_rollout["sim_s"] += time.perf_counter() - sim_t0
        self.mark_prediction_step()

    def reset_timing_rollout(self) -> None:
        self._timing_rollout["infer_s"] = 0.0
        self._timing_rollout["sim_s"] = 0.0

    def get_timing_rollout(self) -> Dict[str, float]:
        return {
            "infer_s": float(self._timing_rollout["infer_s"]),
            "sim_s": float(self._timing_rollout["sim_s"]),
        }

    def ensure_episode_started(self) -> None:
        if not self._episode_started:
            self.reset()

    def mark_prediction_step(self) -> None:
        self._episode_has_predictions = True
        self.step_count += 1

    def synchronize_episode_position(self, episode_index: int, step_index: int) -> None:
        """Align server counters with an evaluator-authored request position."""
        episode_index = int(episode_index)
        step_index = int(step_index)
        if episode_index < 0 or step_index < 0:
            raise ValueError(
                f"Episode and step indices must be non-negative, got "
                f"episode={episode_index}, step={step_index}."
            )

        episode_changed = (
            not self._episode_started or self.episode_count != episode_index
        )
        if episode_changed:
            if self._episode_started:
                logger.info(
                    "Synchronizing policy episode: %d -> %d",
                    self.episode_count,
                    episode_index,
                )
            self.pending_actions.clear()
            self.episode_count = episode_index
            self.step_count = step_index
            self._episode_started = True
            self._episode_has_predictions = step_index > 0
            self._attention_inferences_this_episode = 0
            self._attention_maps_this_episode = 0
            self.reset_timing_rollout()
            return

        if self.step_count != step_index:
            logger.warning(
                "Synchronizing policy step in episode %d: %d -> %d",
                episode_index,
                self.step_count,
                step_index,
            )
            self.step_count = step_index
        self._episode_has_predictions = step_index > 0

    def reset(self, episode_index: Optional[int] = None) -> None:
        self.pending_actions.clear()
        if episode_index is not None:
            self.synchronize_episode_position(int(episode_index), 0)
        elif not self._episode_started:
            self.episode_count = 0
            self._episode_started = True
        elif self._episode_has_predictions:
            self.episode_count += 1
        self.step_count = 0
        self._attention_inferences_this_episode = 0
        self._attention_maps_this_episode = 0
        self._episode_has_predictions = False
        self.reset_timing_rollout()


class LAWAServerPolicyAdapter:
    """Expose policy through websocket contract: predict_action(**msg)."""

    def __init__(self, policy: WorldActionRobotWinPolicy) -> None:
        self._policy = policy

    @staticmethod
    def _extract_image(sample: Dict[str, Any]) -> np.ndarray:
        image = sample.get("image")
        if image is None:
            raise ValueError("Missing 'image' in sample")
        if isinstance(image, list):
            if len(image) == 0:
                raise ValueError("Empty image list in sample")
            image = image[0]
        image_np = np.asarray(image, dtype=np.uint8)
        if image_np.ndim != 3:
            raise ValueError(f"Expected image [H,W,C], got shape={image_np.shape}")
        return image_np

    @staticmethod
    def _extract_state(sample: Dict[str, Any]) -> np.ndarray:
        state = sample.get("state")
        if state is None:
            raise ValueError("Missing 'state' in sample")
        state_np = np.asarray(state, dtype=np.float32)
        if state_np.ndim > 1:
            state_np = state_np.reshape(-1, state_np.shape[-1])[-1]
        return state_np

    @staticmethod
    def _extract_gt_video(sample: Dict[str, Any]) -> Optional[np.ndarray]:
        gt_video = sample.get("gt_video")
        if gt_video is None:
            return None
        return np.asarray(gt_video)

    @staticmethod
    def _extract_gt_action(sample: Dict[str, Any]) -> Optional[np.ndarray]:
        gt_action = sample.get("gt_action")
        if gt_action is None:
            return None
        return np.asarray(gt_action, dtype=np.float32)

    def predict_action(self, **msg):
        requested_episode = msg.get("episode_index")
        requested_step = msg.get("step_index")
        if (requested_episode is None) != (requested_step is None):
            raise ValueError(
                "Inference requests must provide both `episode_index` and `step_index`."
            )
        if requested_episode is not None:
            self._policy.synchronize_episode_position(
                int(requested_episode), int(requested_step)
            )
        else:
            self._policy.ensure_episode_started()
        if "examples" in msg:
            examples = msg.get("examples")
            if not isinstance(examples, list) or len(examples) == 0:
                raise ValueError("Request must contain non-empty 'examples' list")
            sample = examples[0]
            instruction = str(sample.get("lang", "")).strip()
            if not instruction:
                raise ValueError("Sample must contain non-empty 'lang' string")
            observation = {
                "image": self._extract_image(sample),
                "joint_action": {"vector": self._extract_state(sample)},
            }
            self._policy.set_forward_ground_truth(self._extract_gt_video(sample))
            self._policy.set_forward_ground_truth_action(self._extract_gt_action(sample))
        else:
            observation = msg.get("observation")
            if not isinstance(observation, dict):
                raise ValueError("Request must contain `examples` or dict `observation`.")
            instruction = str(msg.get("instruction", "")).strip()
            if not instruction:
                raise ValueError("Request must contain non-empty `instruction`.")
            self._policy.set_forward_ground_truth(None)
            self._policy.set_forward_ground_truth_action(None)

        actions = self._policy.infer_action_chunk(observation=observation, instruction=instruction)
        self._policy.mark_prediction_step()
        return {
            "denormalized_actions": np.expand_dims(actions, axis=0),
            "episode_index": int(self._policy.episode_count),
            "step_index": int(self._policy.step_count),
        }

    def reset(self, episode_index: Optional[int] = None) -> dict[str, int]:
        self._policy.reset(episode_index=episode_index)
        return {
            "episode_index": int(self._policy.episode_count),
            "step_index": int(self._policy.step_count),
        }


def encode_obs(observation: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return observation


def get_model(usr_args: Dict[str, Any]):
    sim_cfg_path = usr_args.get("sim_cfg_path")
    sim_cfg_name = usr_args.get("sim_cfg_name")
    sim_task = usr_args.get("sim_task")
    cfg = _compose_sim_cfg(
        sim_cfg_path=sim_cfg_path,
        sim_cfg_name=sim_cfg_name,
        sim_task=sim_task,
    )

    checkpoint_path = usr_args.get("ckpt_setting")
    if not _is_none_like(checkpoint_path):
        checkpoint_path = str(checkpoint_path)
    # if _is_none_like(checkpoint_path):
    #     raise ValueError("`ckpt_setting` is required and must be a valid checkpoint path.")

    device = str(usr_args.get("device") or cfg.EVALUATION.get("device") or "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA is unavailable; fallback device to cpu.")
        device = "cpu"

    mixed_precision = str(usr_args.get("mixed_precision") or cfg.get("mixed_precision", "bf16"))
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)

    dataset_stats_path = _resolve_dataset_stats_path(
        dataset_stats_path=usr_args.get("dataset_stats_path"),
    )

    action_horizon = _parse_optional_int(usr_args.get("action_horizon"))
    if action_horizon is None:
        eval_horizon = _parse_optional_int(cfg.EVALUATION.get("action_horizon"))
        action_horizon = eval_horizon if eval_horizon is not None else int(cfg.data.train.num_frames) - 1
    if action_horizon <= 0:
        raise ValueError(f"`action_horizon` must be positive, got {action_horizon}")

    replan_steps = _parse_optional_int(usr_args.get("replan_steps"))
    if replan_steps is None:
        replan_steps = int(cfg.EVALUATION.get("replan_steps", 8))

    num_inference_steps = _parse_optional_int(usr_args.get("num_inference_steps"))
    if num_inference_steps is None:
        num_inference_steps = int(cfg.EVALUATION.get("num_inference_steps", cfg.eval_num_inference_steps))

    sigma_shift = _parse_optional_float(usr_args.get("sigma_shift"))
    if sigma_shift is None:
        sigma_shift = _parse_optional_float(cfg.EVALUATION.get("sigma_shift"))

    seed = _parse_optional_int(usr_args.get("seed"))
    text_cfg_scale = float(usr_args.get("text_cfg_scale", cfg.EVALUATION.get("text_cfg_scale", 1.0)))
    negative_prompt = str(usr_args.get("negative_prompt", cfg.EVALUATION.get("negative_prompt", "")))
    rand_device = str(usr_args.get("rand_device", cfg.EVALUATION.get("rand_device", "cpu")))
    tiled = _parse_bool(usr_args.get("tiled", cfg.EVALUATION.get("tiled", False)))
    latent_action_perturbation_arg = usr_args.get("latent_action_perturbation")
    latent_action_perturbation = str(
        cfg.EVALUATION.get("latent_action_perturbation", "none")
        if _is_none_like(latent_action_perturbation_arg)
        else latent_action_perturbation_arg
    )
    latent_action_noise_std_arg = usr_args.get("latent_action_noise_std")
    latent_action_noise_std = float(
        cfg.EVALUATION.get("latent_action_noise_std", 1.0)
        if _is_none_like(latent_action_noise_std_arg)
        else latent_action_noise_std_arg
    )
    timing_enabled = _parse_bool(
        usr_args.get("timing_enabled", cfg.EVALUATION.get("timing_enabled", False))
    )
    save_forward_outputs = _parse_bool(usr_args.get("save_forward_outputs", False))
    save_attention_maps = _parse_bool(
        usr_args.get(
            "save_attention_maps",
            cfg.EVALUATION.get("save_attention_maps", False),
        )
    )
    attention_last_n_layers = int(
        usr_args.get(
            "attention_last_n_layers",
            cfg.EVALUATION.get("attention_last_n_layers", 1),
        )
    )
    attention_alpha = float(
        usr_args.get("attention_alpha", cfg.EVALUATION.get("attention_alpha", 0.55))
    )
    attention_colormap = str(
        usr_args.get(
            "attention_colormap",
            cfg.EVALUATION.get("attention_colormap", "turbo"),
        )
    )
    attention_save_every = int(
        usr_args.get(
            "attention_save_every",
            cfg.EVALUATION.get("attention_save_every", 1),
        )
    )
    attention_max_maps_per_episode = int(
        usr_args.get(
            "attention_max_maps_per_episode",
            cfg.EVALUATION.get("attention_max_maps_per_episode", 1),
        )
    )
    save_root = usr_args.get("save_root")
    task_name = usr_args.get("task_name")

    policy = WorldActionRobotWinPolicy(
        model_cfg=cfg.model,
        processor_cfg=cfg.data.train.processor,
        checkpoint_path=checkpoint_path,
        dataset_stats_path=dataset_stats_path,
        device=device,
        model_dtype=model_dtype,
        action_horizon=action_horizon,
        replan_steps=replan_steps,
        num_inference_steps=num_inference_steps,
        sigma_shift=sigma_shift,
        seed=seed,
        text_cfg_scale=text_cfg_scale,
        negative_prompt=negative_prompt,
        rand_device=rand_device,
        tiled=tiled,
        latent_action_perturbation=latent_action_perturbation,
        latent_action_noise_std=latent_action_noise_std,
        timing_enabled=timing_enabled,
        num_video_frames=(int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1,
        save_forward_outputs=save_forward_outputs,
        save_attention_maps=save_attention_maps,
        attention_last_n_layers=attention_last_n_layers,
        attention_alpha=attention_alpha,
        attention_colormap=attention_colormap,
        attention_save_every=attention_save_every,
        attention_max_maps_per_episode=attention_max_maps_per_episode,
        save_root=save_root,
        task_name=task_name,
    )
    return policy


def eval(TASK_ENV, model, observation: Optional[Dict[str, Any]]):
    obs = encode_obs(observation)
    model.step(TASK_ENV, obs)


def reset_model(model):
    model.reset()
