import json
import inspect
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import hydra
import numpy as np
import torch
from accelerate import PartialState
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from tqdm import tqdm

# try:
#     import rootutils

#     rootutils.setup_root(__file__, indicator=".python-version", pythonpath=True)
# except ModuleNotFoundError:
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
libero_eval_dir = project_root / "experiments" / "libero"
if str(libero_eval_dir) not in sys.path:
    sys.path.insert(0, str(libero_eval_dir))

from experiments.libero_plus.bootstrap import setup_libero_plus
from experiments.libero_plus.attention_visualization import (
    save_action_attention_visualization,
)

setup_libero_plus()

from experiments.libero.libero_utils import (
    LIBERO_ENV_RESOLUTION,
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    invert_gripper_action,
    quat2axisangle,
    save_prediction_video,
    save_rollout_video,
)
from lawa.datasets.lerobot.processors.lawa_processor import LAWAProcessor
from lawa.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from lawa.utils.pytorch_utils import set_global_seed
from lawa.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from libero.libero import benchmark
from action_ensembler import ActionEnsembler

OmegaConf.register_new_resolver("eval", eval)
OmegaConf.register_new_resolver("max", lambda x: max(x))
OmegaConf.register_new_resolver("split", lambda s, idx: s.split("/")[int(idx)])

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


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


def _resolve_eval_device(cfg: DictConfig) -> str:
    eval_device = cfg.EVALUATION.get("device")
    if eval_device is not None:
        return str(eval_device)
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_dataset_stats_path(cfg: DictConfig) -> Path:
    explicit = cfg.EVALUATION.get("dataset_stats_path")
    candidates: list[Path] = []

    if explicit is not None:
        candidates.append(Path(os.path.expanduser(os.path.expandvars(str(explicit)))))

    ckpt = Path(os.path.expanduser(os.path.expandvars(str(cfg.ckpt))))
    for parent in list(ckpt.parents)[:4]:
        candidates.append(parent / "dataset_stats.json")

    seen = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.exists():
            return resolved

    msg = (
        "Failed to locate dataset_stats.json. Tried explicit "
        "EVALUATION.dataset_stats_path and checkpoint parent directories. "
        "Please pass EVALUATION.dataset_stats_path=/path/to/dataset_stats.json."
    )
    raise FileNotFoundError(msg)


def _load_model_checkpoint(model: torch.nn.Module, ckpt: str) -> None:
    model.load_checkpoint(ckpt)
    logging.info("Loaded checkpoint via model.load_checkpoint: %s", ckpt)
    return

    # deprecated legacy checkpoint loading
    payload = torch.load(ckpt, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Legacy checkpoint payload must be dict, got: {type(payload)}")

    if "mot" in payload and hasattr(model, "mot"):
        missing, unexpected = model.mot.load_state_dict(payload["mot"], strict=False)
        logging.warning(
            "Loaded fallback `mot` state_dict with strict=False. Missing=%d Unexpected=%d",
            len(missing),
            len(unexpected),
        )
        return

    state_dict = None
    for key in ("model_state_dict", "state_dict", "model"):
        value = payload.get(key)
        if isinstance(value, dict):
            state_dict = value
            break
    if state_dict is None and all(torch.is_tensor(v) for v in payload.values()):
        state_dict = payload
    if state_dict is None:
        raise ValueError(f"Cannot parse legacy checkpoint keys from: {ckpt}")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    logging.warning(
        "Loaded fallback model state_dict with strict=False. Missing=%d Unexpected=%d",
        len(missing),
        len(unexpected),
    )


def _center_crop_resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    pil_image = Image.fromarray(image)
    src_w, src_h = pil_image.size
    scale = max(width / src_w, height / src_h)
    resized = pil_image.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
    rw, rh = resized.size
    left = max((rw - width) // 2, 0)
    top = max((rh - height) // 2, 0)
    cropped = resized.crop((left, top, left + width, top + height))
    return np.asarray(cropped, dtype=np.uint8)


def _online_jepa_eval_enabled(cfg: DictConfig) -> bool:
    model_cfg = cfg.get("model", {})
    online_jepa_cfg = model_cfg.get("online_jepa", {}) if model_cfg is not None else {}
    return bool(online_jepa_cfg.get("enabled", False))


def _online_jepa_resize_hw(cfg: DictConfig) -> tuple[int, int]:
    processor_cfg = cfg.data.train.get("processor", {})
    resize_hw = processor_cfg.get("online_jepa_resize_hw", (256, 256))
    if resize_hw is None:
        resize_hw = (256, 256)
    if len(resize_hw) != 2:
        raise ValueError(f"online_jepa_resize_hw must be [H, W], got {resize_hw}")
    return int(resize_hw[0]), int(resize_hw[1])


def _build_online_jepa_input(
    imgs: dict,
    cfg: DictConfig,
    *,
    num_cameras: int,
    concatenation: str,
    device: str,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    if not _online_jepa_eval_enabled(cfg):
        return None

    jepa_h, jepa_w = _online_jepa_resize_hw(cfg)

    def _jepa_image_to_01_chw(image: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(np.ascontiguousarray(image), dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
        x = x * (1.0 / 255.0)
        x = torch.nn.functional.interpolate(
            x,
            size=(jepa_h, jepa_w),
            mode="bicubic",
            align_corners=False,
        ).clamp(0, 1)
        return x.squeeze(0)

    if num_cameras == 1:
        jepa_chw = _jepa_image_to_01_chw(imgs["image"])
    elif num_cameras == 2:
        primary = _jepa_image_to_01_chw(imgs["image"])
        wrist = _jepa_image_to_01_chw(imgs["wrist_image"])
        if concatenation == "horizontal":
            jepa_chw = torch.cat([primary, wrist], dim=-1)
        elif concatenation == "vertical":
            jepa_chw = torch.cat([primary, wrist], dim=-2)
        else:
            raise ValueError(f"Invalid concat_multi_camera: {concatenation}")
    else:
        raise ValueError(f"LIBERO eval currently supports num_output_cameras in [1, 2], got {num_cameras}.")

    video_online_jepa = jepa_chw.unsqueeze(0).to(device=device, dtype=dtype)
    video_online_jepa = video_online_jepa * 2.0 - 1.0
    video_online_jepa = video_online_jepa.unsqueeze(2)

    online_jepa_cfg = cfg.model.get("online_jepa", {})
    if (
        bool(online_jepa_cfg.get("drop_first_frame", True))
        and str(online_jepa_cfg.get("first_frame_padding", "zero")).strip().lower() == "duplicate"
    ):
        video_online_jepa = video_online_jepa.repeat(1, 1, 2, 1, 1)
    return video_online_jepa


def _normalize_proprio(
    proprio: np.ndarray,
    processor: LAWAProcessor,
) -> torch.Tensor:
    state_meta = processor.shape_meta["state"]
    if len(state_meta) != 1:
        raise ValueError(
            "LIBERO eval currently expects a single merged state key in shape_meta['state']."
        )
    state_key = state_meta[0]["key"]

    state_batch = {"state": {state_key: torch.as_tensor(proprio, dtype=torch.float32).unsqueeze(0)}}
    state_batch = processor.action_state_transform(state_batch)
    state_batch = processor.normalizer.forward(state_batch)
    return state_batch["state"][state_key]


def _obs_to_model_input(
    obs: dict,
    cfg: DictConfig,
    processor: LAWAProcessor,
    width: int,
    height: int,
    device: str,
    dtype: torch.dtype,
):
    imgs = get_libero_image(obs)
    image_meta = processor.shape_meta["images"]
    if len(image_meta) < int(processor.num_output_cameras):
        raise ValueError(
            f"shape_meta.images has {len(image_meta)} entries, "
            f"but num_output_cameras={processor.num_output_cameras}."
        )

    def _meta_to_hw(meta: dict, camera_idx: int) -> tuple[int, int]:
        shape = meta["shape"]
        if len(shape) != 3:
            raise ValueError(f"shape_meta.images[{camera_idx}].shape must be [C,H,W], got {shape}")
        return int(shape[1]), int(shape[2])

    concatenation = cfg.data.train.get("concat_multi_camera", "horizontal")
    num_cameras = processor.num_output_cameras
    if num_cameras == 1:
        primary_h, primary_w = _meta_to_hw(image_meta[0], camera_idx=0)
        rgb = _center_crop_resize(imgs["image"], width=primary_w, height=primary_h)
    elif num_cameras == 2:
        primary_h, primary_w = _meta_to_hw(image_meta[0], camera_idx=0)
        wrist_h, wrist_w = _meta_to_hw(image_meta[1], camera_idx=1)
        primary = _center_crop_resize(imgs["image"], width=primary_w, height=primary_h)
        wrist = _center_crop_resize(imgs["wrist_image"], width=wrist_w, height=wrist_h)
        if concatenation == "horizontal":
            rgb = np.concatenate([primary, wrist], axis=1)
        elif concatenation == "vertical":
            rgb = np.concatenate([primary, wrist], axis=0)
        else:
            raise ValueError(f"Invalid concat_multi_camera: {concatenation}")
    else:
        raise ValueError(f"LIBERO eval currently supports num_output_cameras in [1, 2], got {num_cameras}.")

    actual_h, actual_w = int(rgb.shape[0]), int(rgb.shape[1])
    expected_h, expected_w = int(height), int(width)
    image_shapes = [meta["shape"] for meta in image_meta]
    assert actual_h == expected_h and actual_w == expected_w, (
        "Input image size mismatch after per-camera resize + concat: "
        f"got (H,W)=({actual_h},{actual_w}), expected (H,W)=({expected_h},{expected_w}) "
        f"from data.train.video_size={[expected_h, expected_w]}; "
        f"shape_meta.images={image_shapes}, concat_multi_camera={concatenation}."
    )

    x = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
    x = x * (2.0 / 255.0) - 1.0

    video_online_jepa = _build_online_jepa_input(
        imgs,
        cfg,
        num_cameras=num_cameras,
        concatenation=concatenation,
        device=device,
        dtype=dtype,
    )
    proprio = _normalize_proprio(_extract_sim_state(obs), processor)

    return x, proprio, imgs, video_online_jepa


def _extract_sim_state(obs: dict) -> np.ndarray:
    """Build simulator state from current observation.

    This is used as proprio input for model inference.
    """
    state = np.concatenate(
        (
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    ).astype(np.float32)
    return state


def _denormalize_action(action: torch.Tensor, processor: LAWAProcessor) -> np.ndarray:
    if action.ndim == 2:
        action = action.unsqueeze(0)
    if action.ndim != 3:
        raise ValueError(f"Expected action tensor [B, T, D], got {tuple(action.shape)}")

    action_meta = processor.shape_meta["action"]
    if len(action_meta) != 1:
        raise ValueError(
            "LIBERO eval currently expects a single merged action key in shape_meta['action']."
        )

    action_key = action_meta[0]["key"]
    normalizer = processor.normalizer.normalizers["action"][action_key]
    action = action.to(dtype=torch.float32, device="cpu")
    denorm = normalizer.backward(action)
    return denorm.numpy()


def _get_num_video_frames(cfg: DictConfig) -> int:
    return (int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1


def _validate_visualize_future_video_cfg(cfg: DictConfig) -> None:
    if not bool(cfg.EVALUATION.get("visualize_future_video", False)):
        return

    action_conditioned = cfg.model.video_dit_config.get("action_conditioned", None)
    if action_conditioned is not False:
        raise ValueError(
            "EVALUATION.visualize_future_video=true requires "
            "model.video_dit_config.action_conditioned=false."
        )


def _select_predicted_future_frames(pred_video: list[Image.Image], cfg: DictConfig) -> list[Image.Image]:
    if len(pred_video) == 0:
        raise ValueError("`infer_joint` returned an empty predicted video.")

    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    action_video_freq_ratio = int(cfg.data.train.action_video_freq_ratio)
    num_future_frames = replan_steps // action_video_freq_ratio
    keep_frames = 1 + num_future_frames
    return list(pred_video[:keep_frames])


def _get_future_frame_capture_steps(cfg: DictConfig) -> list[int]:
    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    action_video_freq_ratio = int(cfg.data.train.action_video_freq_ratio)
    num_future_frames = replan_steps // action_video_freq_ratio
    return [step_idx * action_video_freq_ratio for step_idx in range(num_future_frames + 1)]


def _frame_to_rgb_array(frame: Any) -> np.ndarray:
    if isinstance(frame, dict):
        images = []
        for value in frame.values():
            value_array = np.array(value) if isinstance(value, Image.Image) else np.array(value, copy=True)
            images.append(value_array)
        return np.concatenate(images, axis=1)
    if isinstance(frame, Image.Image):
        return np.array(frame.convert("RGB"))
    return np.array(frame, copy=True)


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


def _should_capture_action_attention(
    cfg: DictConfig,
    *,
    replan_index: int,
    maps_saved: int,
) -> bool:
    if not bool(cfg.EVALUATION.get("save_attention_maps", False)):
        return False
    save_every = int(cfg.EVALUATION.get("attention_save_every", 1))
    max_maps = int(cfg.EVALUATION.get("attention_max_maps_per_episode", 1))
    last_n_layers = int(cfg.EVALUATION.get("attention_last_n_layers", 1))
    alpha = float(cfg.EVALUATION.get("attention_alpha", 0.55))
    if save_every <= 0:
        raise ValueError("EVALUATION.attention_save_every must be positive.")
    if max_maps < 0:
        raise ValueError(
            "EVALUATION.attention_max_maps_per_episode must be >= 0."
        )
    if last_n_layers <= 0:
        raise ValueError("EVALUATION.attention_last_n_layers must be positive.")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("EVALUATION.attention_alpha must be in [0,1].")
    if max_maps > 0 and maps_saved >= max_maps:
        return False
    return replan_index % save_every == 0


def _extract_primary_view_attention(
    model_input_image: torch.Tensor,
    attention: np.ndarray,
    grid_size: tuple[int, int],
    cfg: DictConfig,
    processor: LAWAProcessor,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Crop a concatenated binocular input and its token grid to camera 0.

    LIBERO-Plus concatenates the primary and wrist cameras before VAE encoding.
    Token order remains row-major on that concatenated spatial grid, so the
    primary-view token rectangle can be selected with the same pixel ratio.
    """
    image = model_input_image
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.ndim != 3:
        raise ValueError(f"Expected model input [C,H,W], got {tuple(image.shape)}.")
    weights = np.asarray(attention, dtype=np.float32)
    grid_h, grid_w = int(grid_size[0]), int(grid_size[1])
    if weights.ndim != 2 or weights.shape[1] != grid_h * grid_w:
        raise ValueError(
            "Full-view attention/grid mismatch: "
            f"attention={weights.shape}, grid={(grid_h, grid_w)}."
        )

    num_cameras = int(processor.num_output_cameras)
    if num_cameras == 1:
        return _tensor_to_uint8_hwc(image), weights, (grid_h, grid_w)
    if num_cameras != 2:
        raise ValueError(
            f"Primary-view attention supports one or two cameras, got {num_cameras}."
        )

    image_meta = processor.shape_meta["images"]
    primary_shape = image_meta[0]["shape"]
    primary_h, primary_w = int(primary_shape[1]), int(primary_shape[2])
    full_h, full_w = int(image.shape[-2]), int(image.shape[-1])
    attention_grid = weights.reshape(weights.shape[0], grid_h, grid_w)
    concatenation = str(
        cfg.data.train.get("concat_multi_camera", "horizontal")
    ).strip().lower()

    if concatenation == "horizontal":
        if primary_h != full_h or (grid_w * primary_w) % full_w != 0:
            raise ValueError(
                "Cannot align horizontal primary camera with the attention grid: "
                f"primary={(primary_h, primary_w)}, full={(full_h, full_w)}, "
                f"grid={(grid_h, grid_w)}."
            )
        primary_grid_w = (grid_w * primary_w) // full_w
        primary_image = image[:, :, :primary_w]
        primary_attention = attention_grid[:, :, :primary_grid_w]
        primary_grid = (grid_h, primary_grid_w)
    elif concatenation == "vertical":
        if primary_w != full_w or (grid_h * primary_h) % full_h != 0:
            raise ValueError(
                "Cannot align vertical primary camera with the attention grid: "
                f"primary={(primary_h, primary_w)}, full={(full_h, full_w)}, "
                f"grid={(grid_h, grid_w)}."
            )
        primary_grid_h = (grid_h * primary_h) // full_h
        primary_image = image[:, :primary_h, :]
        primary_attention = attention_grid[:, :primary_grid_h, :]
        primary_grid = (primary_grid_h, grid_w)
    else:
        raise ValueError(f"Invalid concat_multi_camera: {concatenation!r}.")

    return (
        _tensor_to_uint8_hwc(primary_image),
        np.ascontiguousarray(primary_attention.reshape(weights.shape[0], -1)),
        primary_grid,
    )


def _save_action_attention(
    model_input_image: torch.Tensor,
    attention_payload: dict[str, Any],
    processor: LAWAProcessor,
    cfg: DictConfig,
    output_prefix: Path,
) -> dict[str, str]:
    weights = attention_payload.get("direct_weights")
    if weights is None:
        weights = attention_payload.get("weights")
    grid_size = attention_payload.get("grid_size")
    if weights is None or grid_size is None:
        raise ValueError(
            "Attention payload must contain direct/rollout weights and grid_size."
        )
    if isinstance(weights, torch.Tensor):
        weights = weights.detach().cpu().float().numpy()
    else:
        weights = np.asarray(weights, dtype=np.float32)

    primary_rgb, primary_weights, primary_grid = _extract_primary_view_attention(
        model_input_image=model_input_image,
        attention=weights,
        grid_size=(int(grid_size[0]), int(grid_size[1])),
        cfg=cfg,
        processor=processor,
    )
    return save_action_attention_visualization(
        observation_rgb=primary_rgb,
        action_to_vision_attention=primary_weights,
        grid_size=primary_grid,
        output_prefix=output_prefix,
        alpha=float(cfg.EVALUATION.get("attention_alpha", 0.55)),
        colormap=str(cfg.EVALUATION.get("attention_colormap", "turbo")),
    )


def _compute_clip_mean_psnr(
    gt_frames: list[Any],
    pred_frames: list[Any],
    eps: float = 1e-8,
) -> Optional[float]:
    if len(gt_frames) == 0 or len(pred_frames) == 0:
        return None
    assert len(gt_frames) == len(pred_frames), (
        "GT/pred frame count mismatch for PSNR: "
        f"len(gt_frames)={len(gt_frames)} len(pred_frames)={len(pred_frames)}. "
        "This indicates temporal misalignment in future-video capture."
    )
    num_frames = len(gt_frames)

    frame_psnr_values = []
    for gt_frame, pred_frame in zip(gt_frames[:num_frames], pred_frames[:num_frames]):
        gt_image = _frame_to_rgb_array(gt_frame)
        pred_image = _frame_to_rgb_array(pred_frame)
        target_h, target_w = pred_image.shape[:2]
        if gt_image.shape[:2] != (target_h, target_w):
            gt_image = np.array(
                Image.fromarray(gt_image).resize((target_w, target_h), resample=Image.BILINEAR)
            )

        gt_f32 = gt_image.astype(np.float32)
        pred_f32 = pred_image.astype(np.float32)
        mse = float(np.mean((pred_f32 - gt_f32) ** 2))
        psnr = 10.0 * np.log10((255.0 * 255.0) / max(mse, eps))
        frame_psnr_values.append(float(psnr))

    if len(frame_psnr_values) == 0:
        return None
    return float(np.mean(frame_psnr_values))


def _predict_action_chunk(
    obs: dict,
    task_description: str,
    model: torch.nn.Module,
    processor: LAWAProcessor,
    cfg: DictConfig,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
    capture_action_attention: bool = False,
    attention_output_prefix: Optional[Path] = None,
) -> tuple[np.ndarray, dict, Optional[list[Image.Image]], bool]:
    num_inference_steps_cfg = cfg.EVALUATION.get("num_inference_steps", None)
    if num_inference_steps_cfg is None:
        num_inference_steps = int(cfg.get("eval_num_inference_steps", 20))
    else:
        num_inference_steps = int(num_inference_steps_cfg)
    prompt_template = DEFAULT_PROMPT
    prompt = prompt_template.format(task=task_description)

    image, proprio, imgs, video_online_jepa = _obs_to_model_input(
        obs,
        cfg=cfg,
        processor=processor,
        width=input_w,
        height=input_h,
        device=model_device,
        dtype=model.torch_dtype,
    )

    infer_kwargs = {
        "prompt": prompt,
        "input_image": image,
        "action_horizon": action_horizon,
        "negative_prompt": str(cfg.EVALUATION.get("negative_prompt", "")),
        "text_cfg_scale": float(cfg.EVALUATION.get("text_cfg_scale", 1.0)),
        "num_inference_steps": num_inference_steps,
        "proprio": proprio,
        "sigma_shift": (
            None
            if cfg.EVALUATION.get("sigma_shift") is None
            else float(cfg.EVALUATION.get("sigma_shift"))
        ),
        "seed": None if cfg.get("seed") is None else int(cfg.seed),
        "rand_device": str(cfg.EVALUATION.get("rand_device", "cpu")),
        "tiled": bool(cfg.EVALUATION.get("tiled", False)),
    }
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    predicted_future_frames = None
    infer_fn = model.infer_joint if visualize_future_video else model.infer_action
    infer_params = inspect.signature(infer_fn).parameters
    if video_online_jepa is not None and "video_online_jepa" in infer_params:
        infer_kwargs["video_online_jepa"] = video_online_jepa
    if visualize_future_video:
        infer_kwargs["num_video_frames"] = _get_num_video_frames(cfg)
    elif "num_video_frames" in infer_params:
        infer_kwargs["num_video_frames"] = _get_num_video_frames(cfg)

    latent_action_perturbation = str(
        os.environ.get(
            "LATENT_ACTION_PERTURBATION",
            cfg.EVALUATION.get("latent_action_perturbation", "none"),
        )
    )
    latent_action_noise_std = float(
        os.environ.get(
            "LATENT_ACTION_NOISE_STD",
            cfg.EVALUATION.get("latent_action_noise_std", 1.0),
        )
    )
    if "latent_action_perturbation" in infer_params:
        infer_kwargs["latent_action_perturbation"] = latent_action_perturbation
        infer_kwargs["latent_action_noise_std"] = latent_action_noise_std
    elif latent_action_perturbation.strip().lower() not in {
        "",
        "none",
        "baseline",
        "original",
    }:
        raise RuntimeError(
            f"{getattr(infer_fn, '__qualname__', repr(infer_fn))} does not "
            "support latent-action perturbation."
        )

    capture_supported = bool(
        capture_action_attention and "return_action_attention" in infer_params
    )
    if capture_action_attention and not capture_supported:
        logging.warning(
            "Attention visualization was requested, but %s does not support "
            "`return_action_attention`; skipping this capture.",
            getattr(infer_fn, "__qualname__", repr(infer_fn)),
        )
    if capture_supported:
        infer_kwargs["return_action_attention"] = True
        infer_kwargs["attention_last_n_layers"] = int(
            cfg.EVALUATION.get("attention_last_n_layers", 1)
        )

    with torch.no_grad():
        if visualize_future_video:
            pred = model.infer_joint(**infer_kwargs)
            predicted_future_frames = _select_predicted_future_frames(pred["video"], cfg)
        else:
            pred = model.infer_action(**infer_kwargs)
    attention_saved = False
    if capture_supported:
        attention_payload = pred.get("action_to_first_frame_attention")
        if attention_payload is None:
            logging.warning(
                "Model attention capture was enabled but no "
                "`action_to_first_frame_attention` payload was returned."
            )
        elif attention_output_prefix is None:
            logging.warning(
                "Attention payload was returned without an output prefix; skipping save."
            )
        else:
            try:
                paths = _save_action_attention(
                    model_input_image=image[0],
                    attention_payload=attention_payload,
                    processor=processor,
                    cfg=cfg,
                    output_prefix=attention_output_prefix,
                )
                attention_saved = True
                logging.info(
                    "Saved action attention visualization: %s",
                    paths["query_contrast_overlay_path"],
                )
            except Exception as exc:
                logging.warning(
                    "Failed to save action attention visualization: %s", exc
                )
    action = pred["action"]  # [T, D]

    action = _denormalize_action(action, processor)[0]  # [T, D]

    # The dataloader flips the sign of the gripper action to align with other datasets
    # (0 = close, 1 = open), so flip it back (-1 = open, +1 = close) before executing the action
    action[..., -1] = action[..., -1] * 2 - 1
    action = invert_gripper_action(action)
    if bool(cfg.EVALUATION.get("binarize_gripper", False)):
        action[..., -1] = np.sign(action[..., -1])

    return action, imgs, predicted_future_frames, attention_saved


def _get_max_steps(task_suite_name: str) -> int:
    suite_steps = {
        "libero_spatial": 400,
        "libero_object": 400,
        "libero_goal": 400,
        "libero_10": 700,
        "libero_90": 700,
    }
    if task_suite_name not in suite_steps:
        raise ValueError(f"Unknown task suite: {task_suite_name}")
    return suite_steps[task_suite_name]


def run_single_episode(
    env,
    initial_state,
    task_description: str,
    model: torch.nn.Module,
    processor: LAWAProcessor,
    cfg: DictConfig,
    episode_idx: int,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
) -> tuple[bool, list, list[dict[str, Any]], Optional[float]]:
    max_steps_override = cfg.EVALUATION.get("max_steps", None)
    max_steps = int(max_steps_override) if max_steps_override is not None else _get_max_steps(cfg.EVALUATION.task_suite_name)
    if max_steps <= 0:
        raise ValueError("EVALUATION.max_steps must be positive")
    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    num_steps_wait = int(cfg.EVALUATION.get("num_steps_wait", 5))
    use_action_ensembler = bool(cfg.EVALUATION.get("use_action_ensembler", False))
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    capture_steps = set(_get_future_frame_capture_steps(cfg)[1:])

    env.reset()
    obs = env.set_init_state(initial_state)
    if use_action_ensembler:
        ensembler = ActionEnsembler()
        ensembler.reset()

    replay_images = []
    predicted_future_video_clips: list[dict[str, Any]] = []
    episode_future_clip_psnr: list[float] = []
    pending_actions: list[list[float]] = []
    current_predicted_future_clip: Optional[dict[str, Any]] = None
    current_replan_step = 0
    current_replan_idx = -1
    policy_replan_idx = 0
    attention_maps_saved = 0

    t = 0
    done = False
    pbar = tqdm(total=max_steps + num_steps_wait, desc=f"Episode {episode_idx + 1}")
    while t < max_steps + num_steps_wait:
        pbar.update(1)
        if t < num_steps_wait:
            obs, _, done, _ = env.step(get_libero_dummy_action())
            t += 1
            continue

        if len(pending_actions) == 0:
            capture_action_attention = _should_capture_action_attention(
                cfg,
                replan_index=policy_replan_idx,
                maps_saved=attention_maps_saved,
            )
            attention_output_prefix = None
            if capture_action_attention:
                attention_dir = (
                    Path(cfg.EVALUATION.output_dir)
                    / str(cfg.EVALUATION.task_suite_name)
                    / "attention_maps"
                )
                policy_step = max(int(t) - num_steps_wait, 0)
                attention_index = attention_maps_saved
                sample_name = (
                    f"gpu{int(cfg.gpu_id)}_task{int(cfg.EVALUATION.task_id)}_"
                    f"episode_{episode_idx:04d}_step_{policy_step:06d}_"
                    f"attention_{attention_index:06d}"
                )
                attention_output_prefix = attention_dir / sample_name
            (
                action_chunk,
                imgs,
                predicted_future_frames,
                attention_saved,
            ) = _predict_action_chunk(
                obs=obs,
                task_description=task_description,
                model=model,
                processor=processor,
                cfg=cfg,
                action_horizon=action_horizon,
                input_w=input_w,
                input_h=input_h,
                model_device=model_device,
                capture_action_attention=capture_action_attention,
                attention_output_prefix=attention_output_prefix,
            )
            if attention_saved:
                attention_maps_saved += 1
            policy_replan_idx += 1
            if predicted_future_frames is not None:
                current_replan_idx += 1
                current_predicted_future_clip = {
                    "replan_idx": current_replan_idx,
                    "gt_frames": [imgs.copy()],
                    "pred_frames": predicted_future_frames,
                }
            else:
                current_predicted_future_clip = None
            current_replan_step = 0
            if use_action_ensembler:
                ensembler.add_actions(action_chunk, t)
                pending_actions = [ensembler.get_action(ts).tolist() for ts in range(t, t + replan_steps)]
            else:
                pending_actions = action_chunk[:replan_steps].tolist()
            replay_images.append(imgs.copy())
        else:
            imgs = get_libero_image(obs)
            replay_images.append(imgs.copy())

        obs, _, done, _ = env.step(pending_actions.pop(0))
        if visualize_future_video and current_predicted_future_clip is not None:
            current_replan_step += 1
            if current_replan_step in capture_steps:
                current_predicted_future_clip["gt_frames"].append(get_libero_image(obs))
            if done or len(pending_actions) == 0:
                expected_frame_count = 1 + sum(
                    1 for capture_step in capture_steps if capture_step <= current_replan_step
                )
                gt_len = len(current_predicted_future_clip["gt_frames"])
                pred_len = len(current_predicted_future_clip["pred_frames"])
                assert gt_len == expected_frame_count, (
                    "GT future frames do not match expected capture count: "
                    f"gt_len={gt_len} expected={expected_frame_count} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']} "
                    f"current_replan_step={current_replan_step} capture_steps={sorted(capture_steps)}."
                )
                assert pred_len >= expected_frame_count, (
                    "Predicted future frames shorter than expected capture count: "
                    f"pred_len={pred_len} expected={expected_frame_count} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']}."
                )
                if pred_len != expected_frame_count:
                    logging.info(
                        "Align predicted clip length to executed steps: "
                        "episode=%s replan=%s done=%s expected=%s pred_full=%s",
                        episode_idx,
                        current_predicted_future_clip["replan_idx"],
                        done,
                        expected_frame_count,
                        pred_len,
                    )
                current_predicted_future_clip["pred_frames"] = current_predicted_future_clip["pred_frames"][
                    :expected_frame_count
                ]
                assert len(current_predicted_future_clip["gt_frames"]) == len(
                    current_predicted_future_clip["pred_frames"]
                ), (
                    "GT/pred frame count mismatch after alignment: "
                    f"len(gt_frames)={len(current_predicted_future_clip['gt_frames'])} "
                    f"len(pred_frames)={len(current_predicted_future_clip['pred_frames'])} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']}."
                )
                clip_psnr = _compute_clip_mean_psnr(
                    current_predicted_future_clip["gt_frames"],
                    current_predicted_future_clip["pred_frames"],
                )
                if clip_psnr is not None:
                    episode_future_clip_psnr.append(clip_psnr)
                predicted_future_video_clips.append(current_predicted_future_clip)
                current_predicted_future_clip = None
        if done:
            break
        t += 1
    pbar.close()

    episode_mean_psnr = (
        float(np.mean(episode_future_clip_psnr)) if len(episode_future_clip_psnr) > 0 else None
    )
    return bool(done), replay_images, predicted_future_video_clips, episode_mean_psnr


def run_single_task(
    task,
    initial_states,
    model: torch.nn.Module,
    processor: LAWAProcessor,
    cfg: DictConfig,
    video_dir: Path,
    predicted_video_dir: Path,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
) -> dict:
    env, task_description = get_libero_env(task, LIBERO_ENV_RESOLUTION, cfg.get("seed"))
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    results = {
        "successes": 0,
        "failure_episodes": [],
        "success_episodes": [],
        "task_description": task_description,
    }
    if visualize_future_video:
        results["episode_future_video_psnr"] = []
        results["future_video_psnr_mean"] = None

    for trial_idx in range(int(cfg.EVALUATION.num_trials)):
        success, replay_images, predicted_future_video_clips, episode_mean_psnr = run_single_episode(
            env=env,
            initial_state=initial_states[trial_idx],
            task_description=task_description,
            model=model,
            processor=processor,
            cfg=cfg,
            episode_idx=trial_idx,
            action_horizon=action_horizon,
            input_w=input_w,
            input_h=input_h,
            model_device=model_device,
        )
        if success:
            results["successes"] += 1
            results["success_episodes"].append(trial_idx)
        else:
            results["failure_episodes"].append(trial_idx)
        if visualize_future_video:
            results["episode_future_video_psnr"].append(episode_mean_psnr)

        save_rollout_video(
            video_dir,
            replay_images,
            f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
            success=success,
            task_description=task_description,
        )
        if visualize_future_video:
            if len(predicted_future_video_clips) == 0:
                logging.warning(
                    "No predicted future frames collected for task %s trial %s.",
                    cfg.EVALUATION.task_id,
                    trial_idx,
                )
            else:
                all_gt_frames = []
                all_pred_frames = []
                for clip in predicted_future_video_clips:
                    all_gt_frames.extend(clip["gt_frames"])
                    all_pred_frames.extend(clip["pred_frames"])
                    save_prediction_video(
                        predicted_video_dir,
                        clip["gt_frames"],
                        clip["pred_frames"],
                        f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
                        clip["replan_idx"],
                        success=success,
                        task_description=task_description,
                    )
                save_prediction_video(
                    predicted_video_dir,
                    all_gt_frames,
                    all_pred_frames,
                    f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
                    "all",
                    success=success,
                    task_description=task_description,
                )

    if visualize_future_video:
        valid_episode_psnr = [x for x in results["episode_future_video_psnr"] if x is not None]
        if len(valid_episode_psnr) > 0:
            results["future_video_psnr_mean"] = float(np.mean(valid_episode_psnr))
    return results


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero_plus.yaml")
def eval_single_process(cfg: DictConfig):
    start_time = time.time()
    partial_state = PartialState()
    partial_state.config = cfg

    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)

    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None.")
    _validate_visualize_future_video_cfg(cfg)

    env_num = int(cfg.EVALUATION.get("env_num", 1))
    if env_num != 1:
        raise ValueError(
            "Only env_num=1 is supported in eval_libero_single.py. "
            "Use run_libero_manager/run_libero_parallel_test.sh for multi-GPU task parallelism."
        )

    model_device = _resolve_eval_device(cfg)
    model_dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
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
    concat_multi_camera = cfg.data.train.get("concat_multi_camera", None)
    shape_meta_images = [meta["shape"] for meta in processor.shape_meta["images"]]

    local_log_dir = Path(cfg.EVALUATION.output_dir)
    local_log_dir.mkdir(parents=True, exist_ok=True)
    video_dir = local_log_dir / cfg.EVALUATION.task_suite_name / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    predicted_video_dir = local_log_dir / cfg.EVALUATION.task_suite_name / "predicted_videos"
    if bool(cfg.EVALUATION.get("visualize_future_video", False)):
        predicted_video_dir.mkdir(parents=True, exist_ok=True)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.EVALUATION.task_suite_name](
        task_order_index=int(cfg.EVALUATION.get("task_order_index", 0))
    )
    task = task_suite.get_task(cfg.EVALUATION.task_id)
    initial_states = task_suite.get_task_init_states(cfg.EVALUATION.task_id)

    while len(initial_states) < int(cfg.EVALUATION.num_trials):
        initial_states.extend(initial_states[: (int(cfg.EVALUATION.num_trials) - len(initial_states))])

    results = {
        "task_suite": cfg.EVALUATION.task_suite_name,
        "task_id": cfg.EVALUATION.task_id,
        "task_description": None,
        "successes": 0,
        "total_episodes": int(cfg.EVALUATION.num_trials),
        "gpu_id": int(cfg.gpu_id),
        "success_episodes": [],
        "failure_episodes": [],
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration": 0,
    }

    logging.info("Running LIBERO evaluation with env_num=1")
    task_results = run_single_task(
        task=task,
        initial_states=initial_states,
        model=model,
        processor=processor,
        cfg=cfg,
        video_dir=video_dir,
        predicted_video_dir=predicted_video_dir,
        action_horizon=action_horizon,
        input_w=input_w,
        input_h=input_h,
        model_device=model_device,
    )
    results.update(task_results)

    results["duration"] = time.time() - start_time
    output_dir = Path(cfg.EVALUATION.output_dir) / cfg.EVALUATION.task_suite_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"gpu{cfg.gpu_id}_task{cfg.EVALUATION.task_id}_results.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, cls=NumpyEncoder)

    print(
        f"Task {cfg.EVALUATION.task_id} completed: "
        f"{results['successes']}/{cfg.EVALUATION.num_trials} successes"
    )
    if results.get("future_video_psnr_mean") is not None:
        print(f"Task {cfg.EVALUATION.task_id} future-video PSNR mean: {results['future_video_psnr_mean']:.4f}")
    print(f"Time taken: {results['duration']:.2f} seconds")
    return results


if __name__ == "__main__":
    eval_single_process()
