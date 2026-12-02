from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def _normalize_heatmap(attention: np.ndarray) -> np.ndarray:
    """Match attn-visualize's per-frame 2--98 percentile normalization."""
    values = np.nan_to_num(
        np.asarray(attention, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if values.size == 0:
        raise ValueError("Attention map cannot be empty.")
    low, high = np.percentile(values, [2.0, 98.0])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low = float(values.min())
        high = float(values.max())
    if high <= low:
        return np.full_like(values, 0.5, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def _render_overlay(
    image: np.ndarray,
    normalized_heatmap: np.ndarray,
    *,
    alpha: float,
    colormap: str,
) -> np.ndarray:
    heatmap_image = Image.fromarray(
        np.round(normalized_heatmap * 255.0).astype(np.uint8), mode="L"
    ).resize((image.shape[1], image.shape[0]), resample=Image.BILINEAR)
    heatmap_resized = np.asarray(heatmap_image, dtype=np.float32) / 255.0
    try:
        from matplotlib import cm

        cmap = cm.get_cmap(colormap)
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required when attention-map saving is enabled."
        ) from exc
    except ValueError as exc:
        raise ValueError(f"Unknown matplotlib colormap: {colormap!r}.") from exc
    heatmap_rgb = np.asarray(cmap(heatmap_resized)[..., :3] * 255.0, dtype=np.float32)
    return np.clip(
        (1.0 - float(alpha)) * image.astype(np.float32)
        + float(alpha) * heatmap_rgb,
        0.0,
        255.0,
    ).astype(np.uint8)


def save_action_attention_visualization(
    observation_rgb: np.ndarray,
    action_to_vision_attention: np.ndarray,
    grid_size: tuple[int, int],
    output_prefix: Path,
    *,
    alpha: float = 0.55,
    colormap: str = "turbo",
) -> dict[str, str]:
    """Save only the action-query contrast overlay for the supplied view."""
    image = np.asarray(observation_rgb)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected observation_rgb [H,W,3], got shape={image.shape}.")
    image = np.clip(image, 0, 255).astype(np.uint8, copy=False)

    attention = np.nan_to_num(
        np.asarray(action_to_vision_attention, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if attention.ndim != 2:
        raise ValueError(
            "Expected action_to_vision_attention [action_tokens, vision_tokens], "
            f"got shape={attention.shape}."
        )
    grid_h, grid_w = int(grid_size[0]), int(grid_size[1])
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"grid_size must be positive, got {(grid_h, grid_w)}.")
    if attention.shape[1] != grid_h * grid_w:
        raise ValueError(
            "Vision token count does not match grid_size: "
            f"tokens={attention.shape[1]}, grid={(grid_h, grid_w)}."
        )
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError(f"alpha must be in [0,1], got {alpha}.")

    vision_mass = attention.sum(axis=-1, keepdims=True)
    conditional_attention = attention / np.maximum(vision_mass, 1e-12)
    conditional_mean = conditional_attention.mean(axis=0)
    conditional_std = conditional_attention.std(axis=0)
    query_contrast = (
        conditional_std / np.maximum(conditional_mean, 1e-8)
    ).reshape(grid_h, grid_w)
    normalized = _normalize_heatmap(query_contrast)
    overlay = _render_overlay(
        image,
        normalized,
        alpha=float(alpha),
        colormap=str(colormap),
    )

    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    overlay_path = prefix.with_name(f"{prefix.name}_query_contrast_overlay.png")
    Image.fromarray(overlay, mode="RGB").save(overlay_path)
    return {"query_contrast_overlay_path": str(overlay_path)}
