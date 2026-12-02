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


def _content_token_row_bounds(
    image: np.ndarray,
    *,
    grid_h: int,
    black_threshold: int = 8,
) -> tuple[int, int]:
    """Map contiguous near-black top/bottom letterbox bars to token rows.

    RoboCasa observations may already contain vertical letterboxing before the
    server resizes them to 224x224.  Using token-aligned bounds avoids letting
    those padding rows affect query-contrast normalization while keeping the
    mapping between the remaining token rows and image pixels exact.
    """
    height = int(image.shape[0])
    row_max = image.max(axis=(1, 2))
    is_padding = row_max <= int(black_threshold)

    top_padding = 0
    while top_padding < height and bool(is_padding[top_padding]):
        top_padding += 1
    bottom_padding = 0
    while (
        bottom_padding < height - top_padding
        and bool(is_padding[height - 1 - bottom_padding])
    ):
        bottom_padding += 1

    # Treat implausibly large or absent detections as an unpadded image.
    if top_padding + bottom_padding == 0:
        return 0, int(grid_h)
    if top_padding + bottom_padding >= height // 2:
        return 0, int(grid_h)

    token_top = int(round(top_padding * int(grid_h) / height))
    token_bottom = int(round((height - bottom_padding) * int(grid_h) / height))
    token_top = max(0, min(token_top, int(grid_h) - 1))
    token_bottom = max(token_top + 1, min(token_bottom, int(grid_h)))

    return token_top, token_bottom


def save_action_attention_visualization(
    observation_rgb: np.ndarray,
    action_to_vision_attention: np.ndarray,
    grid_size: tuple[int, int],
    output_prefix: Path,
    *,
    alpha: float = 0.55,
    colormap: str = "turbo",
) -> dict[str, str]:
    """Save only the action-query contrast overlay.

    The contrast map is the per-vision-token coefficient of variation across
    action queries after each query is normalized by its total vision mass.
    Stable, query-independent attention sinks therefore do not dominate the
    visualization. No raw/direct/rollout PNG, NPZ, or JSON sidecars are saved.
    """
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

    token_top, token_bottom = _content_token_row_bounds(image, grid_h=grid_h)
    content_grid_h = token_bottom - token_top
    content_attention = attention.reshape(
        attention.shape[0], grid_h, grid_w
    )[:, token_top:token_bottom, :].reshape(attention.shape[0], -1)

    vision_mass = content_attention.sum(axis=-1, keepdims=True)
    conditional_attention = content_attention / np.maximum(vision_mass, 1e-12)
    conditional_mean = conditional_attention.mean(axis=0)
    conditional_std = conditional_attention.std(axis=0)
    query_contrast = (
        conditional_std / np.maximum(conditional_mean, 1e-8)
    ).reshape(content_grid_h, grid_w)
    normalized = _normalize_heatmap(query_contrast)

    # Blend only inside the token-aligned content region. For a 224px-high
    # RoboCasa frame with 32px top/bottom letterboxing and a 7x7 token grid,
    # these bounds are token rows [1, 6), i.e. pixels [32, 192). Padding is
    # copied unchanged instead of receiving any heatmap color.
    pixel_top = int(round(token_top * image.shape[0] / grid_h))
    pixel_bottom = int(round(token_bottom * image.shape[0] / grid_h))
    content_overlay = _render_overlay(
        image[pixel_top:pixel_bottom],
        normalized,
        alpha=float(alpha),
        colormap=str(colormap),
    )
    overlay = image.copy()
    overlay[pixel_top:pixel_bottom] = content_overlay

    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    overlay_path = prefix.with_name(f"{prefix.name}_query_contrast_overlay.png")
    Image.fromarray(overlay, mode="RGB").save(overlay_path)
    return {"query_contrast_overlay_path": str(overlay_path)}
