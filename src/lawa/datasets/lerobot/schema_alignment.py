from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Iterable

import torch


UNION_LAYOUT_ITEMS = (
    ("left_arm", 7),
    ("right_arm", 7),
    ("left_hand", 6),
    ("right_hand", 6),
    ("waist", 3),
    ("wrist_l_pos", 3),
    ("wrist_l_rot6d", 6),
    ("wrist_r_pos", 3),
    ("wrist_r_rot6d", 6),
)

UNION_DIM = sum(dim for _, dim in UNION_LAYOUT_ITEMS)
SUPPORTED_ALIGNMENT_PROFILES = ("robocasa_47d", "egodex_18_to_47")


def build_union_layout() -> "OrderedDict[str, Dict[str, int]]":
    layout: "OrderedDict[str, Dict[str, int]]" = OrderedDict()
    start = 0
    for key, dim in UNION_LAYOUT_ITEMS:
        layout[key] = {
            "start": start,
            "end": start + dim,
            "dim": dim,
        }
        start += dim
    return layout


UNION_LAYOUT = build_union_layout()


def build_union_shape_meta(image_meta: Iterable[Dict] | None = None) -> Dict:
    action_state_meta = [
        {
            "key": key,
            "raw_shape": spec["dim"],
            "shape": spec["dim"],
        }
        for key, spec in UNION_LAYOUT.items()
    ]
    return {
        "images": [] if image_meta is None else list(image_meta),
        "action": [dict(item) for item in action_state_meta],
        "state": [dict(item) for item in action_state_meta],
    }


def _zeros_like(reference: torch.Tensor, dim: int) -> torch.Tensor:
    shape = list(reference.shape)
    shape[-1] = dim
    return torch.zeros(shape, dtype=reference.dtype, device=reference.device)


def _full_mask(dim: int, value: bool, reference: torch.Tensor) -> torch.Tensor:
    return torch.full((dim,), value, dtype=torch.bool, device=reference.device)


def _ensure_profile(profile: str) -> str:
    if profile not in SUPPORTED_ALIGNMENT_PROFILES:
        raise ValueError(
            f"Unsupported alignment profile `{profile}`. "
            f"Expected one of {SUPPORTED_ALIGNMENT_PROFILES}."
        )
    return profile


def build_key_dim_pad_mask(profile: str, reference: torch.Tensor) -> Dict[str, torch.Tensor]:
    profile = _ensure_profile(profile)
    masks: Dict[str, torch.Tensor] = {}
    for key, spec in UNION_LAYOUT.items():
        is_pad = profile == "egodex_18_to_47" and key in {
            "left_arm",
            "right_arm",
            "left_hand",
            "right_hand",
            "waist",
        }
        masks[key] = _full_mask(spec["dim"], is_pad, reference)
    return masks


def build_dim_pad_mask(profile: str, reference: torch.Tensor) -> torch.Tensor:
    masks = build_key_dim_pad_mask(profile=profile, reference=reference)
    return torch.cat([masks[key] for key, _ in UNION_LAYOUT_ITEMS], dim=0)


def _align_robocasa_fields(sample_fields: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    aligned: Dict[str, torch.Tensor] = {}
    missing = [key for key, _ in UNION_LAYOUT_ITEMS if key not in sample_fields]
    if missing:
        raise KeyError(f"RoboCasa alignment missing keys: {missing}")
    for key, spec in UNION_LAYOUT.items():
        value = sample_fields[key]
        if value.shape[-1] != spec["dim"]:
            raise ValueError(
                f"Key `{key}` expected dim {spec['dim']}, got {value.shape[-1]}."
            )
        aligned[key] = value
    return aligned


def _align_egodex_fields(sample_fields: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if "default" not in sample_fields:
        raise KeyError("EgoDex alignment expects a `default` key.")
    pose = sample_fields["default"]
    if pose.shape[-1] != 18:
        raise ValueError(f"EgoDex alignment expects 18 dims, got {pose.shape[-1]}.")

    aligned = {
        "left_arm": _zeros_like(pose, 7),
        "right_arm": _zeros_like(pose, 7),
        "left_hand": _zeros_like(pose, 6),
        "right_hand": _zeros_like(pose, 6),
        "waist": _zeros_like(pose, 3),
        "wrist_l_pos": pose[..., 0:3],
        "wrist_l_rot6d": pose[..., 3:9],
        "wrist_r_pos": pose[..., 9:12],
        "wrist_r_rot6d": pose[..., 12:18],
    }
    return aligned


def align_fields_to_union(sample_fields: Dict[str, torch.Tensor], profile: str) -> Dict[str, torch.Tensor]:
    profile = _ensure_profile(profile)
    if profile == "robocasa_47d":
        return _align_robocasa_fields(sample_fields)
    return _align_egodex_fields(sample_fields)


def align_state_to_union(sample_state: Dict[str, torch.Tensor], profile: str) -> Dict[str, torch.Tensor]:
    return align_fields_to_union(sample_state, profile=profile)


def align_action_to_union(sample_action: Dict[str, torch.Tensor], profile: str) -> Dict[str, torch.Tensor]:
    return align_fields_to_union(sample_action, profile=profile)
