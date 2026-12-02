"""Validate checkpoint coverage before copying any tensors into a module."""

from collections.abc import Mapping

import torch


def validate_state_dict(module, state_dict, *, label, optional_keys=(), extra_prefixes=()):
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise ValueError(f"{label}: expected a non-empty state dictionary")
    if not all(isinstance(key, str) for key in state_dict):
        raise ValueError(f"{label}: state dictionary keys must be strings")
    expected = module.state_dict()
    missing = sorted(set(expected) - set(state_dict) - set(optional_keys))
    unexpected = sorted(
        key for key in set(state_dict) - set(expected)
        if not key.startswith(tuple(extra_prefixes))
    )
    invalid = sorted(
        key for key in set(expected) & set(state_dict)
        if not torch.is_tensor(state_dict[key])
        or tuple(state_dict[key].shape) != tuple(expected[key].shape)
    )
    if missing or unexpected or invalid:
        raise ValueError(
            f"{label}: incompatible checkpoint; "
            f"missing={missing[:20]}, unexpected={unexpected[:20]}, "
            f"invalid tensor/shape={invalid[:20]}"
        )
