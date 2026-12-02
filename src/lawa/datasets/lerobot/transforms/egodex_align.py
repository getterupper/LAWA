from __future__ import annotations

from typing import Dict

import torch

class EgoDexAlignCoordTransform:
    """
    Align EgoDex 18D hand pose to the coordinate conventions used in DIAL:
    - global coordinate remap for both hands
    - hand-local axis remap for left/right rotations

    Expected tensor layout (last dimension):
    [left_pos(3), left_rot6d(6), right_pos(3), right_rot6d(6)]
    """

    def __init__(self, apply_to: Dict[str, list[str]] | None = None):
        # Default to the current LAWA eef schema.
        if apply_to is None:
            apply_to = {"state": ["default"], "action": ["default"]}
        self.apply_to = apply_to

        self.coord = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
        )
        self.coord_inv = torch.linalg.inv(self.coord)

        # Keep explicit 3x3 local-axis matrices from DIAL config.
        self.left_local = torch.tensor(
            [
                [0.0, 0.0, -1.0],
                [0.0, -1.0, 0.0],
                [-1.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        self.right_local = torch.tensor(
            [
                [0.0, 0.0, 1.0],
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
 

    @staticmethod
    def _check_last_dim(x: torch.Tensor) -> None:
        if x.shape[-1] != 18:
            raise ValueError(
                "EgoDexAlignCoordTransform expects last dim 18, "
                f"got {x.shape[-1]} with shape {tuple(x.shape)}"
            )

    @staticmethod
    def _reshape_rot6d(rot6d: torch.Tensor) -> torch.Tensor:
        # Match numpy convention:
        # a1 = rot6d[..., :3], a2 = rot6d[..., 3:6]
        a1 = rot6d[..., :3]
        a2 = rot6d[..., 3:6]
        return torch.stack([a1, a2], dim=-1)

    @staticmethod
    def _flatten_rot6d(rot_cols: torch.Tensor) -> torch.Tensor:
        # Inverse of _reshape_rot6d with [a1(3), a2(3)] layout.
        a1 = rot_cols[..., :, 0]
        a2 = rot_cols[..., :, 1]
        return torch.cat([a1, a2], dim=-1)

    @staticmethod
    def _rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
        rot_cols = EgoDexAlignCoordTransform._reshape_rot6d(rot6d)
        a1 = rot_cols[..., :, 0]
        a2 = rot_cols[..., :, 1]

        b1 = torch.nn.functional.normalize(a1, dim=-1)
        a2_ortho = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
        b2 = torch.nn.functional.normalize(a2_ortho, dim=-1)
        b3 = torch.cross(b1, b2, dim=-1)
        return torch.stack([b1, b2, b3], dim=-1)

    @staticmethod
    def _matrix_to_rot6d(rot_mat: torch.Tensor) -> torch.Tensor:
        return EgoDexAlignCoordTransform._flatten_rot6d(rot_mat[..., :, :2])

    def _forward_tensor(self, x: torch.Tensor) -> torch.Tensor:
        self._check_last_dim(x)
        coord = self.coord.to(device=x.device, dtype=x.dtype)
        left_local = self.left_local.to(device=x.device, dtype=x.dtype)
        right_local = self.right_local.to(device=x.device, dtype=x.dtype)

        ## TODO automaticly read from config or modality.json
        left_pos = x[..., 0:3]
        left_rot6d = x[..., 3:9]
        right_pos = x[..., 9:12]
        right_rot6d = x[..., 12:18]

        # Position (row-vector form): p' = p @ C^T
        right_pos_aligned = torch.matmul(right_pos, coord.T)
        left_pos_aligned = torch.matmul(left_pos, coord.T)

        # Rotation: recover full 3x3, apply R' = C @ R @ L, then keep first two columns as rot6d.
        right_rot_mat = self._rot6d_to_matrix(right_rot6d)
        left_rot_mat = self._rot6d_to_matrix(left_rot6d)
        right_rot_mat = torch.matmul(coord, right_rot_mat)
        left_rot_mat = torch.matmul(coord, left_rot_mat)
        right_rot_mat = torch.matmul(right_rot_mat, right_local)
        left_rot_mat = torch.matmul(left_rot_mat, left_local)
        right_rot6d_aligned = self._matrix_to_rot6d(right_rot_mat)
        left_rot6d_aligned = self._matrix_to_rot6d(left_rot_mat)

        return torch.cat(
            [left_pos_aligned, left_rot6d_aligned, right_pos_aligned, right_rot6d_aligned],
            dim=-1,
        )

    def _backward_tensor(self, x: torch.Tensor) -> torch.Tensor:
        self._check_last_dim(x)
        coord_inv = self.coord_inv.to(device=x.device, dtype=x.dtype)
        left_local_inv = torch.linalg.inv(self.left_local).to(device=x.device, dtype=x.dtype)
        right_local_inv = torch.linalg.inv(self.right_local).to(device=x.device, dtype=x.dtype)

        left_pos = x[..., 0:3]
        left_rot6d = x[..., 3:9]
        right_pos = x[..., 9:12]
        right_rot6d = x[..., 12:18]

        # Inverse position: p = p' @ (C^-1)^T
        right_pos_orig = torch.matmul(right_pos, coord_inv.T)
        left_pos_orig = torch.matmul(left_pos, coord_inv.T)

        # Inverse rotation: recover 3x3, apply R = C^-1 @ R' @ L^-1, then convert back to rot6d.
        right_rot_mat = self._rot6d_to_matrix(right_rot6d)
        left_rot_mat = self._rot6d_to_matrix(left_rot6d)
        right_rot_mat = torch.matmul(right_rot_mat, right_local_inv)
        left_rot_mat = torch.matmul(left_rot_mat, left_local_inv)
        right_rot_mat = torch.matmul(coord_inv, right_rot_mat)
        left_rot_mat = torch.matmul(coord_inv, left_rot_mat)
        right_rot6d_orig = self._matrix_to_rot6d(right_rot_mat)
        left_rot6d_orig = self._matrix_to_rot6d(left_rot_mat)

        return torch.cat(
            [left_pos_orig, left_rot6d_orig, right_pos_orig, right_rot6d_orig],
            dim=-1,
        )

    def forward(self, batch):
        for category, keys in self.apply_to.items():
            if category == "action" and "action" not in batch:
                continue
            if category not in batch:
                continue
            for key in keys:
                if key not in batch[category]:
                    continue
                batch[category][key] = self._forward_tensor(batch[category][key])
        return batch

    def backward(self, batch):
        for category, keys in self.apply_to.items():
            if category == "action" and "action" not in batch:
                continue
            if category not in batch:
                continue
            for key in keys:
                if key not in batch[category]:
                    continue
                batch[category][key] = self._backward_tensor(batch[category][key])
        return batch
