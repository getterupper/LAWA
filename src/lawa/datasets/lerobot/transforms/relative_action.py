from typing import Any, Dict, List

import torch
from .rotation import (
    quaternion_to_matrix,
    matrix_to_quaternion,
    rotation_6d_to_matrix,
    matrix_to_rotation_6d,
)

# pose: position and quaternion in x, y, z, i, j, k, r
# mat: homogeneous transformation matrix in 4×4
# pos: position in x, y, z
# quat: quaternion in i, j, k, r


class RelativePoseTransform:
    def __init__(self, keys: List[str]):
        self.keys = keys
    
    def forward(self, batch: Dict):
        # for close-loop eval, "action" may not be in batch
        if "action" not in batch:
            return batch
        
        for k in self.keys:
            action = batch["action"][k]
            state = batch["state"][k]
            batch["action"][k] = self._forward(action, state[..., -1:, :])
        
        return batch
        
    def backward(self, batch: Dict):
        for k in self.keys:
            action = batch["action"][k]
            state = batch["state"][k]
            batch["action"][k] = self._backward(action, state[..., -1:, :])

        return batch

    def _forward(self, pose: torch.Tensor, base_pose: torch.Tensor):
        # pose & base_pose: position and quaternion in x, y, z, i, j, k, r
        assert pose.shape[-1] == 7, f"Pose shape must be (..., 7), but got {pose.shape}"
        assert base_pose.shape[-1] == 7, f"Base pose shape must be (..., 7), but got {base_pose.shape}"
        pose_matrix = self._pose_to_matrix(pose)
        base_pose_matrix = self._pose_to_matrix(base_pose)
        pose_matrix = self._absolute_to_relative(pose_matrix, base_pose_matrix)
        pose = self._matrix_to_pose(pose_matrix)
        return pose
    
    def _backward(self, pose: torch.Tensor, base_pose: torch.Tensor):
        # pose & base_pose: position and quaternion in x, y, z, i, j, k, r
        assert pose.shape[-1] == 7, f"Pose shape must be (..., 7), but got {pose.shape}"
        assert base_pose.shape[-1] == 7, f"Base pose shape must be (..., 7), but got {base_pose.shape}"
        pose_matrix = self._pose_to_matrix(pose)
        base_pose_matrix = self._pose_to_matrix(base_pose)
        pose_matrix = self._relative_to_absolute(pose_matrix, base_pose_matrix)
        pose = self._matrix_to_pose(pose_matrix)
        return pose
    
    @staticmethod
    def _pose_to_matrix(pose: torch.Tensor):
        position = pose[..., 0: 3]
        quaternion = pose[..., [6, 3, 4, 5]] # (i j k r) to (r i j k)
        rotation = quaternion_to_matrix(quaternion)
        matrix = torch.zeros(pose.shape[:-1] + (4, 4), dtype=pose.dtype, device=pose.device)
        matrix[..., 0: 3, 0: 3] = rotation
        matrix[..., 0: 3, 3] = position
        matrix[..., 3, 3] = 1
        return matrix

    @staticmethod
    def _matrix_to_pose(matrix: torch.Tensor):
        position = matrix[..., 0: 3, 3] / matrix[..., 3, 3][..., None]
        rotation = matrix[..., 0: 3, 0: 3]
        quaternion = matrix_to_quaternion(rotation)
        quaternion = quaternion[..., [1, 2, 3, 0]] # (r i j k) to (i j k r)
        pose = torch.cat([position, quaternion], dim=-1)
        return pose
    @staticmethod
    def _absolute_to_relative(pose_matrix: torch.Tensor, base_pose_matrix: torch.Tensor):
        return torch.linalg.inv(base_pose_matrix) @ pose_matrix

    @staticmethod
    def _relative_to_absolute(pose_matrix: torch.Tensor, base_pose_matrix: torch.Tensor):
        return base_pose_matrix @ pose_matrix
    

class RelativeJointTransform:
    def __init__(self, keys: List[str]):
        self.keys = keys

    def forward(self, batch: Dict):
        # for close-loop eval, "action" may not be in batch
        if "action" not in batch:
            return batch
        
        for k in self.keys:
            # NOTE: fixed to the first frame
            batch["action"][k] = batch["action"][k] - batch["state"][k][..., :1, :]

        return batch

    def backward(self, batch: Dict):
        for k in self.keys:
            # NOTE: fixed to the first frame
            batch["action"][k] = batch["action"][k] + batch["state"][k][..., :1, :]
        
        return batch


class CustomRelativePoseTransform:
    """Convert selected action EEF poses between absolute and relative forms.

    Supported specs (by action key):
    1) Split position/rotation keys:
       key:
         rotation_key: other_key
       where both keys are 3D pos and 6D rot tensors.

    2) Packed 9D pose slices in one key:
       key:
         pose9d_slices:
           - [start, end]
       each slice must be 9 dims: [xyz(3), rot6d(6)].
    """

    def __init__(self, relative_pose_spec: Dict[str, Dict[str, Any]], base_frame_idx: int = -1):
        if not relative_pose_spec:
            raise ValueError("`relative_pose_spec` must be a non-empty dict.")
        self.relative_pose_spec = relative_pose_spec
        self.base_frame_idx = base_frame_idx

    def forward(self, batch: Dict):
        # for close-loop eval, "action" may not be in batch
        if "action" not in batch:
            return batch
        return self._apply(batch=batch, to_relative=True)

    def backward(self, batch: Dict):
        return self._apply(batch=batch, to_relative=False)

    def _apply(self, batch: Dict, to_relative: bool) -> Dict:
        for key, spec in self.relative_pose_spec.items():
            if key not in batch["action"] or key not in batch["state"]:
                continue

            rotation_key = spec.get("rotation_key")
            pose9d_slices = spec.get("pose9d_slices")
            if rotation_key is not None and pose9d_slices is not None:
                raise ValueError(
                    f"`relative_pose_spec[{key}]` cannot define both `rotation_key` and `pose9d_slices`."
                )
            if rotation_key is None and pose9d_slices is None:
                raise ValueError(
                    f"`relative_pose_spec[{key}]` must define one of `rotation_key` or `pose9d_slices`."
                )

            if rotation_key is not None:
                self._apply_split_key_pose(
                    batch=batch,
                    pos_key=key,
                    rot_key=str(rotation_key),
                    to_relative=to_relative,
                )
            else:
                self._apply_pose9d_slices(
                    batch=batch,
                    key=key,
                    pose9d_slices=pose9d_slices,
                    to_relative=to_relative,
                )
        return batch

    def _apply_split_key_pose(self, batch: Dict, pos_key: str, rot_key: str, to_relative: bool) -> None:
        if rot_key not in batch["action"] or rot_key not in batch["state"]:
            raise KeyError(
                f"Missing rotation key `{rot_key}` for relative pose transform with position key `{pos_key}`."
            )

        action_pos = batch["action"][pos_key]
        action_rot = batch["action"][rot_key]
        base_pos = self._get_base_frame(batch["state"][pos_key])
        base_rot = self._get_base_frame(batch["state"][rot_key])

        pose = torch.cat([action_pos, action_rot], dim=-1)
        base_pose = torch.cat([base_pos, base_rot], dim=-1)
        transformed_pose = (
            self._absolute_to_relative_pose9d(pose, base_pose)
            if to_relative
            else self._relative_to_absolute_pose9d(pose, base_pose)
        )

        batch["action"][pos_key] = transformed_pose[..., :3]
        batch["action"][rot_key] = transformed_pose[..., 3:9]

    def _apply_pose9d_slices(
        self,
        batch: Dict,
        key: str,
        pose9d_slices: List[List[int]],
        to_relative: bool,
    ) -> None:
        action_tensor = batch["action"][key]
        state_tensor = batch["state"][key]
        transformed = action_tensor.clone()

        for idx, sl in enumerate(pose9d_slices):
            try:
                if len(sl) != 2:
                    raise ValueError
                start, end = int(sl[0]), int(sl[1])
            except Exception as exc:
                raise ValueError(
                    f"`pose9d_slices` for key `{key}` must be [start, end] pairs, got {sl} at index {idx}."
                ) from exc
            if end - start != 9:
                raise ValueError(
                    f"`pose9d_slices` for key `{key}` must have width 9, got [{start}, {end}]."
                )
            if start < 0 or end > action_tensor.shape[-1]:
                raise ValueError(
                    f"`pose9d_slices` [{start}, {end}] for key `{key}` out of bounds for dim {action_tensor.shape[-1]}."
                )
            pose = action_tensor[..., start:end]
            base_pose = self._get_base_frame(state_tensor)[..., start:end]
            transformed_pose = (
                self._absolute_to_relative_pose9d(pose, base_pose)
                if to_relative
                else self._relative_to_absolute_pose9d(pose, base_pose)
            )
            transformed[..., start:end] = transformed_pose

        batch["action"][key] = transformed

    def _get_base_frame(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor[..., self.base_frame_idx, :].unsqueeze(-2)

    def _pose9d_to_matrix(self, pose: torch.Tensor) -> torch.Tensor:
        assert pose.shape[-1] == 9, f"Pose9D shape must be (..., 9), but got {pose.shape}"
        position = pose[..., 0:3]
        rot6d = pose[..., 3:9]
        rotation = rotation_6d_to_matrix(rot6d)
        matrix = torch.zeros(pose.shape[:-1] + (4, 4), dtype=pose.dtype, device=pose.device)
        matrix[..., 0:3, 0:3] = rotation
        matrix[..., 0:3, 3] = position
        matrix[..., 3, 3] = 1
        return matrix

    def _matrix_to_pose9d(self, matrix: torch.Tensor) -> torch.Tensor:
        position = matrix[..., 0:3, 3] / matrix[..., 3, 3][..., None]
        rotation = matrix[..., 0:3, 0:3]
        rot6d = matrix_to_rotation_6d(rotation)
        return torch.cat([position, rot6d], dim=-1)

    def _absolute_to_relative_pose9d(self, pose: torch.Tensor, base_pose: torch.Tensor) -> torch.Tensor:
        pose_matrix = self._pose9d_to_matrix(pose)
        base_matrix = self._pose9d_to_matrix(base_pose)
        relative_matrix = torch.linalg.inv(base_matrix) @ pose_matrix
        return self._matrix_to_pose9d(relative_matrix)

    def _relative_to_absolute_pose9d(self, pose: torch.Tensor, base_pose: torch.Tensor) -> torch.Tensor:
        pose_matrix = self._pose9d_to_matrix(pose)
        base_matrix = self._pose9d_to_matrix(base_pose)
        absolute_matrix = base_matrix @ pose_matrix
        return self._matrix_to_pose9d(absolute_matrix)
