from typing import Any, Optional, Sequence, Union
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from lawa.utils.logging_config import get_logger

from .action_dit import ActionDiT
from .helpers.loader import load_wan22_ti2v_5b_components
from .mot import MoT
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

from .latent_action_dit import LatentActionDiT

logger = get_logger(__name__)

_LATENT_ACTION_PERTURBATION_ALIASES = {
    "": "none",
    "none": "none",
    "baseline": "none",
    "original": "none",
    "gaussian": "gaussian",
    "gaussian_noise": "gaussian",
    "noise": "gaussian",
    "zero": "zero",
    "zeros": "zero",
    "shuffle": "shuffle",
    "temporal_shuffle": "shuffle",
    "shuffle_t": "shuffle",
}


def _normalize_latent_action_perturbation(mode: Optional[str]) -> str:
    key = "none" if mode is None else str(mode).strip().lower().replace("-", "_")
    normalized = _LATENT_ACTION_PERTURBATION_ALIASES.get(key)
    if normalized is None:
        raise ValueError(
            "Unsupported `latent_action_perturbation`: "
            f"{mode!r}. Expected one of: none, gaussian, zero, shuffle."
        )
    return normalized


def _validate_latent_action_noise_std(value: float) -> float:
    noise_std = float(value)
    if not torch.isfinite(torch.tensor(noise_std)).item() or noise_std < 0.0:
        raise ValueError(
            f"`latent_action_noise_std` must be finite and non-negative, got {value!r}."
        )
    return noise_std


def _build_latent_action_perturbation(
    reference: torch.Tensor,
    mode: str,
    noise_std: float,
    seed: Optional[int],
    rand_device: str,
) -> Optional[torch.Tensor]:
    """Create one fixed perturbation per inference call for reproducible ablations."""
    if mode != "gaussian":
        return None
    perturbation_generator = None
    if seed is not None:
        perturbation_seed = (int(seed) + 1_000_003) % (2**63 - 1)
        perturbation_generator = torch.Generator(device=rand_device).manual_seed(
            perturbation_seed
        )
    return (
        torch.randn(
            tuple(reference.shape),
            generator=perturbation_generator,
            device=rand_device,
            dtype=torch.float32,
        )
        .to(device=reference.device, dtype=reference.dtype)
        .mul_(noise_std)
    )


def _build_latent_action_shuffle_indices(
    reference: torch.Tensor,
    mode: str,
    seed: Optional[int],
    rand_device: str,
) -> Optional[torch.Tensor]:
    """Build one fixed, reproducible permutation for the temporal T dimension."""
    if mode != "shuffle":
        return None
    if reference.ndim != 5:
        raise ValueError(
            "`shuffle` expects latent action shape [B,C,T,H,W], "
            f"got {tuple(reference.shape)}."
        )

    temporal_size = int(reference.shape[2])
    shuffle_generator = None
    if seed is not None:
        shuffle_seed = (int(seed) + 2_000_033) % (2**63 - 1)
        shuffle_generator = torch.Generator(device=rand_device).manual_seed(
            shuffle_seed
        )
    permutation = torch.randperm(
        temporal_size,
        generator=shuffle_generator,
        device=rand_device,
    )
    # Avoid the rare identity permutation so the requested ablation is never a no-op.
    if temporal_size > 1 and torch.equal(
        permutation,
        torch.arange(temporal_size, device=rand_device),
    ):
        permutation = permutation.roll(1)
    return permutation.to(device=reference.device)


def _apply_latent_action_perturbation(
    latent_action: torch.Tensor,
    mode: str,
    gaussian_perturbation: Optional[torch.Tensor],
    shuffle_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Perturb only the model-visible latent action, not the scheduler state itself."""
    if mode == "none":
        return latent_action
    if mode == "zero":
        return torch.zeros_like(latent_action)
    if mode == "gaussian":
        if gaussian_perturbation is None:
            raise RuntimeError("Gaussian latent-action perturbation was not initialized.")
        return latent_action + gaussian_perturbation
    if mode == "shuffle":
        if latent_action.ndim != 5:
            raise ValueError(
                "`shuffle` expects latent action shape [B,C,T,H,W], "
                f"got {tuple(latent_action.shape)}."
            )
        if (
            shuffle_indices is None
            or shuffle_indices.ndim != 1
            or shuffle_indices.numel() != latent_action.shape[2]
        ):
            raise RuntimeError(
                "Temporal latent-action shuffle indices were not initialized correctly."
            )
        return latent_action.index_select(2, shuffle_indices)
    raise AssertionError(f"Unhandled latent-action perturbation mode: {mode}")


class LAWALibero(torch.nn.Module):
    """MoT world model with video/action experts."""

    def __init__(
        self,
        video_expert,
        action_expert: ActionDiT,
        latent_action_expert: LatentActionDiT,
        mot: MoT,
        vae,
        laq,
        text_encoder=None,
        tokenizer=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        latent_action_train_shift: float = 5.0,
        latent_action_infer_shift: float = 5.0,
        latent_action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        loss_lambda_latent_action: float = 1.0,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.latent_action_expert = latent_action_expert
        self.mot = mot
        # Keep trainer compatibility: optimizer and freeze logic use `model.dit`.
        self.dit = self.mot

        self.vae = vae
        self.laq = laq
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError("`text_dim` is required when `text_encoder` is not loaded.")
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None

        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_train_shift,
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_infer_shift,
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_train_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )
        self.train_latent_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=latent_action_num_train_timesteps,
            shift=latent_action_train_shift,
        )
        self.infer_latent_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=latent_action_num_train_timesteps,
            shift=latent_action_infer_shift,
        )
        # Optional aliases for consistency with Wan22Core naming.
        self.train_scheduler = self.train_video_scheduler
        self.infer_scheduler = self.infer_video_scheduler

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_action = float(loss_lambda_action)
        self.loss_lambda_latent_action = float(loss_lambda_latent_action)

        self.to(self.device)

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        action_dit_config: dict[str, Any] | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        latent_action_train_shift: float = 5.0,
        latent_action_infer_shift: float = 5.0,
        latent_action_num_train_timesteps: int = 1000,
        laq_pretrained_path: str | None = None,
        laq_encode_deltas: bool = False,
        latent_action_dit_config: dict[str, Any] | None = None,
        latent_action_dit_pretrained_path: str | None = None,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        loss_lambda_latent_action: float = 1.0,
    ):
        if video_dit_config is None:
            raise ValueError("`video_dit_config` is required for LAWA.from_wan22_pretrained().")
        if "text_dim" not in video_dit_config:
            raise ValueError("`video_dit_config['text_dim']` is required for LAWA.")

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )
        
        from copy import deepcopy

        from laq.model.latent_action_quantization import LAQ
        from laq.configs.config import MODEL_CFG

        laq_cfg = deepcopy(MODEL_CFG)
        laq_cfg["use_lpips_loss"] = False
        laq_cfg["use_flow_loss"] = False
        laq_cfg["encode_deltas"] = bool(laq_encode_deltas)
        laq = LAQ(**laq_cfg)
        
        LAQ_CKPT = Path(laq_pretrained_path)
        laq.load_weights(LAQ_CKPT, map_location=device)

        video_expert = components.dit
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
        latent_action_expert = LatentActionDiT.from_pretrained(
            latent_action_dit_config=latent_action_dit_config,
            latent_action_dit_pretrained_path=latent_action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
        if int(action_expert.num_heads) != int(video_expert.num_heads):
            raise ValueError("ActionDiT `num_heads` must match video expert for MoT mixed attention.")
        if int(action_expert.attn_head_dim) != int(video_expert.attn_head_dim):
            raise ValueError("ActionDiT `attn_head_dim` must match video expert for MoT mixed attention.")
        if int(len(action_expert.blocks)) != int(len(video_expert.blocks)):
            raise ValueError("ActionDiT `num_layers` must match video expert.")

        mot = MoT(
            mixtures={"video": video_expert, "latent_action": latent_action_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            latent_action_expert=latent_action_expert,
            mot=mot,
            vae=components.vae,
            laq=laq,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            latent_action_train_shift=latent_action_train_shift,
            latent_action_infer_shift=latent_action_infer_shift,
            latent_action_num_train_timesteps=latent_action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            loss_lambda_latent_action=loss_lambda_latent_action
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "laq": laq_pretrained_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": (
                "SKIPPED_PRETRAIN" if skip_dit_load_from_pretrain else action_dit_pretrained_path
            ),
        }
        return model

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.mot.to(*args, **kwargs)
        if self.text_encoder is not None:
            self.text_encoder.to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        self.laq.to(*args, **kwargs)
        return self

    @staticmethod
    def _check_resize_height_width(height, width, num_frames):
        if height % 16 != 0:
            height = (height + 15) // 16 * 16
        if width % 16 != 0:
            width = (width + 15) // 16 * 16
        if num_frames % 4 != 1:
            num_frames = (num_frames + 3) // 4 * 4 + 1
        return height, width, num_frames

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError(
                "Prompt encoding requires loaded text encoder/tokenizer. "
                "Set `load_text_encoder=true` or provide precomputed `context/context_mask`."
            )
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        # FIXME: original implementation's zero padding is visible in cross-attn.
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        mask = torch.ones_like(mask)
        return prompt_emb.to(device=self.device), mask

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}")
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype) # [B, 1, D]
        proprio_mask = torch.ones((context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device)
        return (
            torch.cat([context, proprio_token], dim=1),
            torch.cat([context_mask, proprio_mask], dim=1),
        )

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        z = self.vae.encode(
            video_tensor,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        return z

    @torch.no_grad()
    def _encode_input_image_latents_tensor(self, input_image: torch.Tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        image = input_image.to(device=self.device)[0].unsqueeze(1)
        z = self.vae.encode([image], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        if isinstance(z, list):
            z = z[0].unsqueeze(0)
        return z

    def _decode_latents(self, latents, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        video_tensor = self.vae.decode(latents, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video_tensor = video_tensor.squeeze(0).detach().float().clamp(-1, 1)
        video_tensor = ((video_tensor + 1.0) * 127.5).to(torch.uint8).cpu()
        frames = []
        for t in range(video_tensor.shape[1]):
            frame = video_tensor[:, t].permute(1, 2, 0).numpy()
            frames.append(Image.fromarray(frame))
        return frames

    def build_inputs(self, sample, tiled: bool = False):
        video = sample["video"]
        if "context" not in sample or "context_mask" not in sample:
            raise ValueError(
                "LAWA training requires `sample['context']` and `sample['context_mask']`."
            )
        context = sample["context"]
        context_mask = sample["context_mask"]
        proprio = sample.get("proprio", None)
        if video.ndim != 5:
            raise ValueError(f"`sample['video']` must be 5D [B, 3, T, H, W], got shape {tuple(video.shape)}")
        if video.shape[1] != 3:
            raise ValueError(f"`sample['video']` channel dimension must be 3, got shape {tuple(video.shape)}")

        batch_size, _, num_frames, height, width = video.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"Video spatial dims must be multiples of 16, got H={height}, W={width}"
            )
        if num_frames % 4 != 1:
            raise ValueError(f"Video T must satisfy T % 4 == 1, got T={num_frames}")
        if num_frames <= 1:
            raise ValueError(f"Video T must be > 1 for action-conditioned training, got T={num_frames}")

        if "action" not in sample:
            raise ValueError("`sample['action']` is required for LAWA training.")

        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
        action_horizon = int(action.shape[1])
        if action_horizon % (num_frames - 1) != 0:
            raise ValueError(
                f"`sample['action']` temporal dimension must be divisible by video transitions ({num_frames - 1}), got {action_horizon}"
            )

        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['action_is_pad']` must be 2D [B, T], got shape {tuple(action_is_pad.shape)}"
                )
            if action_is_pad.shape[0] != batch_size or action_is_pad.shape[1] != action_horizon:
                raise ValueError(
                    "`sample['action_is_pad']` shape mismatch: "
                    f"got {tuple(action_is_pad.shape)} vs expected ({batch_size}, {action_horizon})"
                )
        action_dim_is_pad = sample.get("action_dim_is_pad", None)
        if action_dim_is_pad is not None:
            if action_dim_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['action_dim_is_pad']` must be 2D [B, D], got shape {tuple(action_dim_is_pad.shape)}"
                )
            if action_dim_is_pad.shape[0] != batch_size or action_dim_is_pad.shape[1] != action.shape[2]:
                raise ValueError(
                    "`sample['action_dim_is_pad']` shape mismatch: "
                    f"got {tuple(action_dim_is_pad.shape)} vs expected ({batch_size}, {action.shape[2]})"
                )

        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None:
            if image_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['image_is_pad']` must be 2D [B, T], got shape {tuple(image_is_pad.shape)}"
                )
            if image_is_pad.shape[0] != batch_size or image_is_pad.shape[1] != num_frames:
                raise ValueError(
                    "`sample['image_is_pad']` shape mismatch: "
                    f"got {tuple(image_is_pad.shape)} vs expected ({batch_size}, {num_frames})"
                )
        
        input_video = video.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        input_latents = self._encode_video_latents(input_video, tiled=tiled)
        
        laq_results = self.laq.inference(input_video.transpose(1,2).contiguous(), return_reconstructions=False, return_quantized_actions=True, return_quantized_actions_idxs=False)
        input_latent_actions = laq_results['quantized_actions'].permute(0,4,1,2,3).contiguous()

        first_frame_latents = None
        fuse_flag = False
        if getattr(self.video_expert, "fuse_vae_embedding_in_latents", False):
            first_frame_latents = input_latents[:, :, 0:1]
            fuse_flag = True

        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if self.proprio_encoder is not None:
            if proprio is None:
                raise ValueError("`sample['proprio']` is required when `proprio_dim` is enabled.")
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")
            if proprio.shape[2] != self.proprio_dim:
                raise ValueError(
                    f"`sample['proprio']` last dim must be {self.proprio_dim}, got {proprio.shape[2]}"
                )
            proprio = proprio[:, 0, :] # [B, D]
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
            )
        action = action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)

        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if action_dim_is_pad is not None:
            action_dim_is_pad = action_dim_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)

        return {
            "context": context,
            "context_mask": context_mask,
            "input_latents": input_latents,
            "first_frame_latents": first_frame_latents,
            "fuse_vae_embedding_in_latents": fuse_flag,
            "action": action,
            "action_is_pad": action_is_pad,
            "action_dim_is_pad": action_dim_is_pad,
            "image_is_pad": image_is_pad,
            "input_latent_actions": input_latent_actions,
        }

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        latent_action_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        # total_seq_len = video_seq_len + action_seq_len
        total_seq_len = video_seq_len + latent_action_seq_len + action_seq_len
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)

        # video -> video
        mask[:video_seq_len, :video_seq_len] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        
        v_end = video_seq_len
        la_end = video_seq_len + latent_action_seq_len
        
        # latent action ->  latent action
        if latent_action_seq_len > 0:
            mask[v_end:la_end, v_end:la_end] = True
        # action -> action
        if action_seq_len > 0:
            mask[la_end:, la_end:] = True
        # action -> first-frame video only
        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
        if latent_action_seq_len > 0 and first_frame_tokens > 0:
            mask[v_end:la_end, :first_frame_tokens] = True
        if action_seq_len > 0 and first_frame_tokens > 0:
            mask[la_end:, :first_frame_tokens] = True
        if action_seq_len > 0 and latent_action_seq_len > 0:
            mask[la_end:, v_end:la_end] = True
        return mask

    def _compute_video_loss_per_sample(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        include_initial_video_step: bool,
    ) -> torch.Tensor:
        video_loss_token = F.mse_loss(pred_video.float(), target_video.float(), reduction="none").mean(dim=(1, 3, 4))
        if image_is_pad is None:
            return video_loss_token.mean(dim=1)

        temporal_factor = int(self.vae.temporal_downsample_factor)
        if temporal_factor <= 0:
            raise ValueError(f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}.")
        if image_is_pad.shape[1] < 1:
            raise ValueError("`image_is_pad` must contain at least one frame.")
        if (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with video latent steps: "
                f"num_frames={image_is_pad.shape[1]}, temporal_downsample_factor={temporal_factor}."
            )

        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(image_is_pad.shape[0], -1, temporal_factor).all(dim=2)
        if include_initial_video_step:
            video_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        else:
            video_is_pad = latent_tail_is_pad

        if video_is_pad.shape[1] != video_loss_token.shape[1]:
            raise ValueError(
                "Video-loss mask shape mismatch: "
                f"mask steps={video_is_pad.shape[1]}, loss steps={video_loss_token.shape[1]}."
            )

        valid = (~video_is_pad).to(device=video_loss_token.device, dtype=video_loss_token.dtype)
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (video_loss_token * valid).sum(dim=1) / valid_sum

    @staticmethod
    def _compute_action_loss_per_sample(
        pred_action: torch.Tensor,
        target_action: torch.Tensor,
        action_is_pad: Optional[torch.Tensor],
        action_dim_is_pad: Optional[torch.Tensor],
    ) -> torch.Tensor:
        per_dim_loss = F.mse_loss(pred_action.float(), target_action.float(), reduction="none")
        valid = torch.ones_like(per_dim_loss, dtype=per_dim_loss.dtype)
        if action_is_pad is not None:
            valid = valid * (~action_is_pad).to(device=per_dim_loss.device, dtype=per_dim_loss.dtype).unsqueeze(-1)
        if action_dim_is_pad is not None:
            valid = valid * (~action_dim_is_pad).to(device=per_dim_loss.device, dtype=per_dim_loss.dtype).unsqueeze(1)
        valid_sum = valid.sum(dim=(1, 2)).clamp(min=1.0)
        return (per_dim_loss * valid).sum(dim=(1, 2)) / valid_sum
    
    @staticmethod
    def _compute_latent_action_loss_per_sample(
        pred_latent_action: torch.Tensor,
        target_latent_action: torch.Tensor,
        latent_action_is_pad: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        per_step_loss = F.mse_loss(
            pred_latent_action.float(), target_latent_action.float(), reduction="none"
        ).mean(dim=(1, 3, 4))

        if latent_action_is_pad is None:
            return per_step_loss.mean(dim=1)

        if latent_action_is_pad.ndim != 2:
            raise ValueError(
                f"`latent_action_is_pad` must be 2D [B, T], got shape {tuple(latent_action_is_pad.shape)}"
            )
        if latent_action_is_pad.shape[0] != per_step_loss.shape[0]:
            raise ValueError(
                f"Batch mismatch: pred batch={per_step_loss.shape[0]}, "
                f"latent_action_is_pad batch={latent_action_is_pad.shape[0]}"
            )
        if latent_action_is_pad.shape[1] != per_step_loss.shape[1]:
            raise ValueError(
                f"Temporal length mismatch: pred T={per_step_loss.shape[1]}, "
                f"latent_action_is_pad T={latent_action_is_pad.shape[1]}"
            )

        valid = (~latent_action_is_pad).to(
            device=per_step_loss.device, dtype=per_step_loss.dtype
        )
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (per_step_loss * valid).sum(dim=1) / valid_sum

    def training_loss(self, sample, tiled: bool = False):
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        action_dim_is_pad = inputs["action_dim_is_pad"]
        image_is_pad = inputs["image_is_pad"]
        input_latent_actions = inputs["input_latent_actions"]

        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        latents = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)

        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)
        
        noise_latent_actions = torch.randn_like(input_latent_actions)
        timestep_latent_actions = self.train_latent_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latent_actions.dtype
        )
        noisy_latent_actions = self.train_latent_action_scheduler.add_noise(input_latent_actions, noise_latent_actions, timestep_latent_actions)
        target_latent_actions = self.train_latent_action_scheduler.training_target(input_latent_actions, noise_latent_actions, timestep_latent_actions)

        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=action,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )

        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        
        latent_action_pre = self.latent_action_expert.pre_dit(
            latent_action=noisy_latent_actions,
            timestep=timestep_latent_actions,
            context=context,
            context_mask=context_mask,
        )

        video_tokens = video_pre["tokens"]
        action_tokens = action_pre["tokens"]
        latent_action_tokens = latent_action_pre["tokens"]

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_tokens.shape[1],
            latent_action_seq_len=latent_action_tokens.shape[1],
            action_seq_len=action_tokens.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_tokens.device,
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_tokens,
                "latent_action": latent_action_tokens,
                "action": action_tokens,
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "latent_action": latent_action_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "latent_action": {
                    "context": latent_action_pre["context"],
                    "mask": latent_action_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "latent_action": latent_action_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_latent_action = self.latent_action_expert.post_dit(tokens_out["latent_action"], latent_action_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        include_initial_video_step = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial_video_step,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        action_loss_per_sample = self._compute_action_loss_per_sample(
            pred_action=pred_action,
            target_action=target_action,
            action_is_pad=action_is_pad,
            action_dim_is_pad=action_dim_is_pad,
        )

        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
        )
        loss_action = (action_loss_per_sample * action_weight).mean()
        
        latent_action_loss_per_sample = self._compute_latent_action_loss_per_sample(
            pred_latent_action=pred_latent_action,
            target_latent_action=target_latent_actions,
        )
        latent_action_weight = self.train_latent_action_scheduler.training_weight(timestep_latent_actions).to(
            latent_action_loss_per_sample.device,
            dtype=latent_action_loss_per_sample.dtype,
        )
        loss_latent_action = (latent_action_loss_per_sample * latent_action_weight).mean()

        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action + self.loss_lambda_latent_action * loss_latent_action
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
            "loss_latent_action": self.loss_lambda_latent_action * float(loss_latent_action.detach().item())
        }
        return loss_total, loss_dict

    @torch.no_grad()
    def _predict_joint_noise(
        self,
        latents_video: torch.Tensor,
        latents_latent_action: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_latent_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        gt_action: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=gt_action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        latent_action_pre = self.latent_action_expert.pre_dit(
            latent_action=latents_latent_action,
            timestep=timestep_latent_action,
            context=context,
            context_mask=context_mask,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            latent_action_seq_len=latent_action_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )

        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "latent_action": latent_action_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "latent_action": latent_action_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "latent_action": {
                    "context": latent_action_pre["context"],
                    "mask": latent_action_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "latent_action": latent_action_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_latent_action = self.latent_action_expert.post_dit(tokens_out["latent_action"], latent_action_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_video, pred_latent_action, pred_action

    @torch.no_grad()
    def _predict_action_noise(
        self,
        first_frame_latents: torch.Tensor,
        latents_latent_action: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_latent_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
    ) -> torch.Tensor:
        timestep_video = torch.zeros_like(timestep_action, dtype=first_frame_latents.dtype, device=self.device)
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        latent_action_pre = self.latent_action_expert.pre_dit(
            latent_action=latents_latent_action,
            timestep=timestep_latent_action,
            context=context,
            context_mask=context_mask,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            latent_action_seq_len=latent_action_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "latent_action": latent_action_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "latent_action": latent_action_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "latent_action": {
                    "context": latent_action_pre["context"],
                    "mask": latent_action_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "latent_action": latent_action_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_action

    @torch.no_grad()
    def _predict_action_noise_with_cache(
        self,
        latents_latent_action: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_latent_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        capture_action_attention: bool = False,
        attention_last_n_layers: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[dict[str, Any]]]:
        latent_action_pre = self.latent_action_expert.pre_dit(
            latent_action=latents_latent_action,
            timestep=timestep_latent_action,
            context=context,
            context_mask=context_mask,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        mot_output = self.mot.forward_action_and_latent_action_with_video_cache(
            latent_action_tokens=latent_action_pre["tokens"],
            latent_action_freqs=latent_action_pre["freqs"],
            latent_action_t_mod=latent_action_pre["t_mod"],
            latent_action_context_payload={
                "context": latent_action_pre["context"],
                "mask": latent_action_pre["context_mask"],
            },
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload={
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            },
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
            capture_action_to_video_attention=capture_action_attention,
            attention_last_n_layers=attention_last_n_layers,
        )
        if capture_action_attention:
            updated_la_tokens, updated_action_tokens, attention_payload = mot_output
        else:
            updated_la_tokens, updated_action_tokens = mot_output
            attention_payload = None
        
        pred_latent_action = self.latent_action_expert.post_dit(updated_la_tokens, latent_action_pre)
        pred_action = self.action_expert.post_dit(updated_action_tokens, action_pre)
    
        return pred_latent_action, pred_action, attention_payload

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None, # NOTE: this is gt action for conditioning videos, not for action expert
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        test_action_with_infer_action: bool = True,
        latent_action_perturbation: str = "none",
        latent_action_noise_std: float = 1.0,
    ) -> dict[str, Any]:
        self.eval()
        latent_action_perturbation = _normalize_latent_action_perturbation(
            latent_action_perturbation
        )
        latent_action_noise_std = _validate_latent_action_noise_std(
            latent_action_noise_std
        )
        if test_action_with_infer_action:
            if seed is None:
                raise ValueError("`test_action_with_infer_action=True` requires non-null `seed`.")
            action_only_out = self.infer_action(
                prompt=prompt,
                input_image=input_image.clone(),
                action_horizon=action_horizon,
                context=context.clone() if context is not None else None,
                context_mask=context_mask.clone() if context_mask is not None else None,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
                tiled=tiled,
                proprio=proprio.clone() if proprio is not None else None,
                latent_action_perturbation=latent_action_perturbation,
                latent_action_noise_std=latent_action_noise_std,
            )["action"]
        
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, num_video_frames)
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if checked_t != num_video_frames:
            raise ValueError(
                f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}"
            )
        if action is not None:
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3 or action.shape[0] != 1 or action.shape[1] != action_horizon:
                # NOTE: This enforces action condition to have the same shape as action horizon to predict, which may be unnecessary
                raise ValueError(
                    f"`action` must have shape [1, T, a_dim] or [T, a_dim], got {tuple(action.shape)} with action_horizon={action_horizon}"
                )
            action = action.to(device=self.device, dtype=self.torch_dtype)
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        video_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latent_action_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        action_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn(
            (1, self.vae.model.z_dim, latent_t, latent_h, latent_w),
            generator=video_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_latent_action = torch.randn(
            (1, self.latent_action_expert.in_dim, 8, 4, 4),
            generator=latent_action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latent_action_gaussian_perturbation = _build_latent_action_perturbation(
            reference=latents_latent_action,
            mode=latent_action_perturbation,
            noise_std=latent_action_noise_std,
            seed=seed,
            rand_device=rand_device,
        )
        latent_action_shuffle_indices = _build_latent_action_shuffle_indices(
            reference=latents_latent_action,
            mode=latent_action_perturbation,
            seed=seed,
            rand_device=rand_device,
        )

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        latents_video[:, :, 0:1] = first_frame_latents.clone()
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_latent_action, infer_deltas_latent_action = self.infer_latent_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_latent_action.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        
        for step_t_video, step_delta_video, step_t_la, step_delta_la, step_t_action, step_delta_action in zip(
            infer_timesteps_video,
            infer_deltas_video,
            infer_timesteps_latent_action,
            infer_deltas_latent_action,
            infer_timesteps_action,
            infer_deltas_action,
        ):
            timestep_video = step_t_video.unsqueeze(0).to(dtype=latents_video.dtype, device=self.device)
            timestep_latent_action = step_t_la.unsqueeze(0).to(dtype=latents_latent_action.dtype, device=self.device)
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            model_latents_latent_action = _apply_latent_action_perturbation(
                latent_action=latents_latent_action,
                mode=latent_action_perturbation,
                gaussian_perturbation=latent_action_gaussian_perturbation,
                shuffle_indices=latent_action_shuffle_indices,
            )
            pred_video_posi, pred_latent_action_posi, pred_action_posi = self._predict_joint_noise(
                latents_video=latents_video,
                latents_latent_action=model_latents_latent_action,
                latents_action=latents_action,
                timestep_video=timestep_video,
                timestep_latent_action=timestep_latent_action,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                gt_action=action,
            )
            pred_video = pred_video_posi
            pred_latent_action = pred_latent_action_posi
            pred_action = pred_action_posi

            latents_video = self.infer_video_scheduler.step(pred_video, step_delta_video, latents_video)
            latents_latent_action = self.infer_latent_action_scheduler.step(pred_latent_action, step_delta_la, latents_latent_action)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
            latents_video[:, :, 0:1] = first_frame_latents.clone()

        latent_action_out = latents_latent_action[0].detach().to(device="cpu", dtype=torch.float32)
        action_out = latents_action[0].detach().to(device="cpu", dtype=torch.float32)
        if test_action_with_infer_action:
            if not torch.allclose(action_out, action_only_out, atol=1e-2, rtol=1e-2):
                max_abs_diff = (action_out - action_only_out).abs().max().item()
                logger.warning(
                    f"Action from infer_joint and infer_action differ with max abs diff {max_abs_diff:.6f}. "
                )

        return {
            "video": self._decode_latents(latents_video, tiled=tiled),
            "latent_action": latent_action_out,
            "action": action_out,
            "latent_action_perturbation": {
                "mode": latent_action_perturbation,
                "noise_std": latent_action_noise_std,
            },
        }

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        return_action_attention: bool = False,
        attention_last_n_layers: int = 1,
        latent_action_perturbation: str = "none",
        latent_action_noise_std: float = 1.0,
    ) -> dict[str, Any]:
        self.eval()
        latent_action_perturbation = _normalize_latent_action_perturbation(
            latent_action_perturbation
        )
        latent_action_noise_std = _validate_latent_action_noise_std(
            latent_action_noise_std
        )
        if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
            raise ValueError(
                "`infer_action` requires `video_attention_mask_mode='first_frame_causal'`."
            )

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)

        latents_latent_action = torch.randn(
            (1, self.latent_action_expert.in_dim, 8, 4, 4),  # NOTE: to be verified
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latent_action_gaussian_perturbation = _build_latent_action_perturbation(
            reference=latents_latent_action,
            mode=latent_action_perturbation,
            noise_std=latent_action_noise_std,
            seed=seed,
            rand_device=rand_device,
        )
        latent_action_shuffle_indices = _build_latent_action_shuffle_indices(
            reference=latents_latent_action,
            mode=latent_action_perturbation,
            seed=seed,
            rand_device=rand_device,
        )

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        timestep_video = torch.zeros(
            (first_frame_latents.shape[0],),
            dtype=first_frame_latents.dtype,
            device=self.device,
        )
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])

        # ---- Build mask for [video | latent_action | action] ----
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            latent_action_seq_len=latents_latent_action.shape[1],
            action_seq_len=latents_action.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        video_kv_cache = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
            capture_attention_rollout=return_action_attention,
        )

        infer_timesteps_la, infer_deltas_la = self.infer_latent_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_latent_action.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        num_denoising_steps = len(infer_timesteps_action)
        captured_attention = None
        for step_index, (
            step_t_la,
            step_delta_la,
            step_t_action,
            step_delta_action,
        ) in enumerate(
            zip(
                infer_timesteps_la,
                infer_deltas_la,
                infer_timesteps_action,
                infer_deltas_action,
            )
        ):
            timestep_latent_action = step_t_la.unsqueeze(0).to(dtype=latents_latent_action.dtype, device=self.device)
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            capture_this_step = bool(
                return_action_attention and step_index == num_denoising_steps - 1
            )
            model_latents_latent_action = _apply_latent_action_perturbation(
                latent_action=latents_latent_action,
                mode=latent_action_perturbation,
                gaussian_perturbation=latent_action_gaussian_perturbation,
                shuffle_indices=latent_action_shuffle_indices,
            )
            (
                pred_latent_action_posi,
                pred_action_posi,
                step_attention,
            ) = self._predict_action_noise_with_cache(
                latents_latent_action=model_latents_latent_action,
                latents_action=latents_action,
                timestep_latent_action=timestep_latent_action,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
                capture_action_attention=capture_this_step,
                attention_last_n_layers=attention_last_n_layers,
            )
            if step_attention is not None:
                captured_attention = step_attention
            pred_latent_action = pred_latent_action_posi
            pred_action = pred_action_posi

            latents_latent_action = self.infer_latent_action_scheduler.step(pred_latent_action, step_delta_la, latents_latent_action)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)

        result = {
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
            "latent_action_perturbation": {
                "mode": latent_action_perturbation,
                "noise_std": latent_action_noise_std,
            },
        }
        if return_action_attention:
            if captured_attention is None:
                raise RuntimeError(
                    "Action attention was requested but the final denoising step "
                    "did not return an attention payload."
                )
            grid_f, grid_h, grid_w = video_pre["meta"]["grid_size"]
            tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
            action_to_video = captured_attention["action_to_video"]
            direct_action_to_video = captured_attention.get(
                "direct_action_to_video", action_to_video
            )
            if action_to_video.shape[-1] < tokens_per_frame:
                raise RuntimeError(
                    "Captured video attention has fewer tokens than the first frame: "
                    f"attention={action_to_video.shape[-1]}, first_frame={tokens_per_frame}."
                )
            result["action_to_first_frame_attention"] = {
                "weights": action_to_video[0, :, :tokens_per_frame],
                "direct_weights": direct_action_to_video[
                    0, :, :tokens_per_frame
                ],
                "grid_size": (int(grid_h), int(grid_w)),
                "video_grid_size": (int(grid_f), int(grid_h), int(grid_w)),
                "layer_indices": captured_attention["layer_indices"],
                "uses_video_attention_rollout": bool(
                    captured_attention.get("uses_video_attention_rollout", False)
                ),
                "denoising_step_index": num_denoising_steps - 1,
                "num_denoising_steps": num_denoising_steps,
            }
        return result

    @torch.no_grad()
    def infer(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_frames: int,
        action: Optional[torch.Tensor] = None,
        action_horizon: Optional[int] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 5.0,
        action_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ):
        return self.infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_frames,
            action_horizon=action_horizon,
            action=action,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
        )

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        """Load a complete policy. Video-only initialization is not an eval checkpoint."""
        from lawa.utils.checkpoint import validate_state_dict

        payload = torch.load(path, map_location=self.device, weights_only=True)
        if not isinstance(payload, dict) or "mot" not in payload:
            raise ValueError(
                f"{path}: a complete policy checkpoint with `mot` is required; "
                "use from_wan22_pretrained for video-only initialization."
            )
        # Validate every component before mutating model parameters.
        validate_state_dict(self.mot, payload["mot"], label="policy mot")
        if self.proprio_encoder is not None:
            if "proprio_encoder" not in payload:
                raise ValueError(f"{path}: missing required proprio_encoder weights")
            validate_state_dict(
                self.proprio_encoder, payload["proprio_encoder"], label="proprio_encoder"
            )
        elif "proprio_encoder" in payload:
            raise ValueError(f"{path}: checkpoint proprio_encoder does not match this model")
        self.mot.load_state_dict(payload["mot"], strict=True)
        if self.proprio_encoder is not None:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
