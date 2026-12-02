import os
import torch
import torch.nn as nn
from typing import Any, Dict, Optional

from einops import rearrange

from lawa.utils.logging_config import get_logger

from .helpers.gradient import gradient_checkpoint_forward
from .wan_video_dit import (
    DiTBlock,
    Head,
    sinusoidal_embedding_1d,
    precompute_freqs_cis_3d,
)

logger = get_logger(__name__)


class LatentActionDiT(nn.Module):
    """
    DiT for 3D latent actions with shape [B, C, T, H, W].
    Uses 3D patch embedding, 3D RoPE, and unpatchify head similar to WanVideoDiT,
    while keeping the lightweight pre_dit/post_dit API of ActionDiT.
    """

    LATENT_ACTION_BACKBONE_SKIP_PREFIXES = ("patch_embedding.", "head.")
    LATENT_ACTION_BACKBONE_META_KEYS = (
        "hidden_dim",
        "ffn_dim",
        "num_layers",
        "num_heads",
        "attn_head_dim",
        "text_dim",
        "freq_dim",
        "eps",
        "in_dim",
        "out_dim",
    )

    def __init__(
        self,
        hidden_dim: int,
        in_dim: int,
        out_dim: int,
        ffn_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: tuple[int, int, int],
        num_heads: int,
        attn_head_dim: int,
        num_layers: int,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.ffn_dim = ffn_dim
        self.text_dim = text_dim
        self.freq_dim = freq_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        self.patch_size = patch_size if isinstance(patch_size, tuple) else tuple(patch_size)

        if num_heads <= 0:
            raise ValueError(f"`num_heads` must be > 0, got {num_heads}")
        if attn_head_dim <= 0:
            raise ValueError(f"`attn_head_dim` must be > 0, got {attn_head_dim}")
        if attn_head_dim % 2 != 0:
            raise ValueError(f"`attn_head_dim` must be even for RoPE, got {attn_head_dim}")

        # 3D patchify (video-like)
        self.patch_embedding = nn.Conv3d(
            in_dim, hidden_dim, kernel_size=self.patch_size, stride=self.patch_size
        )

        # Condition embeddings (same as ActionDiT / WanVideoDiT)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, hidden_dim * 6))

        # DiT blocks
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    hidden_dim=hidden_dim,
                    attn_head_dim=attn_head_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )

        # Head with modulation + unpatchify
        self.head = Head(hidden_dim, out_dim, self.patch_size, eps)

        # 3D RoPE cache (f, h, w)
        self.freqs = precompute_freqs_cis_3d(attn_head_dim)

        self.use_gradient_checkpointing = use_gradient_checkpointing

    @classmethod
    def backbone_key_set(cls, keys) -> set[str]:
        return {
            key
            for key in keys
            if not any(key.startswith(prefix) for prefix in cls.LATENT_ACTION_BACKBONE_SKIP_PREFIXES)
        }

    @classmethod
    def from_pretrained(
        cls,
        latent_action_dit_config: dict[str, Any],
        latent_action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> "LatentActionDiT":
        if latent_action_dit_config is None:
            raise ValueError("`latent_action_dit_config` is required for LatentActionDiT.from_pretrained().")
        if skip_dit_load_from_pretrain:
            logger.info(
                "Skipping LatentActionDiT pretrained load (`skip_dit_load_from_pretrain=True`); "
                "initializing latent action expert randomly and expecting checkpoint override."
            )
            return cls(**latent_action_dit_config).to(device=device, dtype=torch_dtype)
        if not latent_action_dit_pretrained_path:
            logger.info("No `latent_action_dit_pretrained_path` provided, initializing LatentActionDiT with random weights.")
            return cls(**latent_action_dit_config).to(device=device, dtype=torch_dtype)

        from pathlib import Path
        p = Path(latent_action_dit_pretrained_path)
        if not p.is_absolute():
            p = Path(__file__).resolve().parents[4] / p
        latent_action_dit_pretrained_path = str(p)
        if not os.path.isfile(latent_action_dit_pretrained_path):
            raise FileNotFoundError(
                f"`latent_action_dit_pretrained_path` does not exist: {latent_action_dit_pretrained_path}"
            )

        cfg = dict(latent_action_dit_config)
        expert = cls(**cfg).to(device=device, dtype=torch_dtype)
        state = expert.state_dict()
        expected_backbone_keys = cls.backbone_key_set(state.keys())

        payload = torch.load(latent_action_dit_pretrained_path, map_location="cpu")
        if not isinstance(payload, dict):
            raise ValueError(
                f"Invalid latent action backbone payload type from {latent_action_dit_pretrained_path}: {type(payload)}"
            )

        policy = payload.get("policy", {})
        if policy:
            logger.info(f"LatentActionDiT backbone payload policy: {policy}")

        meta = payload.get("meta")
        expected_meta = {
            "hidden_dim": int(cfg["hidden_dim"]),
            "ffn_dim": int(cfg["ffn_dim"]),
            "num_layers": int(cfg["num_layers"]),
            "num_heads": int(cfg["num_heads"]),
            "attn_head_dim": int(cfg["attn_head_dim"]),
            "text_dim": int(cfg["text_dim"]),
            "freq_dim": int(cfg["freq_dim"]),
            "eps": float(cfg["eps"]),
            "in_dim": int(cfg["in_dim"]),
            "out_dim": int(cfg["out_dim"]),
        }
        for key in cls.LATENT_ACTION_BACKBONE_META_KEYS:
            if key not in meta:
                raise ValueError(f"`meta.{key}` missing in {latent_action_dit_pretrained_path}")
            expected_value = expected_meta[key]
            got_value = meta[key]
            if key == "eps":
                if abs(float(got_value) - float(expected_value)) > 1e-12:
                    raise ValueError(
                        f"`meta.{key}` mismatch in {latent_action_dit_pretrained_path}: "
                        f"expected {expected_value}, got {got_value}"
                    )
            elif int(got_value) != int(expected_value):
                raise ValueError(
                    f"`meta.{key}` mismatch in {latent_action_dit_pretrained_path}: "
                    f"expected {expected_value}, got {got_value}"
                )

        backbone_state_dict = payload.get("backbone_state_dict")
        if not isinstance(backbone_state_dict, dict):
            raise ValueError(
                f"`backbone_state_dict` must be a dict in {latent_action_dit_pretrained_path}, "
                f"got {type(backbone_state_dict)}"
            )

        provided_keys = set(backbone_state_dict.keys())
        missing_keys = sorted(expected_backbone_keys - provided_keys)
        unexpected_keys = sorted(provided_keys - expected_backbone_keys)
        if missing_keys or unexpected_keys:
            raise ValueError(
                "Latent action backbone key mismatch in preprocessed payload. "
                f"missing={missing_keys[:10]}{'...' if len(missing_keys) > 10 else ''}, "
                f"unexpected={unexpected_keys[:10]}{'...' if len(unexpected_keys) > 10 else ''}"
            )

        merged_state = dict(state)
        for key in expected_backbone_keys:
            value = backbone_state_dict[key]
            if not isinstance(value, torch.Tensor):
                raise ValueError(
                    f"`backbone_state_dict[{key}]` must be torch.Tensor in {latent_action_dit_pretrained_path}, "
                    f"got {type(value)}"
                )
            target = merged_state[key]
            if tuple(value.shape) != tuple(target.shape):
                raise ValueError(
                    f"Shape mismatch for `{key}` in {latent_action_dit_pretrained_path}: "
                    f"expected {tuple(target.shape)}, got {tuple(value.shape)}"
                )
            merged_state[key] = value.to(device=target.device, dtype=target.dtype)

        expert.load_state_dict(merged_state, strict=True)
        logger.info(
            "Loaded LatentActionDiT backbone from %s (keys=%d; random_kept_prefixes=%s).",
            latent_action_dit_pretrained_path,
            len(expected_backbone_keys),
            list(cls.LATENT_ACTION_BACKBONE_SKIP_PREFIXES),
        )
        return expert.to(device=device, dtype=torch_dtype)

    def pre_dit(
        self,
        latent_action: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        if latent_action.ndim != 5:
            raise ValueError(
                f"`latent_action` must be 5D [B, C, T, H, W], got shape {tuple(latent_action.shape)}"
            )
        if latent_action.shape[1] != self.in_dim:
            raise ValueError(
                f"`latent_action` channel dim must be {self.in_dim}, got {latent_action.shape[1]}"
            )
        if timestep.ndim != 1:
            raise ValueError(f"`timestep` must be 1D [B] or [1], got shape {tuple(timestep.shape)}")
        if context.ndim != 3:
            raise ValueError(
                f"`context` must be 3D [B, L, D], got shape {tuple(context.shape)}"
            )

        batch_size = latent_action.shape[0]
        if context.shape[0] != batch_size:
            raise ValueError(
                f"Batch mismatch between latent_action and text context: {batch_size} vs {context.shape[0]}"
            )
        if timestep.shape[0] not in (1, batch_size):
            raise ValueError(
                f"`timestep` length must be 1 or batch_size({batch_size}), got {timestep.shape[0]}"
            )
        if timestep.shape[0] == 1 and batch_size > 1:
            if self.training:
                raise ValueError("During training, latent_action timestep length must match batch_size.")
            timestep = timestep.expand(batch_size)

        if context_mask is None:
            context_mask = torch.ones(
                (batch_size, context.shape[1]), dtype=torch.bool, device=context.device
            )
        else:
            if context_mask.ndim != 2:
                raise ValueError(f"`context_mask` must be 2D [B, L], got shape {tuple(context_mask.shape)}")
            if context_mask.shape[0] != batch_size or context_mask.shape[1] != context.shape[1]:
                raise ValueError(
                    f"`context_mask` shape must match `context` shape [B, L], got {tuple(context_mask.shape)} vs {tuple(context.shape)}"
                )

        # 3D patchify -> [B, hidden_dim, F, H, W]
        x = self.patch_embedding(latent_action)
        f, h, w = x.shape[2:]

        # Time embedding (shared across all tokens)
        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.hidden_dim))

        # Text embedding
        context_emb = self.text_embedding(context)
        seq_len = f * h * w
        context_attn_mask = context_mask.unsqueeze(1).expand(-1, seq_len, -1)

        # Flatten to token sequence
        tokens = rearrange(x, "b c f h w -> b (f h w) c").contiguous()

        # 3D RoPE frequencies
        freqs = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(seq_len, 1, -1).to(tokens.device)

        return {
            "tokens": tokens,
            "freqs": freqs,
            "t": t,                 # for Head modulation
            "t_mod": t_mod,         # for DiTBlock modulation
            "context": context_emb,
            "context_mask": context_attn_mask,
            "meta": {
                "batch_size": batch_size,
                "grid_size": (f, h, w),
            },
        }

    def post_dit(self, tokens: torch.Tensor, pre_state: Dict[str, Any]) -> torch.Tensor:
        f, h, w = pre_state["meta"]["grid_size"]
        t = pre_state["t"]
        # Head expects 3D t_mod [B, seq_len, hidden_dim] for per-token modulation.
        # Our pre_dit produces 2D t [B, hidden_dim]; unsqueeze to [B, 1, hidden_dim]
        # so all tokens share the same modulation via broadcasting.
        if t.ndim == 2:
            t = t.unsqueeze(1)  # [B, 1, hidden_dim]
        x = self.head(tokens, t)
        # Unpatchify to [B, out_dim, T, H, W]
        x = rearrange(
            x,
            'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
            f=f, h=h, w=w,
            x=self.patch_size[0], y=self.patch_size[1], z=self.patch_size[2]
        )
        return x

    def forward(
        self,
        latent_action: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pre_state = self.pre_dit(
            latent_action=latent_action,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
        )
        x = pre_state["tokens"]
        context = pre_state["context"]
        t_mod = pre_state["t_mod"]
        freqs = pre_state["freqs"]
        context_mask = pre_state["context_mask"]

        for block in self.blocks:
            if self.use_gradient_checkpointing:
                x = gradient_checkpoint_forward(
                    block,
                    self.use_gradient_checkpointing,
                    x,
                    context,
                    t_mod,
                    freqs,
                    context_mask=context_mask,
                )
            else:
                x = block(x, context, t_mod, freqs, context_mask=context_mask)

        return self.post_dit(x, pre_state)