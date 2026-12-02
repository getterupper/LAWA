from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .wan_video_dit import flash_attention, modulate, rope_apply
from lawa.utils.logging_config import get_logger

logger = get_logger(__name__)


class MoT(nn.Module):
    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
        mot_checkpoint_mixed_attn: bool = True,
    ):
        super().__init__()
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        if "video" not in mixtures or "action" not in mixtures:
            raise ValueError("`mixtures` must include both 'video' and 'action' experts.")

        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        self.mot_checkpoint_mixed_attn = mot_checkpoint_mixed_attn
        if mot_checkpoint_mixed_attn:
            logger.info("Using gradient checkpointing for mixture attention. This will save memory but use more computation.")

        first_expert = self.mixtures[self.expert_order[0]]
        self.num_layers = len(first_expert.blocks)
        self.num_heads = first_expert.num_heads
        self.attn_head_dim = first_expert.attn_head_dim

        for name in self.expert_order[1:]:
            expert = self.mixtures[name]
            if len(expert.blocks) != self.num_layers:
                raise ValueError(
                    f"All experts must have same number of layers; got {self.num_layers} and {len(expert.blocks)}"
                )
            if expert.num_heads != self.num_heads:
                raise ValueError(
                    f"All experts must have same num_heads; got {self.num_heads} and {expert.num_heads}"
                )
            if expert.attn_head_dim != self.attn_head_dim:
                raise ValueError(
                    "All experts must have same attn_head_dim; "
                    f"got {self.attn_head_dim} and {expert.attn_head_dim}"
                )
        
        logger.info(f"Initialized MoT with experts: {self.expert_order}, num_layers={self.num_layers}")
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(f"  Expert '{name}': num_params={sum(p.numel() for p in expert.parameters()) / 1e9:.2f} B")

    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        base_mod = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (base_mod + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            # means t_mod has separate modulation for each token, otherwise same modulation for all tokens in the block
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        return shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = attention_mask.to(device=q_cat.device)

        def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=attn_mask)

        if self.mot_checkpoint_mixed_attn and self.training:
            return torch.utils.checkpoint.checkpoint(
                _forward,
                q_cat,
                k_cat,
                v_cat,
                use_reentrant=False,
            )
        return _forward(q_cat, k_cat, v_cat)

    def _head_averaged_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Match SDPA and return float32 head-averaged probabilities on CPU."""
        if q.ndim != 3 or k.ndim != 3:
            raise ValueError(
                "Expected q/k [B,S,H*D], got "
                f"{tuple(q.shape)} and {tuple(k.shape)}."
            )
        if attention_mask.ndim != 2:
            raise ValueError(
                f"attention_mask must be [Q,K], got {tuple(attention_mask.shape)}."
            )
        if attention_mask.shape != (q.shape[1], k.shape[1]):
            raise ValueError(
                "attention_mask shape mismatch for attention capture: "
                f"mask={tuple(attention_mask.shape)}, expected="
                f"({q.shape[1]}, {k.shape[1]})."
            )

        batch_size, num_queries, hidden_dim = q.shape
        if hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"Attention hidden dim {hidden_dim} is not divisible by {self.num_heads} heads."
            )
        head_dim = hidden_dim // self.num_heads
        q_heads = q.reshape(
            batch_size, num_queries, self.num_heads, head_dim
        ).transpose(1, 2)
        k_heads = k.reshape(
            batch_size, k.shape[1], self.num_heads, head_dim
        ).transpose(1, 2)

        scores = torch.matmul(
            q_heads.to(dtype=torch.float32),
            k_heads.to(dtype=torch.float32).transpose(-2, -1),
        ) * (head_dim ** -0.5)
        mask = attention_mask.to(device=scores.device)
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(
                ~mask.unsqueeze(0).unsqueeze(0),
                torch.finfo(scores.dtype).min,
            )
        else:
            scores = scores + mask.to(dtype=scores.dtype).unsqueeze(0).unsqueeze(0)

        probabilities = torch.softmax(scores, dim=-1)
        return probabilities.mean(dim=1).detach().to(device="cpu", dtype=torch.float32)

    def _action_to_video_attention(
        self,
        q_action: torch.Tensor,
        k_all: torch.Tensor,
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        """Return direct action-query attention to the video-key prefix.

        The softmax denominator includes every permitted mixed key. The result
        therefore preserves the true probability mass allocated to vision.
        """
        if not 0 < int(video_seq_len) <= int(k_all.shape[1]):
            raise ValueError(
                f"video_seq_len must be in [1,{k_all.shape[1]}], got {video_seq_len}."
            )
        probabilities = self._head_averaged_attention(
            q=q_action,
            k=k_all,
            attention_mask=attention_mask,
        )
        return probabilities[..., :video_seq_len]

    def _update_video_attention_rollout(
        self,
        q_video: torch.Tensor,
        k_video: torch.Tensor,
        attention_mask: torch.Tensor,
        previous_rollout: torch.Tensor,
    ) -> torch.Tensor:
        """Propagate deep video tokens back to input patches via attention rollout."""
        attention = self._head_averaged_attention(
            q=q_video,
            k=k_video,
            attention_mask=attention_mask,
        )
        if attention.shape != previous_rollout.shape:
            raise ValueError(
                "Video attention/rollout shape mismatch: "
                f"attention={tuple(attention.shape)}, "
                f"rollout={tuple(previous_rollout.shape)}."
            )
        identity = torch.eye(
            attention.shape[-1], dtype=attention.dtype, device=attention.device
        ).unsqueeze(0)
        augmented = attention + identity
        augmented = augmented / augmented.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        previous_rollout = previous_rollout.to(
            device=augmented.device,
            dtype=augmented.dtype,
            non_blocking=True,
        )
        return torch.bmm(augmented, previous_rollout)

    @staticmethod
    def _apply_expert_post_block(
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))

        if context_payload is not None:
            context = context_payload.get("context")
            if context is not None:
                context_mask = context_payload.get("mask")
                if context_mask is not None and context_mask.dim() == 3:
                    context_mask = context_mask.unsqueeze(1)
                x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)

        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        x = block.gate(x, gate_mlp, block.ffn(mlp_input))
        return x

    def _build_expert_attention_io(
        self,
        expert,
        block,
        x: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
    ]:
        """Build per-expert attention tensors and post-block states.

        Args:
            expert: Expert module that owns this `block`; only used to read
                `use_gradient_checkpointing`.
            block: Transformer block for current layer (`expert.blocks[layer_idx]`).
            x: Current expert tokens, shape [B, S, D].
            freqs: RoPE frequencies aligned with token sequence, shape [S, 1, rope_dim].
            t_mod: Time modulation tensor for this expert/layer.

        Returns:
            q: Query after q-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            k: Key after k-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            v: Value after v-proj, shape [B, S, H*Dh].
            residual_x: Original input `x` for residual path in post block.
            gate_msa: Gating tensor for self-attention residual branch.
            shift_mlp: Shift tensor for MLP modulation.
            scale_mlp: Scale tensor for MLP modulation.
            gate_mlp: Gating tensor for MLP residual branch.
            use_gradient_checkpointing: Whether this expert enables checkpointing.
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._split_modulation(block, t_mod)
        attn_input = modulate(block.norm1(x), shift_msa, scale_msa)

        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)

        q = rope_apply(q, freqs, block.num_heads)
        k = rope_apply(k, freqs, block.num_heads)

        use_gradient_checkpointing = bool(getattr(expert, "use_gradient_checkpointing", False))
        return (
            q,
            k,
            v,
            x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
        )

    def _apply_post_with_optional_checkpoint(
        self,
        block,
        residual_x: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        use_gradient_checkpointing: bool,
        mixed_slice: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        """Apply post-attention computations, with optional checkpointing.

        Args:
            block: Transformer block for current layer.
            residual_x: Residual input tokens before attention update, shape [B, S, D].
            gate_msa: Gating tensor used after mixed self-attention.
            shift_mlp: Shift tensor for MLP input modulation.
            scale_mlp: Scale tensor for MLP input modulation.
            gate_mlp: Gating tensor used after MLP.
            use_gradient_checkpointing: If True and training, checkpoint this post block.
            mixed_slice: Mixed-attention output for this expert, shape [B, S, H*Dh].
            context_payload: Optional dict for cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, S, L] or [B, 1, S, L]

        Returns:
            Updated expert tokens after self-attn residual, optional cross-attn, and MLP.
        """
        def _post_fn(
            _mixed_slice: torch.Tensor,
            _x: torch.Tensor,
            _gate_msa: torch.Tensor,
            _shift_mlp: torch.Tensor,
            _scale_mlp: torch.Tensor,
            _gate_mlp: torch.Tensor,
            _block=block,
            _context_payload=context_payload,
        ) -> torch.Tensor:
            return self._apply_expert_post_block(
                block=_block,
                residual_x=_x,
                mixed_attn_out=_mixed_slice,
                gate_msa=_gate_msa,
                shift_mlp=_shift_mlp,
                scale_mlp=_scale_mlp,
                gate_mlp=_gate_mlp,
                context_payload=_context_payload,
            )

        if use_gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                _post_fn,
                mixed_slice,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_reentrant=False,
            )
        return _post_fn(
            mixed_slice,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        )

    def prefill_video_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        video_attention_mask: torch.Tensor,
        capture_attention_rollout: bool = False,
    ) -> list[dict[str, torch.Tensor]]:
        """Prefill video branch once and cache per-layer K/V for action denoising.

        Args:
            video_tokens: Video tokens before layer 0, shape [B, Sv, D].
            video_freqs: Video RoPE frequencies, shape [Sv, 1, rope_dim].
            video_t_mod: Video time modulation tensor.
            video_context_payload: Optional dict for video cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sv, L] or [B, 1, Sv, L]
            video_attention_mask: Video self-attention mask, shape [Sv, Sv].
            capture_attention_rollout: Store, for every layer, the standard
                residual-aware attention rollout from that layer's video input
                tokens back to the original input patches.

        Returns:
            Layer-wise cache list with length `num_layers`.
            Each entry contains:
                - `k`: video key tensor [B, Sv, H*Dh]
                - `v`: video value tensor [B, Sv, H*Dh]
        """
        if "video" not in self.mixtures:
            raise ValueError("MoT requires `video` expert for `prefill_video_cache`.")
        if video_attention_mask.ndim != 2:
            raise ValueError(
                f"`video_attention_mask` must be 2D [S,S], got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_attention_mask.shape[1]:
            raise ValueError(
                f"`video_attention_mask` must be square, got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_tokens.shape[1]:
            raise ValueError(
                "`video_attention_mask` seq length mismatch: "
                f"mask={video_attention_mask.shape[0]} vs tokens={video_tokens.shape[1]}"
            )

        expert = self.mixtures["video"]
        x = video_tokens
        kv_cache: list[dict[str, torch.Tensor]] = []
        if capture_attention_rollout:
            video_seq_len = int(video_tokens.shape[1])
            attention_rollout = torch.eye(
                video_seq_len,
                dtype=torch.float32,
                device=video_tokens.device,
            ).unsqueeze(0).expand(video_tokens.shape[0], -1, -1).clone()
        else:
            attention_rollout = None
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Build video Q/K/V from current layer input tokens.
            (
                q,
                k,
                v,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=video_freqs,
                t_mod=video_t_mod,
            )
            cache_entry = {"k": k, "v": v}
            if attention_rollout is not None:
                # Action layer `layer_idx` consumes the K/V built from this
                # layer's input video tokens, so retain rollout *before* the
                # current video self-attention update.
                cache_entry["input_attention_rollout"] = attention_rollout

            # Video prefill uses only video self-attention mask.
            mixed = self._mixed_attention(
                q_cat=q,
                k_cat=k,
                v_cat=v,
                attention_mask=video_attention_mask,
            )
            # Update video tokens for the next layer and persist current layer K/V.
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=video_context_payload,
            )
            kv_cache.append(cache_entry)
            if attention_rollout is not None:
                attention_rollout = self._update_video_attention_rollout(
                    q_video=q,
                    k_video=k,
                    attention_mask=video_attention_mask,
                    previous_rollout=attention_rollout,
                )
        return kv_cache

    def forward_action_with_video_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        capture_action_to_video_attention: bool = False,
        attention_last_n_layers: int = 1,
    ):
        """Run action branch with cached video K/V instead of recomputing video tokens.

        Args:
            action_tokens: Action tokens before layer 0, shape [B, Sa, D].
            action_freqs: Action RoPE frequencies, shape [Sa, 1, rope_dim].
            action_t_mod: Action time modulation tensor.
            action_context_payload: Optional dict for action cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sa, L] or [B, 1, Sa, L]
            video_kv_cache: Layer-wise cached video K/V from `prefill_video_cache`.
            attention_mask: Joint [video+action] mask, shape [Sv+Sa, Sv+Sa].
            video_seq_len: Video token count `Sv` in the joint sequence prefix.

        Returns:
            Updated action tokens after all layers, shape [B, Sa, D]. When
            capture is enabled, also returns the layer-averaged direct and
            rollout action-to-video attention payload.
        """
        if "action" not in self.mixtures:
            raise ValueError("MoT requires `action` expert for `forward_action_with_video_cache`.")
        if len(video_kv_cache) != self.num_layers:
            raise ValueError(
                f"`video_kv_cache` must contain {self.num_layers} layers, got {len(video_kv_cache)}."
            )
        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S,S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        action_seq_len = int(action_tokens.shape[1])
        total_seq_len = int(video_seq_len) + action_seq_len
        if attention_mask.shape[0] != total_seq_len:
            raise ValueError(
                "`attention_mask` seq length mismatch: "
                f"mask={attention_mask.shape[0]} vs expected_total={total_seq_len}"
            )
        # Use the action query rows from the joint [video+action] mask.
        action_attention_mask = attention_mask[video_seq_len:total_seq_len, :total_seq_len]

        if capture_action_to_video_attention:
            if attention_last_n_layers <= 0:
                raise ValueError(
                    "attention_last_n_layers must be positive when attention capture is enabled."
                )
            if attention_last_n_layers > self.num_layers:
                raise ValueError(
                    f"attention_last_n_layers={attention_last_n_layers} exceeds "
                    f"the model's {self.num_layers} layers."
                )
            first_capture_layer = self.num_layers - attention_last_n_layers
        else:
            first_capture_layer = self.num_layers
        captured_action_to_video = []
        captured_direct_action_to_video = []
        rollout_available_for_all_captured_layers = True

        expert = self.mixtures["action"]
        x = action_tokens
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Action query/key/value are still step-dependent and must be recomputed each step.
            (
                q_action,
                k_action,
                v_action,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=action_freqs,
                t_mod=action_t_mod,
            )
            layer_cache = video_kv_cache[layer_idx]
            if "k" not in layer_cache or "v" not in layer_cache:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` must contain `k` and `v`."
                )

            k_video = layer_cache["k"]
            v_video = layer_cache["v"]
            if k_video.shape[1] != video_seq_len or v_video.shape[1] != video_seq_len:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` seq len mismatch, expected {video_seq_len}."
                )

            # Mixed attention: action queries attend to cached video K/V plus current action K/V.
            k_cat = torch.cat([k_video, k_action], dim=1)
            v_cat = torch.cat([v_video, v_action], dim=1)
            if layer_idx >= first_capture_layer:
                direct_action_to_video = self._action_to_video_attention(
                    q_action=q_action,
                    k_all=k_cat,
                    attention_mask=action_attention_mask,
                    video_seq_len=video_seq_len,
                )
                captured_direct_action_to_video.append(direct_action_to_video)
                video_rollout = layer_cache.get("input_attention_rollout")
                if video_rollout is None:
                    rollout_available_for_all_captured_layers = False
                    action_to_input_video = direct_action_to_video
                else:
                    action_to_input_video = torch.bmm(
                        direct_action_to_video,
                        video_rollout.to(
                            device=direct_action_to_video.device,
                            dtype=direct_action_to_video.dtype,
                            non_blocking=True,
                        ),
                    )
                captured_action_to_video.append(action_to_input_video)

            mixed = self._mixed_attention(
                q_cat=q_action,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=action_attention_mask,
            )
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=action_context_payload,
            )
        if capture_action_to_video_attention:
            if not captured_action_to_video:
                raise RuntimeError("Attention capture was enabled but no layers were captured.")
            attention_payload = {
                "action_to_video": torch.stack(captured_action_to_video, dim=0).mean(dim=0),
                "direct_action_to_video": torch.stack(
                    captured_direct_action_to_video, dim=0
                ).mean(dim=0),
                "layer_indices": list(range(first_capture_layer, self.num_layers)),
                "uses_video_attention_rollout": rollout_available_for_all_captured_layers,
            }
            return x, attention_payload
        return x
    
    def forward_action_and_latent_action_with_video_cache(
        self,
        latent_action_tokens: torch.Tensor,
        latent_action_freqs: torch.Tensor,
        latent_action_t_mod: torch.Tensor,
        latent_action_context_payload: Optional[dict],
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        capture_action_to_video_attention: bool = False,
        attention_last_n_layers: int = 1,
    ):
        """Run LA and Action branches with cached video K/V.
        
        Attention rules:
        - LA attends to: [video (first frame only), LA self]
        - Action attends to: [video (first frame only), LA, Action self]
        """
        if "latent_action" not in self.mixtures:
            raise ValueError("MoT requires `latent_action` expert.")
        if "action" not in self.mixtures:
            raise ValueError("MoT requires `action` expert.")
        if len(video_kv_cache) != self.num_layers:
            raise ValueError(
                f"`video_kv_cache` must contain {self.num_layers} layers, got {len(video_kv_cache)}."
            )

        la_seq_len = int(latent_action_tokens.shape[1])
        action_seq_len = int(action_tokens.shape[1])
        total_seq_len = video_seq_len + la_seq_len + action_seq_len

        if attention_mask.shape[0] != total_seq_len:
            raise ValueError(
                f"`attention_mask` seq length mismatch: "
                f"mask={attention_mask.shape[0]} vs expected_total={total_seq_len}"
            )

        la_expert = self.mixtures["latent_action"]
        action_expert = self.mixtures["action"]

        if capture_action_to_video_attention:
            if attention_last_n_layers <= 0:
                raise ValueError(
                    "attention_last_n_layers must be positive when attention capture is enabled."
                )
            if attention_last_n_layers > self.num_layers:
                raise ValueError(
                    f"attention_last_n_layers={attention_last_n_layers} exceeds "
                    f"the model's {self.num_layers} layers."
                )
            first_capture_layer = self.num_layers - attention_last_n_layers
        else:
            first_capture_layer = self.num_layers
        captured_action_to_video = []
        captured_direct_action_to_video = []
        rollout_available_for_all_captured_layers = True

        x_la = latent_action_tokens
        x_action = action_tokens

        for layer_idx in range(self.num_layers):
            la_block = la_expert.blocks[layer_idx]
            action_block = action_expert.blocks[layer_idx]

            # ---- Latent Action: compute Q/K/V ----
            (
                q_la, k_la, v_la,
                residual_la, gate_msa_la, shift_mlp_la, scale_mlp_la, gate_mlp_la, use_ckpt_la
            ) = self._build_expert_attention_io(
                expert=la_expert, block=la_block, x=x_la,
                freqs=latent_action_freqs, t_mod=latent_action_t_mod,
            )

            # ---- Action: compute Q/K/V ----
            (
                q_action, k_action, v_action,
                residual_action, gate_msa_action, shift_mlp_action, scale_mlp_action, gate_mlp_action, use_ckpt_action
            ) = self._build_expert_attention_io(
                expert=action_expert, block=action_block, x=x_action,
                freqs=action_freqs, t_mod=action_t_mod,
            )

            layer_cache = video_kv_cache[layer_idx]
            if "k" not in layer_cache or "v" not in layer_cache:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` must contain `k` and `v`."
                )
            
            k_video = layer_cache["k"]
            v_video = layer_cache["v"]
            if k_video.shape[1] != video_seq_len or v_video.shape[1] != video_seq_len:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` seq len mismatch, expected {video_seq_len}."
                )

            # ---- Latent Action attention: [video] + [LA self] ----
            k_la_cat = torch.cat([k_video, k_la], dim=1)
            v_la_cat = torch.cat([v_video, v_la], dim=1)

            la_attention_mask = attention_mask[
                video_seq_len : video_seq_len + la_seq_len,
                : video_seq_len + la_seq_len
            ]

            mixed_la = self._mixed_attention(
                q_cat=q_la, k_cat=k_la_cat, v_cat=v_la_cat,
                attention_mask=la_attention_mask,
            )
            x_la = self._apply_post_with_optional_checkpoint(
                block=la_block, residual_x=residual_la,
                gate_msa=gate_msa_la, shift_mlp=shift_mlp_la,
                scale_mlp=scale_mlp_la, gate_mlp=gate_mlp_la,
                use_gradient_checkpointing=use_ckpt_la,
                mixed_slice=mixed_la,
                context_payload=latent_action_context_payload,
            )

            # ---- Action attention: [video] + [LA] + [Action self] ----
            k_action_cat = torch.cat([k_video, k_la, k_action], dim=1)
            v_action_cat = torch.cat([v_video, v_la, v_action], dim=1)

            action_attention_mask = attention_mask[
                video_seq_len + la_seq_len :,
                :
            ]

            if layer_idx >= first_capture_layer:
                direct_action_to_video = self._action_to_video_attention(
                    q_action=q_action,
                    k_all=k_action_cat,
                    attention_mask=action_attention_mask,
                    video_seq_len=video_seq_len,
                )
                captured_direct_action_to_video.append(direct_action_to_video)
                video_rollout = layer_cache.get("input_attention_rollout")
                if video_rollout is None:
                    rollout_available_for_all_captured_layers = False
                    action_to_input_video = direct_action_to_video
                else:
                    action_to_input_video = torch.bmm(
                        direct_action_to_video,
                        video_rollout.to(
                            device=direct_action_to_video.device,
                            dtype=direct_action_to_video.dtype,
                            non_blocking=True,
                        ),
                    )
                captured_action_to_video.append(action_to_input_video)

            mixed_action = self._mixed_attention(
                q_cat=q_action, k_cat=k_action_cat, v_cat=v_action_cat,
                attention_mask=action_attention_mask,
            )
            x_action = self._apply_post_with_optional_checkpoint(
                block=action_block, residual_x=residual_action,
                gate_msa=gate_msa_action, shift_mlp=shift_mlp_action,
                scale_mlp=scale_mlp_action, gate_mlp=gate_mlp_action,
                use_gradient_checkpointing=use_ckpt_action,
                mixed_slice=mixed_action,
                context_payload=action_context_payload,
            )

        if capture_action_to_video_attention:
            if not captured_action_to_video:
                raise RuntimeError("Attention capture was enabled but no layers were captured.")
            attention_payload = {
                "action_to_video": torch.stack(captured_action_to_video, dim=0).mean(dim=0),
                "direct_action_to_video": torch.stack(
                    captured_direct_action_to_video, dim=0
                ).mean(dim=0),
                "layer_indices": list(range(first_capture_layer, self.num_layers)),
                "uses_video_attention_rollout": rollout_available_for_all_captured_layers,
            }
            return x_la, x_action, attention_payload
        return x_la, x_action

    def forward(
        self,
        embeds_all: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
    ):
        missing = [k for k in self.expert_order if k not in embeds_all]
        if missing:
            raise ValueError(f"Missing expert tokens for {missing}")
        missing = [k for k in self.expert_order if k not in freqs_all]
        if missing:
            raise ValueError(f"Missing expert freqs for {missing}")
        missing = [k for k in self.expert_order if k not in t_mod_all]
        if missing:
            raise ValueError(f"Missing expert t_mod for {missing}")

        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S, S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        tokens_all = {k: v for k, v in embeds_all.items()}

        for layer_idx in range(self.num_layers):
            q_chunks = []
            k_chunks = []
            v_chunks = []
            cached = {}
            seq_lens = []

            for name in self.expert_order:
                expert = self.mixtures[name]
                block = expert.blocks[layer_idx]
                x = tokens_all[name]
                freqs = freqs_all[name]
                t_mod = t_mod_all[name]

                (
                    q,
                    k,
                    v,
                    residual_x,
                    gate_msa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                    use_gradient_checkpointing,
                ) = self._build_expert_attention_io(
                    expert=expert,
                    block=block,
                    x=x,
                    freqs=freqs,
                    t_mod=t_mod,
                )

                q_chunks.append(q)
                k_chunks.append(k)
                v_chunks.append(v)
                seq_lens.append(x.shape[1])
                cached[name] = {
                    "block": block,
                    "residual_x": residual_x,
                    "gate_msa": gate_msa,
                    "shift_mlp": shift_mlp,
                    "scale_mlp": scale_mlp,
                    "gate_mlp": gate_mlp,
                    "use_gradient_checkpointing": use_gradient_checkpointing,
                }

            # 3. concat all tokens for mixed attention
            q_cat = torch.cat(q_chunks, dim=1)
            k_cat = torch.cat(k_chunks, dim=1)
            v_cat = torch.cat(v_chunks, dim=1)

            total_seq = q_cat.shape[1]
            if attention_mask.shape[0] != total_seq:
                raise ValueError(
                    "Attention mask seq length mismatch: "
                    f"mask={attention_mask.shape[0]} vs tokens={total_seq}"
                )

            mixed = self._mixed_attention(q_cat=q_cat, k_cat=k_cat, v_cat=v_cat, attention_mask=attention_mask)

            start = 0
            for name, seq_len in zip(self.expert_order, seq_lens):
                # 4. split mixed attention output and apply post-attention blocks for each expert
                end = start + seq_len
                mixed_slice = mixed[:, start:end, :]
                cached_expert = cached[name]
                block = cached_expert["block"]
                context_payload = context_all.get(name)

                updated_tokens = self._apply_post_with_optional_checkpoint(
                    block=block,
                    residual_x=cached_expert["residual_x"],
                    gate_msa=cached_expert["gate_msa"],
                    shift_mlp=cached_expert["shift_mlp"],
                    scale_mlp=cached_expert["scale_mlp"],
                    gate_mlp=cached_expert["gate_mlp"],
                    use_gradient_checkpointing=cached_expert["use_gradient_checkpointing"],
                    mixed_slice=mixed_slice,
                    context_payload=context_payload,
                )

                tokens_all[name] = updated_tokens
                start = end

        return tokens_all
