from __future__ import annotations

import math
import os

import torch
import torch.utils.checkpoint as cp
from transformers import GenerationMixin
from transformers.utils import logging

from wall_x.model.qact.qwen3_5.runtime.action.layout import (
    TwoExpertLayout,
    prepare_two_expert_layout,
)
from wall_x.model.qact.qwen3_5.runtime.action.moe import SparseMoeBlock, TokenTypeRouter
from wall_x.model.qact.qwen3_5.runtime.action.processor import ActionProcessor
from wall_x.model.qact.qwen3_5.runtime.ops.attention_mask import (
    pack_block_bounds,
    update_joint_attention_flash_mask,
    update_joint_attention_flash_mask_packed,
    update_joint_attention_mask_2d,
    update_joint_attention_mask_2d_packed,
    update_position_ids,
    update_position_ids_packed,
)
from wall_x.utils.constant import is_action_dataset_name

A2L_VQA_DATASET_NAME = "x2_multimodal_from_action_caption"

logger = logging.get_logger(__name__)


class ActionModelMixMin:
    action_preprocessor: ActionProcessor
    router: "TokenTypeRouter"
    moe: "SparseMoeBlock"

    def __init__(self, config, action_preprocessor, router, moe):
        self.config = config
        self.action_preprocessor = action_preprocessor
        self.router = router
        self.moe = moe
        self._mot_opt_warned = False

    def set_normalizer(self, normalizer_action, normalizer_propri):
        if hasattr(self, "action_preprocessor"):
            self.action_preprocessor.set_normalizer(
                normalizer_action, normalizer_propri
            )
        else:
            logger.warning(
                "ActionModelMixMin.set_normalizer is called but action_preprocessor is not set"
            )

    def _apply_mlp_moe(
        self,
        hidden_states,
        token_types,
        action_starts=None,
        action_ends=None,
        expert_segments=None,
        two_expert_layout: TwoExpertLayout = None,
    ):
        if self.config.mlp_moe:
            hidden_states = self.moe(
                hidden_states,
                token_types,
                action_starts,
                action_ends,
                expert_segments,
                two_expert_layout,
            )
        else:
            hidden_states = self.mlp(hidden_states)
        return hidden_states

    def _apply_norm_moe(
        self,
        hidden_states,
        token_types,
        adarms_conds,
        norms,
        norm,
        action_starts=None,
        action_ends=None,
        expert_segments=None,
        two_expert_layout: TwoExpertLayout = None,
        use_selective_recompute=False,
    ):
        """
        MoE-aware LayerNorm with optional selective activation recomputation.

        Only activation math is recomputed. No GEMM is recomputed.
        Safe for FSDP (use_reentrant=False).
        """
        gate = None
        gate_mask = None
        if self.config.norm_moe:
            if self.config.mot_opt:
                new_hidden_states = torch.zeros_like(hidden_states)
                (batch_size, seq_length) = token_types.shape
                if two_expert_layout is None:
                    two_expert_layout = prepare_two_expert_layout(
                        token_types,
                        batch_size=batch_size,
                        seq_length=seq_length,
                        action_starts=action_starts,
                        action_ends=action_ends,
                        device=hidden_states.device,
                    )
                expert_segments = two_expert_layout.expert_segments
                for expert_idx, expert_norm in enumerate(norms):
                    (start, end) = expert_segments[expert_idx]
                    if start == end:
                        continue
                    dim_input = self.config.dim_inputs[expert_idx]
                    selected = hidden_states[start:end]
                    if self.config.use_adarms and expert_idx == 1:
                        action_horizon = _adarms_horizon(
                            self.config, adarms_conds[expert_idx]
                        )
                        selected = selected.view(-1, action_horizon, selected.shape[-1])
                        input_slice = selected[:, :, :dim_input]
                        cond = adarms_conds[expert_idx]
                    else:
                        input_slice = selected[:, :dim_input]
                        cond = adarms_conds[expert_idx]
                    if use_selective_recompute:

                        def norm_chunk(t_x, t_cond, expert_norm=expert_norm):
                            if t_cond is None or (
                                isinstance(t_cond, torch.Tensor) and t_cond.numel() == 0
                            ):
                                (out, _) = expert_norm(t_x)
                            else:
                                (out, _) = expert_norm(t_x, t_cond)
                            return out

                        cond_for_cp = (
                            cond
                            if cond is not None
                            else torch.empty(0, device=input_slice.device)
                        )
                        processed = cp.checkpoint(
                            norm_chunk, input_slice, cond_for_cp, use_reentrant=False
                        )
                    else:
                        (processed, gate) = expert_norm(input_slice, cond)
                    if self.config.use_adarms and expert_idx == 1:
                        processed = processed.view(-1, dim_input)
                    new_hidden_states[start:end, :dim_input] = processed.to(
                        hidden_states.dtype
                    )
                hidden_states = new_hidden_states
            else:
                new_hidden_states = torch.zeros_like(hidden_states)
                (B, S, D) = hidden_states.shape
                for expert_idx, expert_norm in enumerate(norms):
                    mask = token_types == expert_idx
                    if mask.sum() == 0:
                        continue
                    dim_input = self.config.dim_inputs[expert_idx]
                    selected = hidden_states[mask]
                    if self.config.use_adarms and expert_idx == 1:
                        action_horizon = _adarms_horizon(
                            self.config, adarms_conds[expert_idx]
                        )
                        gate_mask = mask
                        selected = selected.view(-1, action_horizon, selected.shape[-1])
                        input_slice = selected[:, :, :dim_input]
                        cond = adarms_conds[expert_idx]
                    else:
                        input_slice = selected[:, :dim_input]
                        cond = adarms_conds[expert_idx]
                    if use_selective_recompute:

                        def norm_chunk(t_x, t_cond, expert_norm=expert_norm):
                            if t_cond is None or (
                                isinstance(t_cond, torch.Tensor) and t_cond.numel() == 0
                            ):
                                (out, _) = expert_norm(t_x)
                            else:
                                (out, _) = expert_norm(t_x, t_cond)
                            return out

                        cond_for_cp = (
                            cond
                            if cond is not None
                            else torch.empty(0, device=input_slice.device)
                        )
                        processed = cp.checkpoint(
                            norm_chunk, input_slice, cond_for_cp, use_reentrant=False
                        )
                    else:
                        (processed, gate) = expert_norm(input_slice, cond)
                    if self.config.use_adarms and expert_idx == 1:
                        processed = processed.view(-1, dim_input)
                    (b_id, s_id) = torch.where(mask)
                    new_hidden_states[b_id, s_id, :dim_input] = processed.to(
                        hidden_states.dtype
                    )
                hidden_states = new_hidden_states
        else:

            def norm_chunk_shared(t_x, dummy, norm_module=norm):
                (out, _) = norm_module(t_x)
                return out

            if use_selective_recompute:
                dummy = torch.empty(0, device=hidden_states.device)
                hidden_states = cp.checkpoint(
                    norm_chunk_shared, hidden_states, dummy, use_reentrant=False
                )
            else:
                (hidden_states, gate) = norm(hidden_states)
        return (hidden_states, gate, gate_mask)

    def _gated_residual(
        self,
        x,
        y,
        gate,
        token_types=None,
        action_starts=None,
        action_ends=None,
        expert_segments=None,
        two_expert_layout: TwoExpertLayout = None,
    ):
        """
        Applies gated residual connection with optional gate parameter.

        Args:
            x: Input tensor (residual)
            y: Output tensor to be added
            gate: Optional gate tensor to modulate the addition

        Returns:
            x + y if gate is None, otherwise x + y * gate
        """
        if x is None and y is None:
            return None
        if x is None or y is None:
            return x if x is not None else y
        if gate is None:
            return x + y
        new_y = y.clone()
        if self.config.mot_opt:
            if two_expert_layout is None:
                if token_types is None:
                    raise ValueError(
                        "token_types or two_expert_layout must be provided for mot_opt gated residual"
                    )
                (batch_size, seq_length) = token_types.shape
                two_expert_layout = prepare_two_expert_layout(
                    token_types,
                    batch_size=batch_size,
                    seq_length=seq_length,
                    action_starts=action_starts,
                    action_ends=action_ends,
                    device=y.device,
                )
            (_, action_segment) = two_expert_layout.expert_segments
            (start, end) = action_segment
            selected_y = y[start:end]
        else:
            if token_types is None:
                raise ValueError("token_types must be provided for gated residual")
            action_mask = token_types == 1
            selected_y = y[action_mask]
        action_horizon = (
            gate.shape[1]
            if isinstance(gate, torch.Tensor)
            and gate.dim() == 3
            and (gate.shape[1] > 1)
            else self.config.action_horizon_flow
        )
        selected_y = selected_y.view(-1, action_horizon, selected_y.shape[-1])[
            :, :, : self.config.dim_inputs[1]
        ]
        selected_y = selected_y.to(torch.float32) * gate
        selected_y = selected_y.view(-1, self.config.dim_inputs[1]).to(new_y.dtype)
        if self.config.mot_opt:
            new_y[start:end, : self.config.dim_inputs[1]] = selected_y
        else:
            new_y[action_mask, : self.config.dim_inputs[1]] = selected_y
        return x + new_y

    def scatter_proprioception_embeddings(
        self, input_ids, inputs_embeds, proprioception, dataset_names, agent_pos_mask
    ):
        use_state_string_representation = getattr(
            self.config, "use_state_string_representation", False
        )
        if proprioception is not None and (not use_state_string_representation):
            proprioception = proprioception.to(inputs_embeds.device).to(
                inputs_embeds.dtype
            )
            agent_pos_mask = agent_pos_mask.to(inputs_embeds.device).to(
                inputs_embeds.dtype
            )
            proprioception = self.action_preprocessor.proprioception_proj(
                proprioception,
                dataset_names,
                agent_pos_mask,
                use_history=proprioception.shape[1] > 1,
            )
            mask = input_ids == self.action_token_id_set["propri_token_id"]
            mask_unsqueezed = mask.unsqueeze(-1)
            mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
            proprioception_mask = mask_expanded.to(inputs_embeds.device)
            proprioception = proprioception.to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            inputs_embeds = inputs_embeds.masked_scatter(
                proprioception_mask, proprioception
            )
        return inputs_embeds

    def scatter_flow_action_embeddings(
        self,
        input_ids,
        inputs_embeds,
        action_chunk,
        dataset_names,
        sample_time,
        dof_mask,
    ):
        if not self.config.use_flow_action_expert:
            return (inputs_embeds, None, None)
        (adarms_cond, flow) = (None, None)
        if action_chunk is not None:
            action_chunk = action_chunk.to(inputs_embeds.device)
            dof_mask = dof_mask.to(inputs_embeds.device)
            (noisy_action_emb, flow, adarms_cond) = self.action_preprocessor(
                action_chunk, dataset_names, sample_time, dof_mask
            )
            mask = input_ids == self.action_token_id_set["action_token_id"]
            mask_unsqueezed = mask.unsqueeze(-1)
            mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
            action_mask = mask_expanded.to(inputs_embeds.device)
            noisy_action_emb = noisy_action_emb.to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            inputs_embeds = inputs_embeds.masked_scatter(action_mask, noisy_action_emb)
        return (inputs_embeds, flow, adarms_cond)

    @staticmethod
    def _update_position_ids(
        position_ids, moe_token_types, positional_masks, pack_seq_lens=None
    ):
        if pack_seq_lens is not None:
            return update_position_ids_packed(
                position_ids, moe_token_types, positional_masks, pack_seq_lens
            )
        return update_position_ids(position_ids, moe_token_types, positional_masks)

    def _update_joint_attention_mask_2d(
        self, attention_mask, moe_token_types, positional_masks, pack_seq_lens=None
    ):
        if pack_seq_lens is not None:
            reference = (
                moe_token_types if moe_token_types is not None else attention_mask
            )
            (starts, ends) = pack_block_bounds(
                pack_seq_lens, reference.shape[1], reference.device
            )
            return update_joint_attention_mask_2d_packed(
                attention_mask,
                moe_token_types,
                positional_masks,
                starts,
                ends,
                causal_action_attention_mask=self.config.causal_action_attention_mask,
            )
        return update_joint_attention_mask_2d(
            attention_mask,
            moe_token_types,
            positional_masks,
            causal_action_attention_mask=self.config.causal_action_attention_mask,
        )

    def _update_joint_attention_flash_mask(
        self,
        attention_mask,
        moe_token_types,
        positional_masks,
        debug=False,
        batch_size=None,
        seq_len=None,
        device=None,
        pack_seq_lens=None,
    ):
        if pack_seq_lens is not None:
            (starts, ends) = pack_block_bounds(pack_seq_lens, seq_len, device)
            return update_joint_attention_flash_mask_packed(
                attention_mask,
                moe_token_types,
                positional_masks,
                starts,
                ends,
                causal_action_attention_mask=self.config.causal_action_attention_mask,
                debug=debug,
                batch_size=batch_size,
                seq_len=seq_len,
                device=device,
            )
        return update_joint_attention_flash_mask(
            attention_mask,
            moe_token_types,
            positional_masks,
            causal_action_attention_mask=self.config.causal_action_attention_mask,
            debug=debug,
            batch_size=batch_size,
            seq_len=seq_len,
            device=device,
        )


class ActionGenerationMixin(GenerationMixin):
    action_preprocessor: ActionProcessor

    def to_bfloat16_for_selected_params(self, fsdp_plugin=None, accelerator=None):
        for name, param in self.named_parameters():
            if any(
                (
                    k in name
                    for k in (
                        "input_layernorm",
                        "post_attention_layernorm",
                        "model.norm",
                        "pos_embed",
                        "action_preprocessor",
                        "action_processor",
                    )
                )
            ):
                param.data = param.data.to(torch.float32)
            else:
                param.data = param.data.to(torch.bfloat16)
        return self

    def define_action_token_id(self):
        if self.processor is not None:
            action_token_list = []
            if self.tokenizer_mixin is not None:
                action_token_list = self.tokenizer_mixin.get_action_token_list(
                    self.processor
                )
            action_token_id = self.processor.tokenizer.convert_tokens_to_ids(
                "<|action|>"
            )
            propri_token_id = self.processor.tokenizer.convert_tokens_to_ids(
                "<|propri|>"
            )
            self.action_token_id_set = {
                "action_token_list": action_token_list,
                "propri_token_id": propri_token_id,
                "action_token_id": action_token_id,
            }

    def should_compute_ar_loss(self, labels) -> bool:
        """Return whether this batch should materialize AR logits and CE loss."""
        return (
            labels is not None
            and float(getattr(self.config, "ar_loss_weight", 1.0)) != 0.0
        )

    @staticmethod
    def _weighted_ar_ce_loss(
        valid_ce: torch.Tensor,
        token_is_action: torch.Tensor,
        ar_action_loss_weight: float,
        ar_reduction_mode: str = "separate_mean",
    ) -> torch.Tensor:
        """Compute weighted CE across multimodal and AR-action tokens.

        ``separate_mean`` (default): averages multimodal/VQA and AR-action tokens
        within their own subsets (``mm_ce + ar_action_loss_weight * act_ce``).
        ``same_pool`` (TR-062 165k aligned): averages ``valid_ce * w`` over one
        joint token pool of all valid AR tokens.
        """
        token_is_action = token_is_action.to(device=valid_ce.device, dtype=torch.bool)
        if ar_reduction_mode == "same_pool":
            if valid_ce.numel() == 0:
                return valid_ce.sum() * 0.0
            w = torch.where(
                token_is_action,
                valid_ce.new_full((), float(ar_action_loss_weight)),
                valid_ce.new_ones(()),
            )
            return (valid_ce * w).mean()
        if ar_reduction_mode != "separate_mean":
            raise ValueError(
                f"Unsupported ar_reduction_mode={ar_reduction_mode!r}; "
                "expected separate_mean or same_pool"
            )
        mm_mask = ~token_is_action
        has_mm = bool(mm_mask.any())
        has_act = bool(token_is_action.any())
        zero_anchor = valid_ce.sum() * 0.0
        if not has_mm and not has_act:
            return zero_anchor
        mm_ce = valid_ce[mm_mask].mean() if has_mm else zero_anchor
        if not has_act or ar_action_loss_weight == 0.0:
            return mm_ce + zero_anchor
        act_ce = valid_ce[token_is_action].mean()
        return mm_ce + ar_action_loss_weight * act_ce

    @staticmethod
    def _resolve_packed_cu_seqlens(cu_seqlens, pack_seq_lens, device) -> torch.Tensor:
        if cu_seqlens is not None:
            cu = (
                cu_seqlens.to(device=device, dtype=torch.long).reshape(-1)
                if torch.is_tensor(cu_seqlens)
                else torch.tensor(list(cu_seqlens), device=device, dtype=torch.long)
            )
            if cu.numel() < 2:
                raise ValueError(
                    f"Packed cu_seqlens must contain at least 2 bounds, got {cu.tolist()}"
                )
            return cu
        if pack_seq_lens is None:
            raise ValueError(
                "Packed ar_action_loss_weight requires cu_seqlens or pack_seq_lens"
            )
        if torch.is_tensor(pack_seq_lens):
            raw = pack_seq_lens.detach().cpu().tolist()
        else:
            raw = list(pack_seq_lens)
        if len(raw) == 1 and isinstance(raw[0], (list, tuple)):
            raw = list(raw[0])
        lengths = [int(v) for v in raw if int(v) > 0]
        if not lengths:
            raise ValueError("Packed pack_seq_lens has no positive segment lengths")
        len_tensor = torch.tensor(lengths, device=device, dtype=torch.long)
        return torch.cat((len_tensor.new_zeros(1), len_tensor.cumsum(0)), dim=0)

    def compute_loss(
        self,
        hidden_states,
        logits,
        input_ids=None,
        dataset_names=None,
        labels=None,
        action_chunk=None,
        dof_mask=None,
        flow=None,
        flow_loss_mask=None,
        _lm_loss_mask=None,
        action_hidden_states=None,
        ar_action_loss_weight=None,
        packing_active=False,
        packing_dummy_active=False,
        pack_sample_dataset_names=None,
        cu_seqlens=None,
        pack_seq_lens=None,
        src_tags=None,
        v22_plain_arm_w=None,
        **kwargs,
    ):
        if input_ids is not None:
            batch_size, seq_length = input_ids.shape

        if src_tags is None:
            src_tags = kwargs.pop("_v23_6_src_tags", None)
        if (
            isinstance(src_tags, list)
            and isinstance(dataset_names, list)
            and len(src_tags) == len(dataset_names)
            and any(src_tags)
        ):
            dataset_names = [
                (
                    st
                    if (
                        st
                        and dn
                        in (
                            "ex_normal",
                            "robotwin30_arx5",
                            "rd_normal",
                            "desktop_flexiv",
                        )
                    )
                    else dn
                )
                for dn, st in zip(dataset_names, src_tags)
            ]

        vla_cfg = getattr(self.config, "vla_config", self.config)
        if isinstance(vla_cfg, dict):
            a2l_ce_weight = float(vla_cfg.get("a2l_vqa_ce_weight", 1.0))
            ar_reduction_mode = str(
                vla_cfg.get(
                    "ar_reduction_mode",
                    getattr(self.config, "ar_reduction_mode", "separate_mean"),
                )
                or "separate_mean"
            )
        else:
            a2l_ce_weight = float(getattr(vla_cfg, "a2l_vqa_ce_weight", 1.0))
            ar_reduction_mode = str(
                getattr(
                    vla_cfg,
                    "ar_reduction_mode",
                    getattr(self.config, "ar_reduction_mode", "separate_mean"),
                )
                or "separate_mean"
            )
        if ar_reduction_mode not in ("separate_mean", "same_pool"):
            raise ValueError(
                f"Unsupported ar_reduction_mode={ar_reduction_mode!r}; "
                "expected separate_mean or same_pool"
            )
        if a2l_ce_weight == 1.0:
            env_a2l = os.environ.get("V22_A2L_VQA_CE_WEIGHT", "").strip()
            if env_a2l:
                a2l_ce_weight = float(env_a2l)

        loss = 0
        cross_entropy_loss, flow_loss = None, None

        packed_ar_names = None
        packed_cu = None
        if packing_active and (
            ar_action_loss_weight is not None or a2l_ce_weight != 1.0
        ):
            packed_ar_names = (
                pack_sample_dataset_names
                if pack_sample_dataset_names is not None
                else dataset_names
            )
            if pack_seq_lens is None and isinstance(
                kwargs.get("positional_masks"), dict
            ):
                pack_seq_lens = kwargs["positional_masks"].get("pack_seq_lens")
            if packed_ar_names is not None and (
                cu_seqlens is not None or pack_seq_lens is not None
            ):
                packed_cu = self._resolve_packed_cu_seqlens(
                    cu_seqlens, pack_seq_lens, hidden_states.device
                )
        if ar_action_loss_weight is not None:
            ar_action_loss_weight = float(ar_action_loss_weight)
            if not math.isfinite(ar_action_loss_weight) or ar_action_loss_weight < 0.0:
                raise ValueError(
                    "ar_action_loss_weight must be a finite non-negative number"
                )
            if packing_active:
                if batch_size != 1:
                    raise ValueError(
                        "Packed ar_action_loss_weight requires batch_size == 1"
                    )
                if packed_ar_names is None:
                    raise ValueError(
                        "_pack_sample_dataset_names (or dataset_names) is required "
                        "when ar_action_loss_weight is configured with packing"
                    )
                if packed_cu is None:
                    packed_cu = self._resolve_packed_cu_seqlens(
                        cu_seqlens, pack_seq_lens, hidden_states.device
                    )
                if len(packed_ar_names) != int(packed_cu.numel()) - 1:
                    raise ValueError(
                        "Packed sample dataset_names length must match packed segment "
                        f"count: len(names)={len(packed_ar_names)} vs "
                        f"segments={int(packed_cu.numel()) - 1}"
                    )
            else:
                if dataset_names is None:
                    raise ValueError(
                        "dataset_names is required when ar_action_loss_weight is configured"
                    )
                if len(dataset_names) != batch_size:
                    raise ValueError(
                        "dataset_names length must match the batch size when AR action "
                        "loss weight is configured"
                    )

        if dataset_names is not None and not packing_active:
            unique_datasets_name = list(set(dataset_names))
            _device = hidden_states.device
            _flow_channel_names = [
                f"{name}_flow"
                for name in unique_datasets_name
                if is_action_dataset_name(name)
            ]
            channel_loss_dict = {
                name: torch.tensor(0.0, device=_device)
                for name in unique_datasets_name + _flow_channel_names
            }
            channel_loss_count_dict = {
                name: torch.tensor(0, device=_device)
                for name in unique_datasets_name + _flow_channel_names
            }
        else:
            unique_datasets_name, channel_loss_dict, channel_loss_count_dict = (
                None,
                {} if packing_active else None,
                {} if packing_active else None,
            )

        if self.should_compute_ar_loss(labels):
            if _lm_loss_mask is not None:
                # ===== Optimized path: logits already gathered for loss tokens only =====
                # logits: [N_loss, V] or None, _lm_loss_mask: [B, S-1]
                if logits is not None:
                    shift_logits = logits.to(torch.float32)  # [N_loss, V]
                    shift_labels = labels[..., 1:].contiguous()
                    shift_labels_flat = shift_labels[_lm_loss_mask]  # [N_loss]
                    shift_labels_flat = shift_labels_flat.to(shift_logits.device)

                    _cross_entropy_loss = self.loss_fct(shift_logits, shift_labels_flat)

                    batch_idx = (
                        torch.arange(batch_size, device=_lm_loss_mask.device)
                        .unsqueeze(1)
                        .expand_as(_lm_loss_mask)
                    )
                    loss_batch_idx = batch_idx[_lm_loss_mask]  # [N_loss]
                    packed_seg_idx = None
                    if (
                        packing_active
                        and packed_cu is not None
                        and packed_ar_names is not None
                        and len(packed_ar_names) == int(packed_cu.numel()) - 1
                    ):
                        target_pos = (
                            torch.arange(
                                1,
                                seq_length,
                                device=_lm_loss_mask.device,
                                dtype=torch.long,
                            )
                            .unsqueeze(0)
                            .expand_as(_lm_loss_mask)[_lm_loss_mask]
                        )
                        packed_seg_idx = torch.bucketize(
                            target_pos,
                            packed_cu[1:-1].to(device=target_pos.device),
                            right=True,
                        )
                    if a2l_ce_weight != 1.0:
                        if (
                            packed_seg_idx is not None
                            and A2L_VQA_DATASET_NAME in packed_ar_names
                        ):
                            is_a2l_tok = torch.tensor(
                                [n == A2L_VQA_DATASET_NAME for n in packed_ar_names],
                                device=_cross_entropy_loss.device,
                                dtype=torch.bool,
                            )[packed_seg_idx.to(_cross_entropy_loss.device)]
                            _cross_entropy_loss = torch.where(
                                is_a2l_tok,
                                _cross_entropy_loss * a2l_ce_weight,
                                _cross_entropy_loss,
                            )
                        elif (
                            isinstance(dataset_names, list)
                            and len(dataset_names) == batch_size
                            and A2L_VQA_DATASET_NAME in dataset_names
                        ):
                            is_a2l_tok = torch.tensor(
                                [n == A2L_VQA_DATASET_NAME for n in dataset_names],
                                device=_cross_entropy_loss.device,
                                dtype=torch.bool,
                            )[loss_batch_idx.to(_cross_entropy_loss.device)]
                            _cross_entropy_loss = torch.where(
                                is_a2l_tok,
                                _cross_entropy_loss * a2l_ce_weight,
                                _cross_entropy_loss,
                            )
                    if ar_action_loss_weight is None:
                        cross_entropy_loss = _cross_entropy_loss.mean()
                    elif packing_active:
                        action_sample_mask = torch.tensor(
                            [is_action_dataset_name(name) for name in packed_ar_names],
                            device=_lm_loss_mask.device,
                            dtype=torch.bool,
                        )
                        token_is_action = action_sample_mask[packed_seg_idx]
                        cross_entropy_loss = self._weighted_ar_ce_loss(
                            _cross_entropy_loss,
                            token_is_action,
                            ar_action_loss_weight,
                            ar_reduction_mode=ar_reduction_mode,
                        )
                    else:
                        action_sample_mask = torch.tensor(
                            [is_action_dataset_name(name) for name in dataset_names],
                            device=_lm_loss_mask.device,
                            dtype=torch.bool,
                        )
                        token_is_action = action_sample_mask[loss_batch_idx]
                        cross_entropy_loss = self._weighted_ar_ce_loss(
                            _cross_entropy_loss,
                            token_is_action,
                            ar_action_loss_weight,
                            ar_reduction_mode=ar_reduction_mode,
                        )

                    # compute channel loss
                    if unique_datasets_name is not None:
                        for dataset_name_i in unique_datasets_name:
                            ds_mask = torch.tensor(
                                [name == dataset_name_i for name in dataset_names],
                                device=_lm_loss_mask.device,
                                dtype=torch.bool,
                            )
                            tok_ds_mask = ds_mask[loss_batch_idx]
                            channel_loss_dict[dataset_name_i] = (
                                _cross_entropy_loss[tok_ds_mask].sum()
                                if tok_ds_mask.any()
                                else torch.tensor(0.0, device=shift_logits.device)
                            )
                            channel_loss_count_dict[dataset_name_i] += tok_ds_mask.sum()
                else:
                    cross_entropy_loss = torch.tensor(0.0, device=hidden_states.device)
            else:
                # ===== Original path (inference / no labels optimization) =====
                shift_logits = logits[..., :-1, :].contiguous().to(torch.float32)
                shift_labels = labels[..., 1:].contiguous()
                shift_logits = shift_logits.view(-1, self.config.vocab_size)
                shift_labels = shift_labels.view(-1)
                # Enable model parallelism
                shift_labels = shift_labels.to(shift_logits.device)
                non_ignored_mask = shift_labels != -100
                _cross_entropy_loss = self.loss_fct(shift_logits, shift_labels)
                packed_seg_idx_fb = None
                if (
                    non_ignored_mask.any()
                    and packing_active
                    and packed_cu is not None
                    and packed_ar_names is not None
                    and len(packed_ar_names) == int(packed_cu.numel()) - 1
                ):
                    target_pos_fb = torch.arange(
                        1, seq_length, device=shift_logits.device, dtype=torch.long
                    )[non_ignored_mask]
                    packed_seg_idx_fb = torch.bucketize(
                        target_pos_fb,
                        packed_cu[1:-1].to(device=target_pos_fb.device),
                        right=True,
                    )
                if (
                    a2l_ce_weight != 1.0
                    and not packing_active
                    and isinstance(dataset_names, list)
                    and len(dataset_names) == batch_size
                    and A2L_VQA_DATASET_NAME in dataset_names
                ):
                    is_a2l_flat = (
                        torch.tensor(
                            [n == A2L_VQA_DATASET_NAME for n in dataset_names],
                            device=_cross_entropy_loss.device,
                            dtype=torch.bool,
                        )
                        .unsqueeze(1)
                        .expand(batch_size, seq_length - 1)
                        .reshape(-1)
                    )
                    _cross_entropy_loss = torch.where(
                        is_a2l_flat,
                        _cross_entropy_loss * a2l_ce_weight,
                        _cross_entropy_loss,
                    )
                if non_ignored_mask.any():
                    valid_ce = _cross_entropy_loss[non_ignored_mask]
                    if (
                        a2l_ce_weight != 1.0
                        and packing_active
                        and packed_seg_idx_fb is not None
                        and A2L_VQA_DATASET_NAME in packed_ar_names
                    ):
                        is_a2l_fb = torch.tensor(
                            [n == A2L_VQA_DATASET_NAME for n in packed_ar_names],
                            device=valid_ce.device,
                            dtype=torch.bool,
                        )[packed_seg_idx_fb.to(valid_ce.device)]
                        valid_ce = torch.where(
                            is_a2l_fb, valid_ce * a2l_ce_weight, valid_ce
                        )
                    if ar_action_loss_weight is None:
                        cross_entropy_loss = valid_ce.mean()
                    elif packing_active:
                        action_sample_mask = torch.tensor(
                            [is_action_dataset_name(name) for name in packed_ar_names],
                            device=shift_logits.device,
                            dtype=torch.bool,
                        )
                        token_is_action = action_sample_mask[packed_seg_idx_fb]
                        cross_entropy_loss = self._weighted_ar_ce_loss(
                            valid_ce,
                            token_is_action,
                            ar_action_loss_weight,
                            ar_reduction_mode=ar_reduction_mode,
                        )
                    else:
                        action_sample_mask = torch.tensor(
                            [is_action_dataset_name(name) for name in dataset_names],
                            device=shift_logits.device,
                            dtype=torch.bool,
                        )
                        token_is_action = (
                            action_sample_mask.unsqueeze(1)
                            .expand(batch_size, seq_length - 1)
                            .reshape(-1)[non_ignored_mask]
                        )
                        cross_entropy_loss = self._weighted_ar_ce_loss(
                            valid_ce,
                            token_is_action,
                            ar_action_loss_weight,
                            ar_reduction_mode=ar_reduction_mode,
                        )
                else:
                    cross_entropy_loss = torch.tensor(0.0, device=shift_logits.device)

                # compute channel loss
                _cross_entropy_loss = _cross_entropy_loss.view(
                    batch_size, seq_length - 1
                )
                non_ignored_mask = non_ignored_mask.view(batch_size, seq_length - 1)
                if unique_datasets_name is not None:
                    for dataset_name_i in unique_datasets_name:
                        dataset_mask = torch.tensor(
                            [name == dataset_name_i for name in dataset_names],
                            device=logits.device,
                        )
                        combined_mask = dataset_mask.unsqueeze(1) & non_ignored_mask
                        channel_loss_dict[dataset_name_i] = (
                            _cross_entropy_loss[combined_mask].sum()
                            if combined_mask.any()
                            else torch.tensor(0.0, device=shift_logits.device)
                        )
                        channel_loss_count_dict[dataset_name_i] += combined_mask.sum()

            if not torch.isnan(cross_entropy_loss):
                loss += cross_entropy_loss * self.config.ar_loss_weight
            else:
                with torch.no_grad():
                    cross_entropy_loss.detach()

            # compute action token accuracy（computed uniformly through tokenizer_mixin）
            # if self.tokenizer_mixin is not None and self.action_mapper is not None:
            #     accuracy_dict = self.tokenizer_mixin.compute_accuracy(
            #         logits, labels, self.action_mapper, self.action_token_id_set
            #     )
            #     channel_loss_dict.update(accuracy_dict)

        if action_chunk is not None:
            action_mask = input_ids == self.action_token_id_set["action_token_id"]
            if action_mask.any() or packing_dummy_active:
                if action_hidden_states is None:  # qwen35 compatibility
                    action_hidden_states = hidden_states[action_mask].to(torch.float32)
                else:
                    action_hidden_states = action_hidden_states.reshape(
                        -1, action_hidden_states.shape[-1]
                    ).to(torch.float32)
                flow = flow.reshape(-1, flow.shape[-1])
                _flow_loss = self.action_preprocessor.flow_loss(
                    action_hidden_states, flow, action_chunk, dof_mask, flow_loss_mask
                )
                if isinstance(_flow_loss, torch.Tensor):
                    # Compute the valid-element mask as the intersection of dof_mask and flow_loss_mask
                    valid_mask = (
                        dof_mask.reshape(-1, dof_mask.shape[-1])
                        if dof_mask is not None
                        else None
                    )
                    if flow_loss_mask is not None:
                        flow_mask_expanded = (
                            flow_loss_mask.unsqueeze(-1)
                            .reshape(-1, 1)
                            .expand(-1, _flow_loss.shape[-1])
                        )
                        valid_mask = (
                            valid_mask * flow_mask_expanded
                            if valid_mask is not None
                            else flow_mask_expanded
                        )
                    if valid_mask is not None and not valid_mask.all():
                        valid_count = valid_mask.sum()
                        if valid_count.item() == 0:
                            flow_loss = _flow_loss.sum() * 0.0
                        else:
                            flow_loss = _flow_loss.sum() / valid_count
                    else:
                        flow_loss = _flow_loss.mean()
                    loss += flow_loss
                    _flow_loss = _flow_loss.view(
                        dof_mask.shape[0], dof_mask.shape[1], dof_mask.shape[2]
                    )

                    # compute flow channel loss
                    if unique_datasets_name is not None:
                        B, T, D = _flow_loss.shape
                        if len(dataset_names) == B:
                            flow_row_ds_names = list(dataset_names)
                        else:
                            flow_row_ds_names = [
                                name
                                for name in dataset_names
                                if is_action_dataset_name(name)
                            ]
                        if valid_mask is not None:
                            valid_mask_3d = valid_mask.view(B, T, D)
                        else:
                            valid_mask_3d = torch.ones_like(
                                _flow_loss, dtype=torch.bool, device=_flow_loss.device
                            )
                        if len(flow_row_ds_names) == B:
                            for dataset_name_i in unique_datasets_name:
                                if not is_action_dataset_name(dataset_name_i):
                                    continue
                                ds_mask = torch.tensor(
                                    [
                                        name == dataset_name_i
                                        for name in flow_row_ds_names
                                    ],
                                    device=_flow_loss.device,
                                    dtype=torch.bool,
                                )
                                if not ds_mask.any():
                                    continue
                                flow_key = f"{dataset_name_i}_flow"
                                ds_mask_3d = ds_mask.view(-1, 1, 1).expand(B, T, D)
                                flow_loss_sum = (_flow_loss * ds_mask_3d).sum()
                                flow_count = (valid_mask_3d * ds_mask_3d).sum()
                                channel_loss_dict[flow_key] = (
                                    channel_loss_dict[flow_key] + flow_loss_sum
                                )
                                channel_loss_count_dict[flow_key] = (
                                    channel_loss_count_dict[flow_key] + flow_count
                                )

                    if v22_plain_arm_w is not None and dof_mask is not None:
                        pw_t = (
                            v22_plain_arm_w.float()
                            if torch.is_tensor(v22_plain_arm_w)
                            else torch.as_tensor(v22_plain_arm_w, dtype=torch.float32)
                        )
                        B_fl, T_act, D_act = _flow_loss.shape
                        if pw_t.ndim == 2 and pw_t.shape[0] == T_act:
                            pw_t = pw_t.unsqueeze(0)
                        if (
                            pw_t.ndim == 3
                            and pw_t.shape[1] == T_act
                            and pw_t.shape[2] in (2, 3)
                            and pw_t.shape[0] > 0
                            and B_fl % pw_t.shape[0] == 0
                            and D_act >= 20
                        ):
                            if pw_t.shape[0] != B_fl:
                                pw_t = pw_t.repeat(B_fl // pw_t.shape[0], 1, 1)
                            w_3d = torch.ones_like(_flow_loss)
                            pw_dev = pw_t.to(
                                device=_flow_loss.device, dtype=_flow_loss.dtype
                            )
                            w_3d[:, :, 0:9] = pw_dev[:, :, 0:1].expand(B_fl, T_act, 9)
                            w_3d[:, :, 10:19] = pw_dev[:, :, 1:2].expand(B_fl, T_act, 9)
                            if pw_dev.shape[-1] >= 3 and D_act >= 23:
                                w_3d[:, :, 20:21] = pw_dev[:, :, 2:3].expand(
                                    B_fl, T_act, 1
                                )
                                w_3d[:, :, 22:23] = pw_dev[:, :, 2:3].expand(
                                    B_fl, T_act, 1
                                )
                            v_cnt = (
                                valid_mask.sum()
                                if valid_mask is not None
                                else torch.tensor(
                                    float(_flow_loss.numel()),
                                    device=_flow_loss.device,
                                )
                            )
                            w_sum = (_flow_loss * w_3d).sum()
                            weighted_fl = torch.where(
                                v_cnt > 0,
                                w_sum / v_cnt.clamp(min=1.0),
                                w_sum * 0.0,
                            )
                            loss = loss - flow_loss + weighted_fl.to(loss.dtype)

        return (
            loss,
            cross_entropy_loss,
            flow_loss,
            channel_loss_dict,
            channel_loss_count_dict,
        )


def _adarms_horizon(config, cond):
    if isinstance(cond, torch.Tensor) and cond.dim() == 3:
        return cond.shape[1]
    return config.action_horizon_flow
