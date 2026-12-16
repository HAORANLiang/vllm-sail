# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Schedule the V4.1 shared MLP before MegaGate on eligible decode batches."""

from vllm.platforms import current_platform

from vllm_sail import envs
from vllm_sail.patch.utils import PATCH_MARKER, patch

_MODULE = "vllm.models.deepseek_v41.nvidia.model"
_REASON = (
    "Native MegaMoE receives shared experts after routing. Only the model "
    "can launch the shared MLP before MegaGate and join after routed execution."
)
_REMOVE = (
    "Upstream native DeepSeek V4.1 MegaMoE schedules shared experts before routing."
)


def _overlap_stream(layer, config):
    if not envs.VLLM_SAIL_MEGA_MOE_SHARED_EXPERT_OVERLAP:
        return None

    from vllm import envs as upstream_envs
    from vllm.utils.torch_utils import aux_stream

    from vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe import (
        PPUDeepGemmMegaMoEExperts,
    )

    parallel = config.parallel_config
    if (
        not current_platform.is_ppu()
        or not current_platform.is_device_capability(89)
        or upstream_envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM
        or not layer.use_native_mega_moe
        or not isinstance(layer.experts, PPUDeepGemmMegaMoEExperts)
        or layer.experts.mma_type != "fp4xfp4"
        or layer.shared_experts is None
        or layer.tp_size != 1
        or layer.use_sequence_parallel
        or parallel.enable_eplb
        or parallel.enable_dbo
        or config.speculative_config is not None
        or config.lora_config is not None
        or layer.gate.tid2eid is not None
    ):
        return None
    return aux_stream()


@patch(
    _MODULE,
    "DeepseekV4MoE.__init__",
    reason=_REASON,
    affected_versions=">=0.34.0,<0.35.0",
    remove_when=_REMOVE,
)
def _init(self, vllm_config, *args, **kwargs):
    original = getattr(_init, PATCH_MARKER)[f"{_MODULE}.DeepseekV4MoE.__init__"]
    original(self, vllm_config, *args, **kwargs)
    self._sail_shared_stream = _overlap_stream(self, vllm_config)
    if self._sail_shared_stream is not None:
        self._sail_shared_limit = envs.VLLM_SAIL_MEGA_MOE_SHARED_EXPERT_MAX_TOKENS


def _decode_only():
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

    if not is_forward_context_available():
        return False
    metadata = get_forward_context().attn_metadata
    if isinstance(metadata, dict):
        for item in metadata.values():
            if isinstance(item, DeepseekSparseSWAMetadata):
                return (
                    item.num_prefills == 0
                    and item.num_decodes > 0
                    and item.num_decode_tokens == item.num_decodes
                )
    return False


@patch(
    _MODULE,
    "DeepseekV4MoE.forward",
    reason=_REASON,
    affected_versions=">=0.34.0,<0.35.0",
    remove_when=_REMOVE,
)
def _forward(self, hidden_states, input_ids=None, mega_gate_metadata=None):
    original = getattr(_forward, PATCH_MARKER)[f"{_MODULE}.DeepseekV4MoE.forward"]
    stream = self._sail_shared_stream
    # Leave the small GateLinear path and batches with unknown metadata upstream.
    if (
        stream is None
        or not 16 < hidden_states.shape[0] <= self._sail_shared_limit
        or mega_gate_metadata is None
        or (getattr(self.gate, "bias_vl", None) is not None and input_ids is None)
        or not _decode_only()
    ):
        return original(self, hidden_states, input_ids, mega_gate_metadata)

    import torch
    from vllm.models.deepseek_v4.nvidia.model import bf16_mega_gate, fused_topk_bias

    main = torch.cuda.current_stream()
    if stream == main:
        return original(self, hidden_states, input_ids, mega_gate_metadata)

    # PPU MODIFICATION: begin
    hidden_states.record_stream(stream)
    stream.wait_stream(main)
    with torch.cuda.stream(stream):
        shared = self.shared_experts(hidden_states)

    # Keep routing identical to vllm.models.deepseek_v4.nvidia.model.DeepseekV4MoE.
    bias_vl = getattr(self.gate, "bias_vl", None)
    # PPU MODIFICATION: end
    # Small local padded batches favor GateLinear; 128-expert gates cross earlier.
    gate_threshold = 1 if self.gate.weight.shape[0] == 128 else 16
    if hidden_states.shape[0] <= gate_threshold:
        router_logits, _ = self.gate(hidden_states)
        topk_weights, topk_ids = fused_topk_bias(
            hidden_states=hidden_states,
            gating_output=router_logits,
            scoring_func=self.scoring_func,
            e_score_correction_bias=self.gate.e_score_correction_bias.data
            if self.gate.e_score_correction_bias is not None
            else None,
            topk=self.n_activated_experts,
            renormalize=self.renormalize,
            indices_type=self.hash_indices_dtype,
            input_tokens=input_ids,
            hash_indices_table=self.gate.tid2eid,
            routed_scaling_factor=self.routed_scaling_factor,
            bias_vl=bias_vl.data if bias_vl is not None else None,
            image_sentinel_lo=self.image_sentinel_lo if bias_vl is not None else 0,
        )
    else:
        if mega_gate_metadata is None:
            raise RuntimeError(
                "MegaMoE routing metadata must be prepared once by the model."
            )

        unmapped_topk_idx = None
        fix_routing_mask = None
        if self.gate.tid2eid is not None:
            if mega_gate_metadata.safe_hash_input_ids is None:
                raise RuntimeError("Hash routing requires prepared input IDs.")
            if mega_gate_metadata.hash_token_mask is None:
                raise RuntimeError("Hash routing requires a prepared routing mask.")
            unmapped_topk_idx = self.gate.tid2eid[
                mega_gate_metadata.safe_hash_input_ids
            ]
            fix_routing_mask = mega_gate_metadata.hash_token_mask

        topk_weights, topk_ids = bf16_mega_gate(
            hidden_states,
            self.gate.weight,
            self.n_activated_experts,
            scoring_func=self.scoring_func,
            routed_scaling_factor=self.routed_scaling_factor,
            ep_rank=self.ep_rank,
            bias=self.gate.e_score_correction_bias.data
            if self.gate.e_score_correction_bias is not None
            else None,
            image_bias=bias_vl.data if bias_vl is not None else None,
            image_token_mask=mega_gate_metadata.image_token_mask,
            fix_routing_mask=fix_routing_mask,
            unmapped_topk_idx=unmapped_topk_idx,
        )
    # PPU MODIFICATION: begin
    # The shared MLP is already in flight. Suppress the backend's serial add.
    routed = self.experts(hidden_states, topk_weights, topk_ids, None)
    main.wait_stream(stream)
    shared.record_stream(main)
    routed.add_(shared)
    return routed.view(hidden_states.shape)
    # PPU MODIFICATION: end
