# SPDX-License-Identifier: Apache-2.0
"""Use SAIL experts behind the upstream Qwen4Exp MegaMoE block."""

from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import MEGA_MOE_MXFP4
from vllm.models.qwen4_exp.nvidia.mega_moe import Qwen4ExpMegaMoEExperts

from vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe import (
    PPUDeepGemmMegaMoEExperts,
)
from vllm_sail.patch.utils import patch


@patch(
    "vllm.models.qwen4_exp.nvidia.mega_moe",
    "Qwen4ExpMegaMoEExperts",
    reason=(
        "Qwen4Exp MXFP4 checkpoints use SAIL's packed expert scales and "
        "DeepGEMM kernels on PPU."
    ),
    remove_when="vLLM can choose an out-of-tree Qwen4Exp MegaMoE expert backend.",
)
class PPUQwen4ExpMegaMoEExperts(Qwen4ExpMegaMoEExperts, PPUDeepGemmMegaMoEExperts):
    """Keep Qwen4Exp's checkpoint loader and use the SAIL expert implementation."""

    def __init__(self, vllm_config, checkpoint_format, **kwargs):
        parallel = vllm_config.parallel_config
        if parallel.enable_eplb or parallel.eplb_config.num_redundant_experts:
            raise NotImplementedError("Qwen4Exp MegaMoE on PPU does not support EPLB.")
        if checkpoint_format != "mxfp4" or kwargs["weight_format"] != MEGA_MOE_MXFP4:
            raise NotImplementedError(
                "Qwen4Exp MegaMoE on PPU requires MXFP4 checkpoint experts."
            )
        super().__init__(vllm_config, checkpoint_format, **kwargs)
