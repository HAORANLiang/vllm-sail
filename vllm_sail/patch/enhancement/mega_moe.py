# SPDX-License-Identifier: Apache-2.0
"""Redirect the upstream MegaMoE experts on PPU."""

from __future__ import annotations

import sys

from vllm_sail.patch.utils import patch

_REASON = "SAIL MegaMoE needs PPU-specific expert kernels and scale layouts."
_REMOVE_WHEN = "vLLM supports selecting an out-of-tree MegaMoE expert backend."
_STEP5_MODULE = "vllm.models.step5.nvidia.mega_moe"
_EXPERT_CONSUMERS = (
    "vllm.models.deepseek_v4.nvidia.model",
    "vllm.models.kimi_k3.nvidia.model",
    "vllm.models.minimax_m3.nvidia.model",
)
_installed = False


def install() -> None:
    """Install the expert redirect once on PPU."""
    global _installed
    from vllm.platforms import current_platform

    if _installed or not current_platform.is_ppu():
        return

    from vllm.model_executor.layers.fused_moe import deep_gemm_mega_moe

    from vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe import (
        PPUDeepGemmMegaMoEExperts,
    )

    original = deep_gemm_mega_moe.DeepGemmMegaMoEExperts
    patch(
        deep_gemm_mega_moe.__name__,
        "DeepGemmMegaMoEExperts",
        reason=_REASON,
        remove_when=_REMOVE_WHEN,
    )(PPUDeepGemmMegaMoEExperts)

    # Consumers loaded after the provider is patched import the new symbol.
    for module_name in _EXPERT_CONSUMERS:
        consumer = sys.modules.get(module_name)
        if (
            consumer is not None
            and getattr(consumer, "DeepGemmMegaMoEExperts", None) is original
        ):
            patch(
                module_name,
                "DeepGemmMegaMoEExperts",
                reason=_REASON,
                remove_when=_REMOVE_WHEN,
            )(PPUDeepGemmMegaMoEExperts)
    _install_step5()
    _installed = True


def _install_step5() -> None:
    from copy import copy

    import torch
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
    from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
    from vllm.models.step5.nvidia import mega_moe

    from vllm_sail.models.step5.mega_moe import (
        PPUStep5BF16MoERunner,
        PPUStep5MegaMoEExperts,
    )

    original_experts = mega_moe.Step5MegaMoEExperts
    original_layer = mega_moe.Step5MegaMoE

    @patch(
        _STEP5_MODULE,
        "Step5MegaMoEExperts",
        reason="Step5 MegaMoE needs SAIL's packed MXFP4 weights and kernels on PPU.",
        remove_when=_REMOVE_WHEN,
    )
    def _step5_mega_moe_experts(vllm_config, **kwargs):
        if isinstance(kwargs["quant_config"], Mxfp4Config):
            return PPUStep5MegaMoEExperts(vllm_config, **kwargs)
        return original_experts(vllm_config, **kwargs)

    @patch(
        _STEP5_MODULE,
        "Step5MegaMoE",
        reason="Step5 MXFP4 checkpoints may retain BF16 expert layers at the tail.",
        remove_when="Step5 MegaMoE supports excluded BF16 layers in MXFP4 checkpoints.",
    )
    def _step5_mega_moe(*args, **kwargs):
        quant = kwargs["quant_config"]
        prefix = kwargs["prefix"]
        if not isinstance(quant, Mxfp4Config) or not any(
            is_layer_skipped(
                prefix=candidate,
                ignored_layers=quant.ignored_layers or [],
                fused_mapping=quant.packed_modules_mapping,
            )
            for candidate in (prefix, f"{prefix}.routed_experts")
        ):
            return original_layer(*args, **kwargs)

        # Keep excluded experts in BF16 and retain their checkpoint namespace.
        vllm_config = args[0] if args else kwargs.pop("vllm_config")
        fallback = copy(vllm_config)
        fallback.kernel_config = copy(vllm_config.kernel_config)
        fallback.kernel_config.moe_backend = "auto"
        del kwargs["activation_clamp"]
        sequence_parallel = kwargs.pop("sequence_parallel", False)
        kwargs["is_sequence_parallel"] = False
        kwargs["quant_config"] = None
        with set_current_vllm_config(fallback):
            return FusedMoEFactory(
                **kwargs,
                reduce_results=True,
                router_logits_dtype=torch.float32,
                runner_cls=PPUStep5BF16MoERunner,
                runner_args={"sequence_parallel": sequence_parallel},
                skip_padding=False,
            )
