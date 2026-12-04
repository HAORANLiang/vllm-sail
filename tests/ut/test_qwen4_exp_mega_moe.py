# SPDX-License-Identifier: Apache-2.0
"""Preserve the upstream Qwen4Exp checkpoint path with SAIL's MXFP4 experts."""

import ast
from types import SimpleNamespace

import pytest

from tests.support.modules import load_patch
from tests.support.source import definition

_PROVIDER = "vllm.models.qwen4_exp.nvidia.mega_moe"
_PATCH = "vllm_sail/patch/enhancement/models/qwen4_exp_mega_moe.py"


@pytest.fixture
def experts(modules, patch_utils_module):
    class NativeExperts:
        pass

    class SAILExperts(NativeExperts):
        def __init__(self, config, **kwargs):
            self.layout = kwargs["weight_format"]

        def forward(self):
            return "SAIL kernel"

    class Qwen4ExpMegaMoEExperts(NativeExperts):
        def __init__(self, config, checkpoint_format, **kwargs):
            super().__init__(config, **kwargs)
            self.checkpoint_format = checkpoint_format

        def load_weights(self):
            return self.checkpoint_format, self.layout

    modules(
        "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe",
        MEGA_MOE_MXFP4="mxfp4",
    )
    modules(
        "vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe",
        PPUDeepGemmMegaMoEExperts=SAILExperts,
    )
    upstream = modules(_PROVIDER, Qwen4ExpMegaMoEExperts=Qwen4ExpMegaMoEExperts)
    load_patch(_PATCH)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_eplb=False,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
        )
    )
    return upstream.Qwen4ExpMegaMoEExperts, config


def test_provider_uses_native_checkpoint_loader_and_sail_kernel(experts):
    expert_cls, config = experts
    expert = expert_cls(config, "mxfp4", weight_format="mxfp4")
    assert expert.load_weights() == ("mxfp4", "mxfp4")
    assert expert.forward() == "SAIL kernel"


@pytest.mark.parametrize("checkpoint", ["bf16", "fp8_block", "mxfp8"])
def test_unsupported_checkpoint_format_is_rejected(experts, checkpoint):
    expert_cls, config = experts
    with pytest.raises(NotImplementedError, match="requires MXFP4"):
        expert_cls(config, checkpoint, weight_format="mxfp4")


@pytest.mark.upstream_source
def test_pinned_decoder_routes_through_native_mega_moe(upstream_source_root):
    root = upstream_source_root / "vllm/models/qwen4_exp/nvidia"
    for file, owner, constructor in (
        ("model.py", "Qwen4ExpDecoderLayer", "Qwen4ExpMegaMoeBlock"),
        ("mega_moe.py", "Qwen4ExpMegaMoeBlock", "Qwen4ExpMegaMoEExperts"),
    ):
        init = definition(root / file, f"{owner}.__init__")
        calls = [node.func for node in ast.walk(init) if isinstance(node, ast.Call)]
        assert any(
            isinstance(target, ast.Name) and target.id == constructor
            for target in calls
        )
