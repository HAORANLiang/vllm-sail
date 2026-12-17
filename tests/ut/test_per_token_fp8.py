# SPDX-License-Identifier: Apache-2.0
"""CPU dispatch contracts; native numerical checks live in the PPU E2E suite."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from tests.support.source import function

ROOT = Path(__file__).parents[2]


def _load(relative):
    spec = importlib.util.spec_from_file_location("_row_quant_test", ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def quant_patch(modules, monkeypatch):
    from vllm_sail import envs

    calls = []

    class QuantFP8:
        use_per_token_if_dynamic = True
        static = False
        num_token_padding = None
        is_group_quant = False

        def forward_cuda(self, *args):
            calls.append(("upstream", args))
            return "upstream"

    platform = NS(ppu=True)
    platform.is_ppu = lambda: platform.ppu
    modules("torch", float8_e4m3fn="e4m3")
    modules("vllm.platforms", current_platform=platform)
    provider = modules(
        "vllm.model_executor.layers.quantization.input_quant_fp8",
        QuantFP8=QuantFP8,
        _FP8_DTYPE="e4m3",
    )
    native = modules(
        "vllm_sail._custom_ops",
        can_row_quant=lambda x: x == "supported",
        row_quant_fp8=lambda x, upper: calls.append(("native", (x, upper))) or "native",
    )
    modules("vllm_sail", envs=envs)
    monkeypatch.setenv("VLLM_SAIL_OPT_PER_TOKEN_FP8", "1")
    monkeypatch.setenv("VLLM_SAIL_USE_OPT_TOKEN_GROUP_QUANT", "0")
    patched = _load("vllm_sail/patch/enhancement/fp8_quant.py")
    assert provider.QuantFP8.forward_cuda is patched.forward_cuda
    return QuantFP8(), platform, provider, native, calls


def test_per_token_dispatch_preserves_upper_bound(quant_patch):
    quant, _, _, _, calls = quant_patch
    upper = object()
    assert quant.forward_cuda("supported", scale_ub=upper) == "native"
    assert calls == [("native", ("supported", upper))]


@pytest.mark.parametrize(
    "case",
    [
        "disabled",
        "non_ppu",
        "static",
        "per_tensor",
        "padding",
        "scale",
        "dtype",
        "input",
    ],
)
def test_per_token_fallback_preserves_upstream_arguments(
    quant_patch, monkeypatch, case
):
    quant, platform, provider, _, calls = quant_patch
    x, scale, upper = "supported", None, object()
    if case == "disabled":
        monkeypatch.setenv("VLLM_SAIL_OPT_PER_TOKEN_FP8", "0")
    elif case == "non_ppu":
        platform.ppu = False
    elif case == "static":
        quant.static = True
    elif case == "per_tensor":
        quant.use_per_token_if_dynamic = False
    elif case == "padding":
        quant.num_token_padding = 256
    elif case == "scale":
        scale = object()
    elif case == "dtype":
        provider._FP8_DTYPE = "e5m2"
    else:
        x = "unsupported"
    assert quant.forward_cuda(x, scale, upper, True) == "upstream"
    assert calls == [("upstream", (x, scale, upper, True))]


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize(
    "case", ["valid", "cpu", "fp16", "rank", "stride", "width", "rows"]
)
def test_native_admission_rejects_unsupported_inputs(modules, available, case):
    modules(
        "torch",
        bfloat16="bf16",
        compiler=NS(assume_constant_result=lambda fn: fn),
    )
    ops = _load("vllm_sail/_custom_ops.py")
    ops._row_quant_available = lambda: available
    x = NS(
        device=NS(type="cpu" if case == "cpu" else "cuda"),
        dtype="fp16" if case == "fp16" else "bf16",
        ndim=3 if case == "rank" else 2,
        is_contiguous=lambda: case != "stride",
        shape=(2**31 if case == "rows" else 32, 127 if case == "width" else 5120),
    )
    assert ops.can_row_quant(x) is (available and case == "valid")


@pytest.mark.parametrize(
    "width,expected", [(4608, True), (16384, True), (16416, False), (48, False)]
)
def test_fused_admission_checks_half_width(modules, width, expected):
    modules("torch", bfloat16="bf16", compiler=NS(assume_constant_result=lambda fn: fn))
    ops = _load("vllm_sail/_custom_ops.py")
    ops._row_quant_available = lambda: True
    x = NS(
        device=NS(type="cuda"),
        dtype="bf16",
        ndim=2,
        is_contiguous=lambda: True,
        shape=(32, width),
    )
    assert ops.can_row_quant(x, fused=True) is expected


@pytest.mark.parametrize(
    "ppu,extension,symbol",
    [(False, True, True), (True, False, True), (True, True, False), (True, True, True)],
)
def test_old_wheels_and_other_platforms_do_not_advertise_native_quant(
    modules, ppu, extension, symbol
):
    modules(
        "torch",
        compiler=NS(assume_constant_result=lambda fn: fn),
        ops=NS(_ppu_C=NS(**({"row_quant_fp8_out": object()} if symbol else {}))),
    )
    modules("vllm_sail.utils.deep_gemm", is_ppu_15=lambda: ppu)
    ops = _load("vllm_sail/_custom_ops.py")
    ops._ext_loaded = lambda name: extension
    assert ops._row_quant_available() is (ppu and extension and symbol)


@pytest.mark.parametrize("rows", [0, 32])
@pytest.mark.parametrize("limit,width", [(None, 4608), (6.13, 2304)])
def test_row_quant_allocates_outputs_and_forwards_native_arguments(
    modules, rows, limit, width
):
    calls = []
    modules(
        "torch",
        compiler=NS(assume_constant_result=lambda fn: fn),
        ops=NS(_ppu_C=NS(row_quant_fp8_out=lambda *args: calls.append(args))),
        bfloat16="bf16",
        float8_e4m3fn="e4m3",
        float32="fp32",
    )
    ops = _load("vllm_sail/_custom_ops.py")
    ops._ext_state["_C"] = True
    ops._row_quant_available = lambda: True
    x = NS(
        shape=(rows, 4608),
        device=NS(type="cuda"),
        dtype="bf16",
        ndim=2,
        is_contiguous=lambda: True,
        new_empty=lambda shape, dtype: (shape, dtype),
    )
    assert ops.can_row_quant(x, fused=limit is not None)
    upper = object()
    quant, scales = ops.row_quant_fp8(x, upper, swiglu_limit=limit)
    assert quant == ((rows, width), "e4m3")
    assert scales == ((rows, 1), "fp32")
    assert calls == [(x, upper, limit, quant, scales)]


@pytest.mark.parametrize(
    "case", ["supported", "disabled", "activation", "weight", "dispatch", "padding"]
)
def test_down_projection_exposes_only_compatible_quantization_key(case):
    envs = NS(VLLM_SAIL_FUSE_SHARED_SILU_FP8=case != "disabled")
    method = object()
    kernel = NS(
        config=NS(
            activation_quant_key="tensor" if case == "activation" else "token",
            weight_quant_key="tensor" if case == "weight" else "channel",
        ),
        quant_fp8=NS(
            _forward_method=object() if case == "dispatch" else method,
            forward_cuda=method,
            num_token_padding=256 if case == "padding" else None,
        ),
    )
    key = function(
        "vllm_sail/model_executor/kernels/linear/scaled_mm/ppu.py",
        "PPUDeepGemmFP8ScaledMMLinearKernel.input_quant_key",
        {
            "ppu_envs": envs,
            "kFp8DynamicTokenSym": "token",
            "kFp8StaticChannelSym": "channel",
        },
    )
    assert key(kernel) == ("token" if case == "supported" else None)
