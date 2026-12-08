# SPDX-License-Identifier: Apache-2.0
import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


@pytest.mark.parametrize(
    "rows,width", [(1, 128), (512, 1280), (2049, 2304), (4096, 5120), (2048, 4096)]
)
@pytest.mark.parametrize("fused", [False, True])
def test_row_quant_matches_vllm(rows, width, fused):
    import torch
    from vllm import _custom_ops as ops
    from vllm.platforms import current_platform

    from vllm_sail._custom_ops import (
        can_row_quant,
        row_quant_fp8,
    )

    current_platform.import_kernels()
    torch.manual_seed(42)
    x = torch.randn(
        rows, width * (2 if fused else 1), dtype=torch.bfloat16, device="cuda"
    )
    x.mul_(5)
    x[0, 0::8] = -0.0
    if rows > 1:
        x[1].zero_()
        x[2].fill_(1e-8)
    limit = 10.0 if fused else None
    assert can_row_quant(x, fused=fused)
    for upper in (None, torch.tensor(1.357, dtype=torch.float32, device="cuda")):
        ref = x
        if fused:
            ref = x.new_empty((rows, width))
            torch.ops._C.silu_and_mul_with_clamp(ref, x, limit, 1.0, 0.0)
        expected, expected_scale = ops.scaled_fp8_quant(
            ref, scale_ub=upper, use_per_token_if_dynamic=True
        )
        quant, scale = row_quant_fp8(x, upper, swiglu_limit=limit)
        assert torch.equal(scale, expected_scale)
        assert torch.equal(quant.view(torch.uint8), expected.view(torch.uint8))


def test_row_quant_graph_replay():
    import torch
    from vllm import _custom_ops as ops
    from vllm.platforms import current_platform

    from vllm_sail._custom_ops import (
        can_row_quant,
        row_quant_fp8,
    )

    current_platform.import_kernels()
    x = torch.zeros(2049, 2304, device="cuda", dtype=torch.bfloat16)
    assert can_row_quant(x)
    row_quant_fp8(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, s = row_quant_fp8(x)
    x.normal_()
    graph.replay()
    expected, scales = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
    assert torch.equal(q.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(s, scales)


def test_row_quant_fullgraph_dispatch():
    import torch

    from vllm_sail._custom_ops import can_row_quant, row_quant_fp8

    def quantize(x):
        assert can_row_quant(x)
        return row_quant_fp8(x)

    x = torch.randn((128, 5120), dtype=torch.bfloat16, device="cuda")
    assert not can_row_quant(x[:, ::2])
    assert not can_row_quant(x[:, :127].contiguous())
    q, s = torch.compile(quantize, backend="eager", fullgraph=True)(x)
    expected, scales = quantize(x)
    assert torch.equal(q.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(s, scales)


def test_large_wo_b_fp8_rounding():
    import torch
    from vllm import _custom_ops as ops
    from vllm.platforms import current_platform

    from vllm_sail._custom_ops import row_quant_fp8

    current_platform.import_kernels()
    torch.manual_seed(1208)
    x = torch.randn((1025, 8192), device="cuda").bfloat16()
    x[0, ::4] = -0.0
    x[1, 0] = torch.nan
    x[2, 0] = torch.inf
    x[3].fill_(1e-8)
    for upper in (None, torch.tensor(1.357, device="cuda")):
        q, s = row_quant_fp8(x, upper)
        ref, scales = ops.scaled_fp8_quant(
            x, scale_ub=upper, use_per_token_if_dynamic=True
        )
        assert torch.equal(q.view(torch.uint8), ref.view(torch.uint8))
        assert torch.equal(s.view(torch.int32), scales.view(torch.int32))
