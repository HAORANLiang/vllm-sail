# SPDX-License-Identifier: Apache-2.0
"""Real FlashMLA/WO-A output parity and buffer lifetime across graph replay."""

from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


def _case(tokens, per_token):
    import torch

    from vllm_sail.models.deepseek_v41.flash_mla_mega_attn import (
        PPUDeepseekV4MegaAttnAttention,
    )

    torch.manual_seed(1234)
    device = "cuda"
    layer = PPUDeepseekV4MegaAttnAttention.__new__(PPUDeepseekV4MegaAttnAttention)
    torch.nn.Module.__init__(layer)
    layer.compress_ratio = 0
    layer._direct_int_kv = False
    layer._nvfp4_kv = False
    layer._uses_channelwise_o_proj = per_token
    layer._einsum_recipe = (1, 1, 32)
    layer._o_proj_block_size = (1, 32)
    layer.padded_heads = 64
    layer.n_wv_group = 8
    layer.n_local_groups = 8
    layer.o_lora_rank = 128
    layer.indexer = None
    layer.compressed_cache_prefix = None
    layer._decode_compressed_kv_and_topk = lambda *args: (None, None, None)
    # V4.1 records: 512 FP8 data bytes followed by 16 UE8M0 scale bytes.
    cache = torch.empty((4, 64, 528), device=device, dtype=torch.uint8)
    cache[..., :512] = (
        torch.randn((4, 64, 512), device=device)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    cache[..., 512:] = 127  # unit scale
    layer.swa_cache_layer = SimpleNamespace(prefix="swa", kv_cache=cache)
    angle = torch.randn((1024, 32), device=device)
    layer.rotary_emb = SimpleNamespace(
        cos_sin_cache=torch.cat((angle.cos(), angle.sin()), dim=-1)
    )
    layer.scale = 512**-0.5
    layer.attn_sink = torch.zeros(64, device=device)
    weight = torch.randn((8 * 128, 4096), device=device, dtype=torch.bfloat16) * 0.02
    layer.wo_a = SimpleNamespace(
        weight=weight.to(torch.float8_e4m3fn) if per_token else weight,
        weight_scale=torch.ones((8 * 128, 1), device=device) if per_token else None,
    )
    # Exercise the real grouped WO-A; WO-B is outside this buffer boundary.
    layer._wo_b_proj = lambda x: x
    q = torch.randn((tokens, 64, 512), device=device, dtype=torch.bfloat16)
    positions = torch.arange(tokens, device=device, dtype=torch.int32)
    swa = SimpleNamespace(
        num_decode_tokens=tokens,
        num_prefill_tokens=0,
        num_decodes=tokens,
        num_prefills=0,
        decode_swa_indices=torch.arange(128, device=device, dtype=torch.int32)
        .expand(tokens, -1)
        .contiguous(),
        decode_swa_lens=torch.full((tokens,), 128, device=device, dtype=torch.int32),
    )
    return layer, q, positions, swa


def _step(layer, q, positions, swa, *, copy):
    out = layer._alloc_attn_out(q.shape[0], q)
    if copy:
        layer._forward_decode_mega(q, positions, None, swa, out)
    else:
        layer._sparse_indexer_and_attn(q, None, None, None, q, None, positions, out)
    return out, layer._o_proj(out, positions)


def _assert_equal(actual, expected):
    import torch

    a, a_proj = actual
    b, b_proj = expected
    torch.testing.assert_close(
        a.data.view(torch.uint8), b.data.view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(a.scale, b.scale, rtol=0, atol=0)
    torch.testing.assert_close(a_proj, b_proj, rtol=0, atol=0)
    assert a.quant_key == b.quant_key
    assert a.orig_dtype == b.orig_dtype and a.orig_shape == b.orig_shape


@pytest.mark.parametrize("tokens", [4, 512])
@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("runtime_mode", ["NONE", "FULL"])
def test_decode_output_eager_and_full_graph(
    monkeypatch, tokens, per_token, runtime_mode
):
    import torch
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context

    monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", "0")
    layer, q, positions, swa = _case(tokens, per_token)
    context = SimpleNamespace(
        attn_metadata={"swa": swa},
        additional_kwargs={},
        cudagraph_runtime_mode=getattr(CUDAGraphMode, runtime_mode),
    )
    with override_forward_context(context):
        expected = _step(layer, q, positions, swa, copy=True)
        _assert_equal(_step(layer, q, positions, swa, copy=False), expected)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                _step(layer, q, positions, swa, copy=False)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = _step(layer, q, positions, swa, copy=False)
        pointers = actual[0].data.data_ptr(), actual[0].scale.data_ptr()
        previous = actual[1].clone()
        for _ in range(3):
            q.normal_()
            graph.replay()
            expected = _step(layer, q, positions, swa, copy=True)
            _assert_equal(actual, expected)
            assert (actual[0].data.data_ptr(), actual[0].scale.data_ptr()) == pointers
            assert not torch.equal(actual[1], previous)
            previous = actual[1].clone()


@pytest.mark.parametrize("runtime_mode", ["NONE", "PIECEWISE"])
@pytest.mark.parametrize("per_token", [False, True])
def test_partial_graph_keeps_caller_owned_buffers(monkeypatch, runtime_mode, per_token):
    import torch
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context

    monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", "0")
    layer, q, positions, swa = _case(4, per_token)
    context = SimpleNamespace(
        attn_metadata={"swa": swa},
        additional_kwargs={},
        cudagraph_runtime_mode=getattr(CUDAGraphMode, runtime_mode),
    )
    with override_forward_context(context):
        previous = _step(layer, q, positions, swa, copy=False)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph = BreakableCUDAGraphCapture()
            with graph:
                actual = _step(layer, q, positions, swa, copy=False)
        torch.cuda.current_stream().wait_stream(stream)
        assert graph.num_eager_breaks == 1
        assert BreakableCUDAGraphCapture.current() is None
        pointers = actual[0].data.data_ptr(), actual[0].scale.data_ptr()
        for _ in range(3):
            q.normal_()
            graph.replay()
            expected = _step(layer, q, positions, swa, copy=True)
            _assert_equal(actual, expected)
            assert (actual[0].data.data_ptr(), actual[0].scale.data_ptr()) == pointers
            assert not torch.equal(
                actual[0].data.view(torch.uint8), previous[0].data.view(torch.uint8)
            )
            assert not torch.equal(actual[0].scale, previous[0].scale)
            assert not torch.equal(actual[1], previous[1])
            previous = expected


def test_decode_removes_80_output_copies(monkeypatch):
    import torch
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context

    monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", "0")
    layer, q, positions, swa = _case(512, True)
    context = SimpleNamespace(
        attn_metadata={"swa": swa},
        additional_kwargs={},
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )
    counts = []
    with override_forward_context(context):
        for copy in (True, False):
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            ) as profile:
                for _ in range(40):
                    out = layer._alloc_attn_out(q.shape[0], q)
                    if copy:
                        layer._forward_decode_mega(q, positions, None, swa, out)
                    else:
                        layer.forward_mqa(q, None, positions, out)
                torch.cuda.synchronize()
            counts.append(
                sum(e.count for e in profile.key_averages() if e.key == "aten::copy_")
            )
    assert counts == [80, 0], counts
