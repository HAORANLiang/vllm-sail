# SPDX-License-Identifier: Apache-2.0
"""Caller-owned FlashMLA prefill outputs, including chunk and graph boundaries."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.e2e.test_deepseek_v41_mega_attention_output import _assert_equal, _case

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


def _api():
    from flash_mla import fused_norm_rope_attn_rope_cast as api

    assert api.PREFILL_OUTPUT_ABI == 1, "Install the FlashMLA prefill-output wheel"
    return api


def _inputs(layer, q, positions):
    import torch

    from vllm_sail.models.deepseek_v41.flash_mla_mega_attn import _output_scale_args

    return dict(
        enable_q_norm=False,
        rms_norm_eps=0.0,
        token_positions=positions,
        is_rope_neox_style=False,
        rope_dim=64,
        cos_sin_cache=layer.rotary_emb.cos_sin_cache,
        n_wv_group=8,
        **_output_scale_args(layer._uses_channelwise_o_proj),
        q=q,
        kv=torch.randn((256, 1, 512), device="cuda", dtype=torch.bfloat16),
        indices=torch.arange(128, device="cuda", dtype=torch.int32)
        .view(1, 1, -1)
        .expand(q.shape[0], 1, -1)
        .contiguous(),
        sm_scale=layer.scale,
        d_v=512,
        attn_sink=layer.attn_sink,
    )


@pytest.mark.parametrize("per_token", [False, True])
def test_native_prefill_writes_slices_and_replays(monkeypatch, per_token):
    import torch
    from vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn import _token_slice

    monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", "0")
    api = _api()
    layer, q, positions, _ = _case(7, per_token)
    args = _inputs(layer, q, positions)
    out = layer._alloc_attn_out(15, q, project=False)
    out.data.view(torch.uint8).fill_(19)
    out.scale.fill_(3)
    chunk = _token_slice(out, 3, 10)

    def direct():
        result = api.prefill(**args, out_data=chunk.data, out_scale=chunk.scale)
        assert result[0].data_ptr() == chunk.data.data_ptr()
        assert result[1].data_ptr() == chunk.scale.data_ptr()
        return layer._o_proj(chunk, positions)

    def check(projected):
        data, scale, _, _ = api.prefill(**args)
        expected = replace(chunk, data=data, scale=scale)
        _assert_equal(
            (chunk, projected), (expected, layer._o_proj(expected, positions))
        )
        for selection in (slice(None, 3), slice(10, None)):
            assert torch.all(out.data[selection].view(torch.uint8) == 19)
            assert torch.all(out.scale[selection] == 3)

    check(direct())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        direct()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        projected = direct()
    for _ in range(3):
        q.normal_()
        graph.replay()
        check(projected)


@pytest.mark.parametrize("bad", ["pair", "dtype", "shape", "layout", "overlap"])
def test_native_prefill_rejects_invalid_outputs(monkeypatch, bad):
    import torch

    monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", "0")
    api = _api()
    layer, q, positions, _ = _case(7, True)
    args = _inputs(layer, q, positions)
    out = layer._alloc_attn_out(7, q, project=False)
    data, scale = out.data, out.scale
    if bad == "pair":
        scale = None
    elif bad == "dtype":
        data = data.to(torch.bfloat16)
    elif bad == "shape":
        data = data[:6]
    elif bad == "layout":
        data = torch.empty((7, 8, 8192), device="cuda", dtype=data.dtype)[..., ::2]
    elif bad == "overlap":
        data = q.view(torch.float8_e4m3fn).flatten()[: data.numel()].view_as(data)
    with pytest.raises((RuntimeError, ValueError)):
        api.prefill(**args, out_data=data, out_scale=scale)


def _prefill_case(monkeypatch, tokens, per_token, chunks, mixed_padding):
    import torch

    import vllm_sail.models.deepseek_v41.flash_mla_mega_attn as module

    base = 2 if mixed_padding else 0
    capacity = tokens + base + (2 if mixed_padding else 0)
    layer, q, positions, swa = _case(capacity, per_token)
    n = tokens // 2
    sizes = [n, tokens - n]
    lengths = [x + 128 for x in sizes]
    blocks = (max(lengths) + 63) // 64
    requests = 2 + int(mixed_padding)
    cache = torch.empty((requests * blocks, 64, 528), device="cuda", dtype=torch.uint8)
    cache[..., :512] = (
        torch.randn((requests * blocks, 64, 512), device="cuda")
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    cache[..., 512:] = 127
    layer.swa_cache_layer.kv_cache = cache
    layer.compress_ratio = 0
    layer.window_size = 128
    layer.PREFILL_CHUNK_SIZE = 4
    layer.max_num_batched_tokens = capacity
    layer.topk_indices_buffer = torch.empty(
        (capacity, 0), device="cuda", dtype=torch.int32
    )
    # RoPE positions are kept within the fixture's cache even for large batches.
    positions.remainder_(1024)
    starts = ([0, base] if mixed_padding else [0]) + [base + n, base + tokens]
    swa.num_decodes = int(mixed_padding)
    swa.num_decode_tokens = base
    swa.num_prefills = 2
    swa.num_prefill_tokens = tokens
    swa.prefill_seq_lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    swa.prefill_gather_lens = swa.prefill_seq_lens
    swa.query_start_loc_cpu = torch.tensor(starts, dtype=torch.int32)
    swa.query_start_loc = swa.query_start_loc_cpu.cuda()
    swa.block_size = 64
    swa.block_table = torch.arange(
        requests * blocks, device="cuda", dtype=torch.int32
    ).view(requests, blocks)
    swa.decode_swa_indices = swa.decode_swa_indices[:base]
    swa.decode_swa_lens = swa.decode_swa_lens[:base]
    plan = (
        [(0, 2, 0, max(lengths))]
        if chunks == 1
        else [(i, i + 1, 0, lengths[i]) for i in range(2)]
    )
    swa.get_prefill_chunk_plan = lambda **kw: plan
    workspace = SimpleNamespace(
        get_simultaneous=lambda *specs: tuple(
            torch.empty(shape, device="cuda", dtype=dtype) for shape, dtype in specs
        )
    )
    monkeypatch.setattr(module, "current_workspace_manager", lambda: workspace)
    return layer, q, positions, swa


def _step(layer, q, positions, *, project=False):
    # Caller-owned output ABI tests require the quantized pair.
    out = layer._alloc_attn_out(q.shape[0], q, project=project)
    layer._sparse_indexer_and_attn(q, None, None, None, q, None, positions, out)
    return out, layer._o_proj(out, positions)


@pytest.mark.parametrize(
    "chunks,mixed", [(0, False), (1, False), (2, False), (1, True)]
)
def test_channelwise_projected_output_without_prefill_abi(monkeypatch, chunks, mixed):
    import torch
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context

    import vllm_sail.models.deepseek_v41.flash_mla_mega_attn as module

    monkeypatch.setattr(module._fused_api(), "PREFILL_OUTPUT_ABI", 0, raising=False)
    if chunks:
        layer, q, pos, swa = _prefill_case(monkeypatch, 32, True, chunks, mixed)
    else:
        layer, q, pos, swa = _case(32, True)
    context = SimpleNamespace(
        attn_metadata={"swa": swa},
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        additional_kwargs={},
    )
    with override_forward_context(context):
        _, expected = _step(layer, q, pos)
        out, actual = _step(layer, q, pos, project=True)
        assert out.shape == (q.shape[0], layer.n_local_groups, layer.o_lora_rank)
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if mixed:
            assert torch.all(out[-2:] == 0)


@pytest.mark.parametrize("mode", ["NONE", "FULL", "PIECEWISE"])
@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("chunks", [1, 2])
@pytest.mark.parametrize("mixed_padding", [False, True])
def test_prefill_chunks_padding_and_graphs(
    monkeypatch, mode, per_token, chunks, mixed_padding
):
    import torch
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context

    monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", "0")
    api = _api()
    layer, q, positions, swa = _prefill_case(
        monkeypatch, 7, per_token, chunks, mixed_padding
    )
    context = SimpleNamespace(
        attn_metadata={"swa": swa},
        cudagraph_runtime_mode=getattr(CUDAGraphMode, mode),
        additional_kwargs={},
    )

    def reference():
        with monkeypatch.context() as patch:
            patch.setattr(api, "PREFILL_OUTPUT_ABI", 0)
            return _step(layer, q, positions)

    with override_forward_context(context):
        expected = reference()
        _assert_equal(_step(layer, q, positions), expected)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _step(layer, q, positions)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        if mode == "PIECEWISE":
            graph = BreakableCUDAGraphCapture()
            with torch.cuda.stream(stream), graph:
                actual = _step(layer, q, positions)
            torch.cuda.current_stream().wait_stream(stream)
        else:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = _step(layer, q, positions)
        pointers = actual[0].data.data_ptr(), actual[0].scale.data_ptr()
        for _ in range(3):
            q.normal_()
            graph.replay()
            _assert_equal(actual, reference())
            assert (actual[0].data.data_ptr(), actual[0].scale.data_ptr()) == pointers
            if mixed_padding:
                assert torch.all(actual[0].data[-2:].view(torch.uint8) == 0)
                assert torch.all(actual[0].scale[-2:] == 0)


def test_prefill_removes_80_copies_without_layout_conversion(monkeypatch):
    import torch
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context

    monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", "0")
    api = _api()
    layer, q, positions, swa = _prefill_case(monkeypatch, 512, True, 1, False)
    context = SimpleNamespace(
        attn_metadata={"swa": swa},
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        additional_kwargs={},
    )
    counts = []
    with override_forward_context(context):
        for abi in (0, 1):
            monkeypatch.setattr(api, "PREFILL_OUTPUT_ABI", abi)
            _step(layer, q, positions)
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            ) as profile:
                for _ in range(40):
                    _step(layer, q, positions)
                torch.cuda.synchronize()
            events = {e.key: e.count for e in profile.key_averages()}
            counts.append(events.get("aten::copy_", 0))
            assert events.get("aten::contiguous", 0) == 0
    assert counts == [80, 0], counts


@pytest.mark.parametrize("per_token", [False, True])
def test_prefill_large_output_shape(monkeypatch, per_token):
    import torch
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context

    monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE", "0")
    api = _api()
    layer, q, positions, swa = _prefill_case(monkeypatch, 16896, per_token, 2, True)
    context = SimpleNamespace(
        attn_metadata={"swa": swa},
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        additional_kwargs={},
    )
    with override_forward_context(context):
        actual = _step(layer, q, positions)
        monkeypatch.setattr(api, "PREFILL_OUTPUT_ABI", 0)
        expected = _step(layer, q, positions)
        _assert_equal(actual, expected)
        assert torch.all(actual[0].data[-2:].view(torch.uint8) == 0)
        assert torch.all(actual[0].scale[-2:] == 0)
