# SPDX-License-Identifier: Apache-2.0
"""Prefill must write the caller's disjoint token slices without rebinding."""

from types import SimpleNamespace

import pytest

from tests.ut.test_dsv41_fused_attn_gate import gate  # noqa: F401


class Buffer:
    def __init__(self, shape, *, owner=None, offset=0):
        self.shape = shape
        self.owner = self if owner is None else owner
        self.offset = offset
        self.copies = []

    def __getitem__(self, key):
        first = key[0] if isinstance(key, tuple) else key
        start, stop, _ = first.indices(self.shape[0])
        return Buffer(
            (stop - start, *self.shape[1:]),
            owner=self.owner,
            offset=self.offset + start,
        )

    def to(self, dtype):
        return self

    def view(self, *shape):
        return self

    def unsqueeze(self, dim):
        return self

    def copy_(self, source):
        assert self.shape == source.shape
        self.owner.copies.append((self.offset, self.shape[0]))


@pytest.mark.parametrize("abi", [None, 1])
@pytest.mark.parametrize("chunks", [1, 2])
@pytest.mark.parametrize("mixed_padding", [False, True])
@pytest.mark.parametrize("per_token", [False, True])
def test_prefill_uses_final_slices(
    gate,  # noqa: F811
    monkeypatch,
    abi,
    chunks,
    mixed_padding,
    per_token,
):
    m = gate.module
    monkeypatch.setattr(m.torch, "int32", "int32", raising=False)
    monkeypatch.setattr(m.torch, "bfloat16", "bfloat16", raising=False)
    api = SimpleNamespace(PREFILL_OUTPUT_ABI=abi)
    monkeypatch.setattr(m, "_fused_api", lambda: api)
    workspace = SimpleNamespace(
        get_simultaneous=lambda *specs: tuple(Buffer(shape) for shape, _ in specs)
    )
    monkeypatch.setattr(m, "current_workspace_manager", lambda: workspace)
    monkeypatch.setattr(m, "dequantize_and_gather_k_cache", lambda *a, **kw: None)
    monkeypatch.setattr(m, "combine_topk_swa_indices", lambda *a, **kw: kw["out"])
    monkeypatch.setattr(
        m,
        "_token_slice",
        lambda out, a, b: SimpleNamespace(data=out.data[a:b], scale=out.scale[a:b]),
    )
    layer = m.PPUDeepseekV4MegaAttnAttention()
    layer._uses_channelwise_o_proj = per_token
    layer.compress_ratio = 0
    layer.n_wv_group = 8
    layer.PREFILL_CHUNK_SIZE = 4
    layer.max_num_batched_tokens = 11
    layer.window_size = 128
    layer.scale = 0.125
    layer.attn_sink = object()
    layer.swa_cache_layer = SimpleNamespace(kv_cache=Buffer((4, 64, 528)))
    layer.rotary_emb = SimpleNamespace(cos_sin_cache=object())
    token_base = 2 if mixed_padding else 0
    capacity = 11 if mixed_padding else 7
    layer.topk_indices_buffer = Buffer((capacity, 0))
    plan = [(0, 2, 0, 256)] if chunks == 1 else [(0, 1, 0, 256), (1, 2, 0, 256)]
    starts = [0, 2, 5, 9] if mixed_padding else [0, 3, 7]
    swa = SimpleNamespace(
        num_decodes=int(mixed_padding),
        num_decode_tokens=token_base,
        num_prefill_tokens=7,
        prefill_seq_lens=Buffer((2,)),
        prefill_gather_lens=Buffer((2,)),
        query_start_loc_cpu=starts,
        query_start_loc=Buffer((len(starts),)),
        block_table=Buffer((len(starts) - 1, 4)),
        block_size=64,
        get_prefill_chunk_plan=lambda **kw: plan,
    )
    width = 1 if per_token else 32
    output = SimpleNamespace(
        data=Buffer((capacity, 8, 4096)), scale=Buffer((capacity, 8, width))
    )
    data, scale = output.data, output.scale
    calls = []

    def fused(entry, **kw):
        assert entry == "prefill"
        calls.append(kw)
        t = kw["q"].shape[0]
        if abi == 1:
            assert kw["out_data"].owner is data
            assert kw["out_scale"].owner is scale
            assert kw["out_data"].shape == (t, 8, 4096)
            assert kw["out_scale"].shape == (t, 8, width)
            return kw["out_data"], kw["out_scale"], None, None
        assert "out_data" not in kw and "out_scale" not in kw
        return Buffer((t, 8, 4096)), Buffer((t, 8, width)), None, None

    monkeypatch.setattr(m, "_call_fused", fused)
    layer._forward_prefill_mega(
        Buffer((7, 64, 512)), Buffer((7,)), None, swa, output, token_base
    )
    assert output.data is data and output.scale is scale
    assert len(calls) == chunks
    expected = (
        [(token_base, 7)] if chunks == 1 else [(token_base, 3), (token_base + 3, 4)]
    )
    if abi == 1:
        assert data.copies == scale.copies == []
        for name in ("out_data", "out_scale"):
            assert [(c[name].offset, c[name].shape[0]) for c in calls] == expected
    else:
        assert data.copies == scale.copies == expected


@pytest.mark.parametrize(
    "switch,nvfp4,ratio,heads,width,selected",
    [
        (1, 1, 1, 64, 288, list(range(20, 40))),
        (0, 1, 1, 64, 288, []),
        (1, 0, 1, 64, 288, []),
        (1, 1, 2, 64, 288, []),
        (1, 1, 1, 128, 288, []),
        (1, 1, 1, 64, 528, []),
    ],
)
def test_l20_decode_selection(
    gate,  # noqa: F811
    monkeypatch,
    switch,
    nvfp4,
    ratio,
    heads,
    width,
    selected,
):
    m = gate.module
    monkeypatch.setenv("VLLM_SAIL_L20_DECODE", str(switch))
    monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", str(nvfp4))
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=40))
        )
    )

    def init(layer, config, layer_id):
        layer.layer_id = layer_id
        layer.compress_ratio = ratio
        layer.padded_heads = heads
        layer.compressed_bytes_per_token = width

    reserved = []
    monkeypatch.setattr(m.DeepseekV4MegaAttnAttention, "__init__", init)
    monkeypatch.setattr(
        m.DeepseekV4MegaAttnAttention,
        "_reserve_prefill_workspace",
        lambda layer, q: reserved.append(layer.layer_id),
        raising=False,
    )
    layers = [m.PPUDeepseekV4MegaAttnAttention(config, i) for i in range(43)]
    assert [layer.layer_id for layer in layers if layer._head_split_prefill] == selected
    for layer in layers:
        layer._reserve_prefill_workspace(None)
    assert reserved == [i for i in range(43) if i not in selected]


def test_l20_decode_mixed_batch(gate, modules, monkeypatch):  # noqa: F811
    m = gate.module
    monkeypatch.setenv("VLLM_SAIL_L20_DECODE", "0")
    monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_FP4_DIRECT", "1")
    monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", "1")
    modules(
        "vllm.forward_context",
        get_forward_context=lambda: pytest.fail("decode metadata"),
    )
    for name in ("int32", "uint8", "float8_e4m3fn"):
        monkeypatch.setattr(m.torch, name, name, raising=False)
    layer = m.PPUDeepseekV4MegaAttnAttention()
    layer._head_split_prefill = True
    layer.compress_ratio = 1
    layer.n_wv_group = 8
    layer.scale = 0.125
    layer.attn_sink = object()
    layer.rotary_emb = SimpleNamespace(cos_sin_cache=object())
    main = Buffer((8, 64, 528))
    main.dtype = "uint8"
    layer.swa_cache_layer = SimpleNamespace(kv_cache=main)
    layer._compressed_kv_cache = lambda: Buffer((16, 64, 288))
    layer.topk_indices_buffer = Buffer((9, 512))
    flash = SimpleNamespace(block_table=object(), block_size=64)
    swa = SimpleNamespace(
        num_decode_tokens=2,
        num_prefill_tokens=5,
        prefill_swa_indices=Buffer((5, 1, 128)),
        prefill_swa_lens=[1, 2, 3, 127, 128],
        token_to_req_indices=[0, 1, 2, 2, 2, 3, 3, -1, -1],
        is_valid_token=[True] * 7 + [False] * 2,
    )
    extra_idx, extra_len = Buffer((5, 512)), [1, 2, 3, 512, 512]

    def slots(topk, requests, table, block, valid):
        assert topk.offset == 2 and topk.shape == (5, 512)
        assert requests == [2, 2, 2, 3, 3] and valid == [True] * 5
        assert table is flash.block_table and block == 64
        return extra_idx, extra_len

    def decode(**kw):
        assert kw["q"].shape == (5, 64, 512)
        assert kw["token_positions"].shape == (5,)
        assert kw["topk_length"] is swa.prefill_swa_lens
        assert kw["extra_indices_in_kvcache"] is extra_idx
        assert kw["extra_topk_length"] is extra_len
        assert kw["k_cache"] is main and kw["extra_k_cache"].shape[-1] == 288
        return Buffer((5, 8, 4096)), Buffer((5, 8, 32)), None

    modules(
        "vllm.models.deepseek_v41.common.ops",
        compute_global_topk_indices_and_lens=slots,
    )
    monkeypatch.setattr(m, "_fused_api", lambda: SimpleNamespace(decode=decode))
    monkeypatch.setattr(
        m,
        "_token_slice",
        lambda out, a, b: SimpleNamespace(data=out.data[a:b], scale=out.scale[a:b]),
    )
    out = SimpleNamespace(data=Buffer((9, 8, 4096)), scale=Buffer((9, 8, 32)))
    layer._forward_prefill_mega(Buffer((7, 64, 512)), Buffer((7,)), flash, swa, out, 2)
    assert out.data.copies == out.scale.copies == [(2, 5)]


def test_l20_paged_prefill_projects_directly(gate, modules, monkeypatch):  # noqa: F811
    """One paged call feeds WO-A even when gather would need multiple chunks."""
    m = gate.module
    monkeypatch.setenv("VLLM_SAIL_L20_DECODE", "0")
    monkeypatch.setenv("VLLM_SAIL_PPU_KV_NVFP4", "1")
    monkeypatch.setattr(m.torch, "Tensor", Buffer)
    for name in ("int32", "uint8", "float8_e4m3fn"):
        monkeypatch.setattr(m.torch, name, name, raising=False)
    layer = m.PPUDeepseekV4MegaAttnAttention()
    layer._head_split_prefill = layer._uses_channelwise_o_proj = True
    layer.padded_heads, layer.n_wv_group, layer.compress_ratio = 64, 8, 1
    layer.scale = 0.125
    layer.attn_sink = object()
    layer.rotary_emb = SimpleNamespace(cos_sin_cache=object())
    cache = Buffer((8, 64, 528))
    cache.dtype = "uint8"
    layer.swa_cache_layer = SimpleNamespace(prefix="swa", kv_cache=cache)
    layer.compressed_cache_prefix = "compressed"
    layer._compressed_kv_cache = lambda: Buffer((16, 64, 288))
    layer.topk_indices_buffer = Buffer((7, 512))
    swa = SimpleNamespace(
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=2,
        num_prefill_tokens=7,
        prefill_swa_indices=Buffer((7, 1, 128)),
        prefill_swa_lens=[1] * 7,
        token_to_req_indices=[0] * 3 + [1] * 4,
        is_valid_token=[True] * 7,
        get_prefill_chunk_plan=lambda **kw: pytest.fail("unneeded gather plan"),
    )
    ctx = SimpleNamespace(
        attn_metadata={
            "swa": swa,
            "compressed": SimpleNamespace(block_table=object(), block_size=64),
        }
    )
    modules("vllm.forward_context", get_forward_context=lambda: ctx)
    modules(
        "vllm.models.deepseek_v41.common.ops",
        compute_global_topk_indices_and_lens=lambda *a: (Buffer((7, 512)), [1] * 7),
    )
    fp8, scales, out = Buffer((7, 8, 4096)), Buffer((7, 8, 1)), Buffer((7, 8, 1024))
    calls = []

    def decode(**kwargs):
        assert kwargs["num_per_channels"] == 4096
        assert kwargs["q"].shape == (7, 64, 512)
        return fp8, scales, None

    def project(data, scale, dest):
        assert data is fp8 and scale is scales
        assert dest.owner is out and dest.shape == out.shape
        calls.append("project")

    monkeypatch.setattr(m, "_fused_api", lambda: SimpleNamespace(decode=decode))
    layer._channelwise_wo_a_into = project
    layer.forward_mqa(Buffer((7, 64, 512)), None, Buffer((7,)), out)
    assert calls == ["project"]
