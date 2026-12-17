# SPDX-License-Identifier: Apache-2.0
"""Prefill must write the caller's disjoint token slices without rebinding."""

from types import SimpleNamespace

import pytest

from tests.ut.test_dsv41_fused_attn_gate import _config, gate  # noqa: F401


class Buffer:
    def __init__(self, shape, dtype=None, *, owner=None, offset=0):
        self.shape = shape
        self.dtype = dtype
        self.owner = self if owner is None else owner
        self.offset = offset
        self.copies = []

    def __getitem__(self, key):
        first = key[0] if isinstance(key, tuple) else key
        start, stop, _ = first.indices(self.shape[0])
        return Buffer(
            (stop - start, *self.shape[1:]),
            self.dtype,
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


def test_decode_rejects_prefill_output(gate, monkeypatch):  # noqa: F811
    m = gate.module
    monkeypatch.setattr(m, "_fused_api", lambda: pytest.fail("unexpected probe"))
    with pytest.raises(ValueError, match="prefill_out"):
        m._call_fused("decode", prefill_out=object())


@pytest.mark.parametrize("path", ["legacy", "direct", "int8", "mocked"])
@pytest.mark.parametrize("chunks", [1, 2])
@pytest.mark.parametrize("mixed_padding", [False, True])
@pytest.mark.parametrize("per_token", [False, True])
def test_prefill_uses_final_slices(
    gate,  # noqa: F811
    monkeypatch,
    path,
    chunks,
    mixed_padding,
    per_token,
):
    m = gate.module
    monkeypatch.setattr(m.torch, "float8_e4m3fn", "float8_e4m3fn", raising=False)
    int8 = path == "int8"
    if int8:
        gate.set_capability(SimpleNamespace(major=8, minor=0))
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
    layer = m.PPUDeepseekV4MegaAttnAttention(_config())
    layer.wo_a = SimpleNamespace(
        weight=Buffer((1024, 4096), "int8" if int8 else "bfloat16")
    )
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
    width = 1 if per_token or int8 else 32
    data_dtype = "int8" if int8 else "float8_e4m3fn"
    scale_dtype = "float32" if width == 1 else "int32"
    output = SimpleNamespace(
        data=Buffer((capacity, 8, 4096), data_dtype),
        scale=Buffer((capacity, 8, width), scale_dtype),
    )
    data, scale = output.data, output.scale
    calls = []

    def prefill(**kw):
        calls.append(kw)
        t = kw["q"].shape[0]
        if path == "direct":
            assert kw["out_data"].owner is data
            assert kw["out_scale"].owner is scale
            assert kw["out_data"].shape == (t, 8, 4096)
            assert kw["out_scale"].shape == (t, 8, width)
            return kw["out_data"], kw["out_scale"], None, None
        assert "out_data" not in kw and "out_scale" not in kw
        if int8:
            assert kw["num_per_channels"] == -4096
        return (
            Buffer((t, 8, 4096), data_dtype),
            Buffer((t, 8, width), scale_dtype),
            None,
            None,
        )

    if path == "mocked":
        # A substituted kernel boundary must not need an installed wheel.
        monkeypatch.setattr(m, "_fused_api", lambda: pytest.fail("unexpected probe"))
        monkeypatch.setattr(m, "_call_fused", lambda entry, **kw: prefill(**kw))
    else:
        api = SimpleNamespace(prefill=prefill)
        if path != "legacy":
            api.PREFILL_OUTPUT_ABI = 1
        monkeypatch.setattr(m, "_fused_api", lambda: api)
    layer._forward_prefill_mega(
        Buffer((7, 64, 512)), Buffer((7,)), None, swa, output, token_base
    )
    assert output.data is data and output.scale is scale
    assert len(calls) == chunks
    expected = (
        [(token_base, 7)] if chunks == 1 else [(token_base, 3), (token_base + 3, 4)]
    )
    if path == "direct":
        assert data.copies == scale.copies == []
        for name in ("out_data", "out_scale"):
            assert [(c[name].offset, c[name].shape[0]) for c in calls] == expected
    else:
        assert data.copies == scale.copies == expected
