# SPDX-License-Identifier: Apache-2.0
"""Buffer ownership at the PPU MegaAttention -> WO-A boundary (CPU only)."""

from copy import copy
from enum import Enum, auto
from types import SimpleNamespace

import pytest

from tests.ut.test_dsv41_fused_attn_gate import _config, gate  # noqa: F401


class Mode(Enum):
    NONE = auto()
    PIECEWISE = auto()
    FULL = auto()


class Tensor:
    def __init__(self, *shape, dtype=None):
        self.shape = shape
        self.dtype = dtype
        self.copies = []
        self.zeros = []

    def to(self, dtype):
        return self

    def view(self, *shape):
        return Tensor(*shape, dtype=self.dtype)

    def unsqueeze(self, dim):
        return self

    def copy_(self, source):
        self.copies.append(source)

    def __getitem__(self, key):
        return SimpleNamespace(zero_=lambda: self.zeros.append(key.start))


@pytest.fixture
def decode(gate, modules, monkeypatch):  # noqa: F811
    module = gate.module
    monkeypatch.setattr(module.torch, "uint8", "uint8", raising=False)
    monkeypatch.setattr(module.torch, "float8_e4m3fn", "float8_e4m3fn", raising=False)
    state = SimpleNamespace(capture=None)
    modules(
        "vllm.compilation.breakable_cudagraph",
        BreakableCUDAGraphCapture=SimpleNamespace(current=lambda: state.capture),
    )
    modules("vllm.config", CUDAGraphMode=Mode)
    swa = SimpleNamespace(
        num_decode_tokens=4,
        num_prefill_tokens=0,
        decode_swa_indices=Tensor(4, 128),
        decode_swa_lens=Tensor(4),
    )
    compressed = object()
    context = SimpleNamespace(
        attn_metadata={"swa": swa, "compressed": compressed},
        cudagraph_runtime_mode=Mode.NONE,
    )
    modules("vllm.forward_context", get_forward_context=lambda: context)
    layer = module.PPUDeepseekV4MegaAttnAttention(_config())
    layer.wo_a = SimpleNamespace(weight=Tensor(1024, 4096, dtype="bfloat16"))
    layer.compress_ratio = 2
    layer.padded_heads = 64
    layer.n_wv_group = 8
    layer.compressed_cache_prefix = "compressed"
    layer.swa_cache_layer = SimpleNamespace(
        prefix="swa", kv_cache=Tensor(8, 64, 528, dtype="float8_e4m3fn")
    )
    layer.rotary_emb = SimpleNamespace(cos_sin_cache=Tensor(128, 64))
    layer.scale = 0.125
    layer.attn_sink = Tensor(64)
    cache_calls = []

    def caches(flashmla, swa_metadata):
        cache_calls.append((flashmla, swa_metadata))
        return None, None, None

    layer._decode_compressed_kv_and_topk = caches
    result = Tensor(4, 8, 4096), Tensor(4, 8, 1, dtype="float32")
    calls = []

    def fused(kind, **kwargs):
        calls.append((kind, kwargs))
        return *state.result, Tensor(4, 64)

    monkeypatch.setattr(module, "_call_fused", fused)
    fallback = []

    def upstream(self, q, kv, positions, output):
        fallback.append(output)

    monkeypatch.setattr(
        module.DeepseekV4MegaAttnAttention, "forward_mqa", upstream, raising=False
    )
    output = SimpleNamespace(
        data=Tensor(4, 8, 4096),
        scale=Tensor(4, 8, 1, dtype="float32"),
        quant_key=object(),
        orig_shape=(4, 8, 4096),
        orig_dtype="bfloat16",
    )
    state.__dict__.update(
        module=module,
        layer=layer,
        swa=swa,
        compressed=compressed,
        context=context,
        result=result,
        calls=calls,
        cache_calls=cache_calls,
        fallback=fallback,
        output=output,
        q=Tensor(4, 64, 512),
        positions=Tensor(4),
    )
    return state


@pytest.mark.parametrize(
    "mode,capturing", [(Mode.NONE, False), (Mode.FULL, False), (Mode.FULL, True)]
)
@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_decode_hands_kernel_buffers_to_projection(
    decode, mode, capturing, per_token, compressed
):
    d = decode
    d.context.cudagraph_runtime_mode = mode
    d.capture = object() if capturing else None
    d.layer._uses_channelwise_o_proj = per_token
    if not compressed:
        d.layer.compressed_cache_prefix = None
        d.layer.compress_ratio = 0
    d.result = (
        Tensor(4, 8, 4096),
        Tensor(4, 8, 1 if per_token else 32, dtype="float32" if per_token else "int32"),
    )
    old_data, old_scale = d.output.data, d.output.scale
    metadata = d.output.quant_key, d.output.orig_shape, d.output.orig_dtype
    d.layer.forward_mqa(d.q, None, d.positions, d.output)

    assert d.output.data is d.result[0]
    assert d.output.scale is d.result[1]
    assert (d.output.quant_key, d.output.orig_shape, d.output.orig_dtype) == metadata
    assert old_data.copies == old_scale.copies == []
    assert not d.fallback
    assert d.cache_calls == [(d.compressed if compressed else None, d.swa)]
    assert len(d.calls) == 1
    assert d.calls[0][0] == "decode"
    assert d.calls[0][1]["num_per_channels"] == (4096 if per_token else 32)


@pytest.mark.parametrize(
    "case",
    [
        "partial",
        "partial_capture",
        "none_capture",
        "mixed",
        "prefill",
        "padded",
        "idle",
        "warmup",
        "int8",
        "direct_int_kv",
    ],
)
def test_in_place_contract_is_preserved(decode, case):
    d = decode
    if case.startswith("partial"):
        d.context.cudagraph_runtime_mode = Mode.PIECEWISE
    if case.endswith("capture"):
        d.capture = object()
    if case == "mixed":
        d.swa.num_decode_tokens, d.swa.num_prefill_tokens = 2, 2
    if case == "prefill":
        d.swa.num_decode_tokens, d.swa.num_prefill_tokens = 0, 4
    if case == "padded":
        d.swa.num_decode_tokens = 3
    if case == "idle":
        d.swa.num_decode_tokens = 0
    if case == "warmup":
        d.context.attn_metadata = None
    if case == "int8":
        d.layer.wo_a.weight.dtype = "int8"
    if case == "direct_int_kv":
        d.layer._direct_int_kv = True
    data, scale = d.output.data, d.output.scale
    d.layer.forward_mqa(d.q, None, d.positions, d.output)
    assert d.fallback == [d.output]
    assert not d.calls
    assert d.output.data is data
    assert d.output.scale is scale
    if case != "warmup":
        active = d.swa.num_decode_tokens + d.swa.num_prefill_tokens
        assert data.zeros == scale.zeros == [active]


@pytest.mark.parametrize("warmup", [False, True])
def test_direct_capture_replays_into_static_buffers(decode, monkeypatch, warmup):
    d = decode
    # weak_ref() creates new tensor objects sharing the caller's storage.
    # The eager closure keeps these same objects for capture and every replay.
    data, scale = d.output.data, d.output.scale
    weak_out = SimpleNamespace(data=copy(data), scale=copy(scale))

    def upstream(self, q, kv, positions, output):
        if d.context.attn_metadata is not None:
            self._forward_decode_mega(q, positions, None, d.swa, output)

    monkeypatch.setattr(d.module.DeepseekV4MegaAttnAttention, "forward_mqa", upstream)
    metadata = d.context.attn_metadata
    if warmup:
        d.context.attn_metadata = None
    d.capture = object()
    d.layer.forward_mqa(d.q, None, d.positions, weak_out)
    if not warmup:
        assert (data.copies[-1], scale.copies[-1]) == d.result

    d.capture = None
    d.context.attn_metadata = metadata
    for _ in range(2):
        d.result = Tensor(4, 8, 4096), Tensor(4, 8, 1, dtype="float32")
        d.layer.forward_mqa(d.q, None, d.positions, weak_out)
        assert data.copies[-1:] == [d.result[0]]
        assert scale.copies[-1:] == [d.result[1]]

    # An unrelated eager call on the same layer can still rebind.
    d.layer.forward_mqa(d.q, None, d.positions, d.output)
    assert (d.output.data, d.output.scale) == d.result


def test_decode_segment_copies_into_callers_buffers(decode):
    d = decode
    result = d.layer._forward_decode_mega(d.q, d.positions, None, d.swa, d.output)
    assert result is None
    assert d.output.data.copies == [d.result[0]]
    assert d.output.scale.copies == [d.result[1]]


def test_eager_calls_do_not_cache_previous_output_buffers(decode):
    d = decode
    d.layer.forward_mqa(d.q, None, d.positions, d.output)
    previous = d.output.data, d.output.scale
    d.result = Tensor(4, 8, 4096), Tensor(4, 8, 1)
    d.layer.forward_mqa(d.q, None, d.positions, d.output)
    assert d.output.data is d.result[0] and d.output.data is not previous[0]
    assert d.output.scale is d.result[1] and d.output.scale is not previous[1]
