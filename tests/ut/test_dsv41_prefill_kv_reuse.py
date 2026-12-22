# SPDX-License-Identifier: Apache-2.0
"""Exercise the real prefill body with observable KV data and no device imports."""

from itertools import product
from math import prod
from types import SimpleNamespace as NS

import pytest

from tests.ut import test_dsv41_fused_attn_gate as gate_tests

gate = gate_tests.gate


class Tensor:
    """Small strided-view double; writes through a slice affect its parent."""

    def __init__(self, shape, storage=None, offsets=None):
        self.shape = tuple(shape)
        self.storage = [None] * prod(shape) if storage is None else storage
        self.offsets = list(range(prod(shape))) if offsets is None else offsets

    def __getitem__(self, key):
        keys = key if isinstance(key, tuple) else (key,)
        keys += (slice(None),) * (len(self.shape) - len(keys))
        axes = [list(range(n))[k] for n, k in zip(self.shape, keys, strict=False)]
        shape = tuple(len(a) for a in axes if isinstance(a, list))
        axes = [a if isinstance(a, list) else [a] for a in axes]
        strides = [prod(self.shape[i + 1 :]) for i in range(len(self.shape))]
        offsets = [
            self.offsets[sum(i * s for i, s in zip(index, strides, strict=False))]
            for index in product(*axes)
        ]
        return Tensor(shape, self.storage, offsets)

    def view(self, *shape):
        shape = tuple(
            len(self.offsets) // -prod(shape) if n == -1 else n for n in shape
        )
        assert prod(shape) == len(self.offsets)
        return Tensor(shape, self.storage, self.offsets)

    def unsqueeze(self, dim):
        return self.view(*self.shape[:dim], 1, *self.shape[dim:])

    def to(self, dtype):
        return self

    def copy_(self, source):
        assert len(self.offsets) == len(source.offsets)
        for dst, value in zip(self.offsets, source.values(), strict=False):
            self.storage[dst] = value

    def fill_(self, value):
        for i in self.offsets:
            self.storage[i] = value

    def values(self):
        return [self.storage[i] for i in self.offsets]


class Ints(list):
    def __getitem__(self, key):
        value = super().__getitem__(key)
        return Ints(value) if isinstance(key, slice) else value

    def __floordiv__(self, value):
        return Ints(i // value for i in self)


class Workspace:
    """The manager API double can evict retained data or change execution lane."""

    def __init__(self):
        self.slots = {}
        self.lane = 0
        self.retained_calls = 0

    def get_simultaneous(self, *specs):
        return [Tensor(shape) for shape, dtype in specs]

    def get_retained(self, key, shape, dtype):
        self.retained_calls += 1
        previous = self.slots.get(self.lane)
        intact = previous is not None and previous[:2] == (key, shape)
        tensor = previous[2] if intact else Tensor(shape)
        self.slots[self.lane] = (key, shape, tensor)
        return tensor, intact

    def evict(self):
        self.slots.pop(self.lane, None)


@pytest.fixture(params=[0, 1], ids=["allocating-output", "caller-owned-output"])
def prefill(gate, modules, monkeypatch, request):
    mod = gate.module
    monkeypatch.setattr(mod.torch, "int32", "int32", raising=False)
    monkeypatch.setattr(mod.torch, "bfloat16", "bf16", raising=False)
    state = NS(context=NS(additional_kwargs={}), gathers=[], inputs=[], topks=[])
    modules("vllm.forward_context", get_forward_context=lambda: state.context)
    state.workspace = Workspace()
    monkeypatch.setattr(mod, "current_workspace_manager", lambda: state.workspace)
    monkeypatch.setattr(mod, "_fused_api", lambda: NS(PREFILL_OUTPUT_ABI=request.param))

    def gather(out, cache, *, seq_lens, gather_lens, block_table, block_size, offset):
        state.gathers.append((cache.kind, cache.value, offset, tuple(seq_lens)))
        # A different sentinel for each layer/source makes a stale or overwritten
        # view observable at the attention call, beyond merely counting gathers.
        if gather_lens is None:
            out.fill_(cache.value)
        else:
            out[:, offset:].fill_(cache.value)

    def combine(topk, *args, out):
        state.topks.append(topk.values())
        out[0].fill_(topk.values()[0])
        out[1].fill_(1)
        return out

    def fused(kind, **kwargs):
        assert kind == "prefill"
        state.inputs.append((kwargs["kv"].values(), kwargs["indices"].values()))
        if request.param == 1:
            kwargs["out_data"].fill_(0)
            kwargs["out_scale"].fill_(0)
            return kwargs["out_data"], kwargs["out_scale"], None, None
        assert "out_data" not in kwargs and "out_scale" not in kwargs
        result = Tensor((kwargs["q"].shape[0],))
        result.fill_(0)
        return result, result, None, None

    monkeypatch.setattr(mod, "dequantize_and_gather_k_cache", gather)
    monkeypatch.setattr(mod, "combine_topk_swa_indices", combine)
    monkeypatch.setattr(mod, "_call_fused", fused)
    monkeypatch.setattr(
        mod,
        "_token_slice",
        lambda out, start, end: NS(
            data=out.data[start:end], scale=out.scale[start:end]
        ),
    )
    state.cache = NS(kind="compressed", value=10)
    state.flash = NS(block_table=Ints([0]), block_size=64)
    state.plan = [(0, 1, 4, 6)]
    state.metadata = NS(
        num_decodes=0,
        num_decode_tokens=0,
        num_prefill_tokens=2,
        prefill_seq_lens=Ints([4]),
        prefill_gather_lens=Ints([2]),
        query_start_loc_cpu=Ints([0, 2]),
        query_start_loc=Ints([0, 2]),
        block_table=Ints([0]),
        block_size=64,
        get_prefill_chunk_plan=lambda **kwargs: state.plan,
    )

    def run(*, source=False, prefix="model.layers.2.attn", ratio=1, swa=20, topk=0):
        metadata = state.metadata
        rows = metadata.num_prefill_tokens
        decode = metadata.num_decode_tokens
        indices = Tensor((rows + decode, 2))
        indices.fill_(topk)
        layer = NS(
            _head_split_prefill=False,
            compress_ratio=ratio,
            is_kv_source=source,
            compressed_cache_prefix=prefix,
            _compressed_kv_cache=lambda: state.cache,
            swa_cache_layer=NS(kv_cache=NS(kind="swa", value=swa, shape=(1, 528))),
            topk_indices_buffer=indices,
            PREFILL_CHUNK_SIZE=1,
            max_num_batched_tokens=rows + decode,
            window_size=2,
            rotary_emb=NS(cos_sin_cache=object()),
            n_wv_group=1,
            scale=1,
            attn_sink=object(),
            _uses_channelwise_o_proj=False,
        )
        mod.PPUDeepseekV4MegaAttnAttention._forward_prefill_mega(
            layer,
            Tensor((rows, 1, 2)),
            Tensor((rows,)),
            state.flash,
            metadata,
            NS(data=Tensor((rows + decode,)), scale=Tensor((rows + decode,))),
            decode,
        )

    state.run = run
    state.compressed = lambda: [g for g in state.gathers if g[0] == "compressed"]
    return state


def test_reuse_keeps_compressed_values_but_refreshes_swa_and_topk(prefill):
    prefill.run(source=True)
    for i in range(1, 6):
        prefill.run(swa=20 + i, topk=i)
    assert len(prefill.compressed()) == 1
    assert len(prefill.gathers) == 7  # one compressed gather + six layer-local SWA
    for i, (kv, indices) in enumerate(prefill.inputs):
        assert kv == [10] * 8 + [20 + i] * 4
        assert set(indices) == {i}


def test_flash_topology_gathers_four_sources_and_all_forty_swa_layers(prefill):
    source_ids = (2, 8, 14, 20)
    for layer in range(40):
        if layer < 2:
            prefill.plan = [(0, 1, 0, 2)]
            prefill.run(ratio=0, swa=100 + layer)
            continue
        source = max(i for i in source_ids if i <= layer)
        prefill.cache.value = source
        prefill.plan = [(0, 1, 4, 6)]
        prefill.run(
            source=layer in source_ids,
            prefix=f"model.layers.{source}.attn",
            ratio=2 if layer < 20 else 1,
            swa=100 + layer,
            topk=layer,
        )
        assert prefill.inputs[-1][0] == [source] * 8 + [100 + layer] * 4
    assert len(prefill.compressed()) == 4
    assert sum(kind == "swa" for kind, *_ in prefill.gathers) == 40


@pytest.mark.parametrize(
    "invalidate", ["source", "forward", "scratch", "prefix", "ratio", "block", "lane"]
)
def test_invalidation_never_reuses_stale_kv(prefill, invalidate):
    prefill.run(source=True)
    prefill.cache.value = 99
    kwargs = {}
    if invalidate == "source":
        kwargs["source"] = True
    elif invalidate == "forward":
        # Same metadata and KV objects, new step; no preceding source call.
        prefill.context = NS(additional_kwargs={})
    elif invalidate == "scratch":
        prefill.workspace.evict()
    elif invalidate == "prefix":
        kwargs["prefix"] = "model.layers.8.attn"
    elif invalidate == "ratio":
        kwargs["ratio"] = 2
    elif invalidate == "block":
        prefill.flash.block_size = 128
    else:
        prefill.workspace.lane = 1
    prefill.run(**kwargs)
    assert len(prefill.compressed()) == 2
    assert prefill.inputs[-1][0] == [99] * 8 + [20] * 4


def test_multichunk_prefill_regathers_evicted_chunks_with_bounded_storage(prefill):
    prefill.plan = [(0, 1, 4, 6), (1, 2, 6, 8)]
    prefill.metadata.num_prefill_tokens = 4
    prefill.metadata.prefill_seq_lens = Ints([4, 6])
    prefill.metadata.prefill_gather_lens = Ints([2, 2])
    prefill.metadata.query_start_loc = Ints([0, 2, 4])
    prefill.metadata.query_start_loc_cpu = Ints([0, 2, 4])
    prefill.metadata.block_table = prefill.flash.block_table = Ints([0, 1])
    prefill.run(source=True)
    prefill.run(swa=30)
    assert len(prefill.compressed()) == 4
    assert prefill.inputs[-2][0] == [10] * 8 + [30] * 4
    assert prefill.inputs[-1][0] == [10] * 12 + [30] * 4
    assert len(prefill.workspace.slots) == 1


def test_swa_only_never_retains_another_layers_local_cache(prefill):
    prefill.plan = [(0, 1, 0, 2)]
    prefill.run(ratio=0, swa=20)
    prefill.run(ratio=0, swa=30)
    assert not prefill.compressed()
    assert prefill.workspace.retained_calls == 0
    assert prefill.inputs[-1][0] == [30] * 4


def test_older_workspace_api_keeps_always_gather_behavior(prefill):
    prefill.workspace = NS(get_simultaneous=prefill.workspace.get_simultaneous)
    prefill.run(source=True)
    prefill.run()
    assert len(prefill.compressed()) == 2
    assert prefill.inputs[0][0] == prefill.inputs[1][0]


def test_mixed_decode_prefill_offsets_and_actual_sequence_lengths(prefill):
    prefill.metadata.num_decodes = 1
    prefill.metadata.num_decode_tokens = 3
    prefill.metadata.query_start_loc = Ints([0, 3, 5])
    prefill.metadata.query_start_loc_cpu = Ints([0, 3, 5])
    prefill.metadata.block_table = prefill.flash.block_table = Ints([7, 0])
    prefill.run(source=True)
    prefill.run(swa=30)
    assert len(prefill.compressed()) == 1
    assert prefill.inputs[-1][0] == [10] * 8 + [30] * 4
