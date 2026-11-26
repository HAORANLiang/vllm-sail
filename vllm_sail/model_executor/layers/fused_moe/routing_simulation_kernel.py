# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Adapted from SGLang 7d996300b9, srt/layers/moe/topk.py.

One launch overwrites routes and weights. The eager launch seed is captured as
a scalar by CUDA graphs, so graph replays retain the captured routing fixture.
"""

from vllm.triton_utils import tl, triton

_uniform_seed = 0


@triton.jit
def _simulate_kernel(
    ids,
    weights,
    padding,
    num_experts,
    step,
    num_ranks,
    experts_per_rank,
    deal_offset,
    seed,
    shard_rank,
    num_shards,
    stride_it,
    stride_ik,
    stride_wt,
    stride_wk,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    RANDOM: tl.constexpr,
    HAS_PADDING: tl.constexpr,
):
    t = tl.program_id(0)
    j = tl.arange(0, BLOCK_K)
    mask = j < K
    if RANDOM:
        global_t = t * num_shards + shard_rank
        base = (tl.rand(seed, global_t) * num_experts).to(tl.int32)
        gid = (base + j * step) % num_experts
    else:
        deal = t * K + j + deal_offset
        gid = (deal % num_ranks) * experts_per_rank + (
            deal // num_ranks
        ) % experts_per_rank
    # Preserve invalid routes already emitted by an upstream padding-aware
    # router, and also honor vLLM's possibly non-contiguous padding rows.
    old_id = tl.load(ids + t * stride_it + j * stride_ik, mask, other=-1)
    invalid = old_id < 0
    if HAS_PADDING:
        invalid = invalid | tl.load(padding + t)
    tl.store(ids + t * stride_it + j * stride_ik, tl.where(invalid, -1, gid), mask)
    tl.store(
        weights + t * stride_wt + j * stride_wk, tl.where(invalid, 0.0, 1.0 / K), mask
    )


def simulate_routing(ids, weights, num_experts, config, *, padding=None, seed=None):
    global _uniform_seed
    random = config.mode == "uniform"
    if seed is None:
        seed = _uniform_seed if random else 0
        if random:
            _uniform_seed = (_uniform_seed + 1) & 0x7FFFFFFF
    tokens, k = ids.shape
    _simulate_kernel[(tokens,)](
        ids,
        weights,
        padding if padding is not None else ids,
        num_experts,
        max(num_experts // k, 1),
        config.num_ranks,
        num_experts // config.num_ranks,
        config.deal_offset,
        seed,
        config.token_shard_rank,
        config.num_token_shards,
        ids.stride(0),
        ids.stride(1),
        weights.stride(0),
        weights.stride(1),
        K=k,
        BLOCK_K=triton.next_power_of_2(k),
        RANDOM=random,
        HAS_PADDING=padding is not None,
    )
