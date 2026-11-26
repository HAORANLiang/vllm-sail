# SPDX-License-Identifier: Apache-2.0
"""Compare simulated routes with independent references on a real device."""

import pytest

pytestmark = [pytest.mark.ppu]


@pytest.mark.parametrize(
    "tokens,k,experts,ranks,shard,shards,layer",
    [
        (1, 6, 384, 8, 0, 8, 0),
        (16, 6, 384, 8, 3, 8, 4),
        (17, 6, 384, 4, 1, 2, 7),
        (257, 8, 256, 8, 7, 8, 42),
        (3, 3, 9, 3, 0, 1, 1),
    ],
)
@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_round_robin(tokens, k, experts, ranks, shard, shards, layer, dtype):
    import torch

    from vllm_sail.model_executor.layers.fused_moe.routing_simulation import (
        RoutingSimulation,
    )

    ids = torch.zeros((tokens, k), dtype=getattr(torch, dtype), device="cuda")
    weights = torch.empty((tokens, k), device="cuda")
    config = RoutingSimulation("round_robin", ranks, layer, shard, shards)
    config.apply(ids, weights, experts)
    offset = layer + shard * max(ranks, shards) // shards + shard * ranks
    deal = torch.arange(tokens * k).reshape(tokens, k) + offset
    expected = deal.remainder(ranks) * (experts // ranks) + (deal // ranks).remainder(
        experts // ranks
    )
    torch.testing.assert_close(ids.cpu().long(), expected, atol=0, rtol=0)
    torch.testing.assert_close(weights, torch.full_like(weights, 1 / k))
    counts = torch.bincount(
        (ids.cpu().long() // (experts // ranks)).flatten(), minlength=ranks
    )
    assert (counts.max() - counts.min()).item() <= 1
    assert all(len(set(row)) == k for row in ids.cpu().tolist())


def test_uniform_distribution_strides_and_seed():
    import torch

    from vllm_sail.model_executor.layers.fused_moe.routing_simulation import (
        RoutingSimulation,
    )

    tokens, k, experts = 32768, 6, 384
    ids = torch.zeros((tokens, k * 2), dtype=torch.int32, device="cuda")[:, ::2]
    weights = torch.empty((k, tokens), device="cuda").T
    config = RoutingSimulation("uniform", 8, 4, 3, 8)
    config.apply(ids, weights, experts, seed=18)
    first = ids.clone()
    delta = (ids[:, 1:] - ids[:, :1]).remainder(experts)
    expected = (torch.arange(1, k, device="cuda") * (experts // k)).expand(tokens, -1)
    torch.testing.assert_close(delta.long(), expected, atol=0, rtol=0)
    torch.testing.assert_close(weights, torch.full_like(weights, 1 / k))
    counts = torch.bincount(ids.long().flatten(), minlength=experts).float()
    assert (
        (counts - tokens * k / experts).abs().max() / (tokens * k / experts)
    ).item() < 0.25
    config.apply(ids, weights, experts, seed=18)
    assert torch.equal(first, ids)
    config.apply(ids, weights, experts, seed=19)
    assert not torch.equal(first, ids)


@pytest.mark.parametrize("mode", ["uniform", "round_robin"])
def test_padding_and_graph_replay(mode):
    import torch

    from vllm_sail.model_executor.layers.fused_moe.routing_simulation import (
        RoutingSimulation,
    )

    ids = torch.zeros((17, 6), dtype=torch.int64, device="cuda")
    weights = torch.empty((17, 6), device="cuda")
    padding = torch.zeros(17, dtype=torch.bool, device="cuda")
    padding[3] = True
    config = RoutingSimulation(mode, 8, 4, 2, 8)

    def run():
        ids.zero_()  # Native routing would refresh these on every replay.
        config.apply(ids, weights, 384, padding=padding)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    first = ids.clone()
    graph.replay()
    assert torch.equal(ids, first)
    assert (ids[3] == -1).all() and (weights[3] == 0).all()
    padding.zero_()
    padding[5] = True
    graph.replay()
    assert (ids[3] >= 0).all() and (weights[3] > 0).all()
    assert (ids[5] == -1).all() and (weights[5] == 0).all()
    ids[7] = -1
    config.apply(ids, weights, 384)
    assert (ids[7] == -1).all() and (weights[7] == 0).all()
