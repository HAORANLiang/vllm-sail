# SPDX-License-Identifier: Apache-2.0
"""Benchmark-only SGLang-compatible routing; importing this needs no device."""

from __future__ import annotations

from dataclasses import dataclass

import vllm_sail.envs as envs


def simulation_mode() -> str | None:
    uniform = envs.VLLM_SAIL_SIMULATE_UNIFORM_EXPERTS
    round_robin = envs.VLLM_SAIL_SIMULATE_ROUND_ROBIN_EXPERTS
    if uniform and round_robin:
        raise ValueError(
            "VLLM_SAIL_SIMULATE_UNIFORM_EXPERTS and "
            "VLLM_SAIL_SIMULATE_ROUND_ROBIN_EXPERTS are mutually exclusive"
        )
    return "uniform" if uniform else "round_robin" if round_robin else None


@dataclass(frozen=True)
class RoutingSimulation:
    mode: str
    num_ranks: int = 1
    layer_id: int = 0
    token_shard_rank: int = 0
    num_token_shards: int = 1

    @property
    def deal_offset(self) -> int:
        rank_rotation = (
            self.token_shard_rank * max(self.num_ranks, self.num_token_shards)
        ) // self.num_token_shards
        return self.layer_id + rank_rotation + self.token_shard_rank * self.num_ranks

    def validate(self, num_experts: int, k: int) -> None:
        if self.mode not in ("uniform", "round_robin"):
            raise ValueError(f"Unknown routing simulation: {self.mode}")
        if not 0 <= self.token_shard_rank < self.num_token_shards:
            raise ValueError("Invalid routing simulation token shard")
        if self.num_ranks < 1 or num_experts < 1 or num_experts % self.num_ranks:
            raise ValueError("Logical experts must be divisible by the EP size")
        if not 0 <= k <= num_experts:
            raise ValueError("Routing top-k must be between zero and logical experts")

    def apply(self, ids, weights, num_experts: int, *, padding=None, seed=None):
        """Override logical routes in place, before padding/EPLB/capture consumers."""
        if ids.shape != weights.shape or len(ids.shape) != 2:
            raise ValueError(
                "Routing IDs and weights must have matching [tokens, k] shapes"
            )
        self.validate(num_experts, ids.shape[1])
        if ids.shape[0] == 0 or ids.shape[1] == 0:
            return
        from vllm_sail.model_executor.layers.fused_moe.routing_simulation_kernel import (
            simulate_routing,
        )

        simulate_routing(ids, weights, num_experts, self, padding=padding, seed=seed)


def distributed_simulation(
    mode: str, layer_name: str, sequence_parallel: bool, num_ranks: int
):
    """Identify distinct DP/PCP/SP token shards, excluding replicated TP rows."""
    from vllm.distributed import get_dp_group, get_pcp_group, get_tp_group
    from vllm.model_executor.models.utils import extract_layer_index

    dp, pcp, tp = get_dp_group(), get_pcp_group(), get_tp_group()
    shard_rank = dp.rank_in_group * pcp.world_size + pcp.rank_in_group
    shards = dp.world_size * pcp.world_size
    if sequence_parallel:
        shard_rank = shard_rank * tp.world_size + tp.rank_in_group
        shards *= tp.world_size
    return RoutingSimulation(
        mode, num_ranks, extract_layer_index(layer_name), shard_rank, shards
    )
