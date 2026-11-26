# SPDX-License-Identifier: Apache-2.0
"""Routing configuration and integration contracts without torch/vLLM."""

import sys
from types import SimpleNamespace as NS

import pytest

from tests.support.modules import load_patch
from tests.support.source import function
from vllm_sail.model_executor.layers.fused_moe.routing_simulation import (
    RoutingSimulation,
    distributed_simulation,
    simulation_mode,
)
from vllm_sail.patch.utils import original_of

PATCH = "vllm_sail/patch/enhancement/moe_routing_simulation.py"
BASE = "vllm.model_executor.layers.fused_moe.router.base_router"
RUNNER = "vllm.model_executor.layers.fused_moe.runner.moe_runner"
ROUTER = "vllm.model_executor.layers.fused_moe.router.fused_moe_router"
MODEL = "vllm.models.deepseek_v4.nvidia.model"


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for prefix in ("VLLM_SAIL_", "VLLM_PPU_"):
        for suffix in ("SIMULATE_UNIFORM_EXPERTS", "SIMULATE_ROUND_ROBIN_EXPERTS"):
            monkeypatch.delenv(prefix + suffix, raising=False)


def test_lazy_modes_and_alias_precedence(monkeypatch):
    assert simulation_mode() is None
    monkeypatch.setenv("VLLM_PPU_SIMULATE_UNIFORM_EXPERTS", "1")
    assert simulation_mode() == "uniform"
    monkeypatch.setenv("VLLM_SAIL_SIMULATE_UNIFORM_EXPERTS", "0")
    assert simulation_mode() is None
    monkeypatch.setenv("VLLM_SAIL_SIMULATE_ROUND_ROBIN_EXPERTS", "1")
    assert simulation_mode() == "round_robin"
    monkeypatch.setenv("VLLM_SAIL_SIMULATE_UNIFORM_EXPERTS", "1")
    with pytest.raises(ValueError, match="mutually exclusive"):
        simulation_mode()


def test_disabled_install_has_no_optional_imports(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setitem(sys.modules, "torch", None)
    load_patch(PATCH).install()


@pytest.mark.parametrize(
    "experts,k,ranks", [(0, 1, 1), (8, 9, 1), (8, 2, 3), (8, 2, 0)]
)
def test_invalid_topologies(experts, k, ranks):
    with pytest.raises(ValueError):
        RoutingSimulation("uniform", ranks).validate(experts, k)


def test_empty_batches_do_not_import_kernel(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", None)
    for shape in ((0, 6), (4, 0)):
        tensor = NS(shape=shape)
        RoutingSimulation("uniform").apply(tensor, tensor, 384)


@pytest.mark.parametrize("sp,rank,shards", [(False, 3, 4), (True, 7, 8)])
def test_distinct_token_shards_exclude_replicated_tp(modules, sp, rank, shards):
    modules(
        "vllm.distributed",
        get_dp_group=lambda: NS(world_size=2, rank_in_group=1),
        get_pcp_group=lambda: NS(world_size=2, rank_in_group=1),
        get_tp_group=lambda: NS(world_size=2, rank_in_group=1),
    )
    modules("vllm.model_executor.models.utils", extract_layer_index=lambda _: 4)
    config = distributed_simulation("round_robin", "model.layers.4", sp, 8)
    assert (config.token_shard_rank, config.num_token_shards) == (rank, shards)
    assert config.deal_offset == 4 + rank * max(8, shards) // shards + rank * 8


@pytest.fixture
def integration(modules, monkeypatch):
    events = []
    ids, weights = NS(shape=(3, 2)), object()

    class Router:
        @property
        def supports_monolithic_kernels(self):
            return True

    class BaseRouter(Router):
        def _compute_routing(self, *args, **kwargs):
            events.append("native")
            return weights, ids

    class Runner:
        def __init__(self, router):
            self.router = router
            self.layer_name = "model.layers.4.mlp"
            self.moe_config = NS(is_sequence_parallel=False, ep_size=4)

    class Model:
        prefix = "model.layers.4.mlp"
        use_sequence_parallel = False
        ep_size = 4

        def _init_mega_moe_experts(self):
            self.experts = NS()

    modules(ROUTER, FusedMoERouter=Router)
    modules(BASE, BaseRouter=BaseRouter, get_moe_padding_mask=lambda _: "padding")
    modules(RUNNER, MoERunner=Runner)
    modules(MODEL, DeepseekV4MoE=Model)
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: True))
    modules("vllm.envs", VLLM_MOE_ROUTING_SIMULATION_STRATEGY=None)
    modules("vllm.logger", init_logger=lambda _: NS(warning=lambda *args: None))
    patch = load_patch(PATCH)

    def apply(i, w, e, **kw):
        assert (i, w, e, kw) == (ids, weights, 384, {"padding": "padding"})
        events.append("override")

    sim = NS(apply=apply)
    monkeypatch.setattr(patch, "distributed_simulation", lambda *args: sim)
    monkeypatch.setenv("VLLM_SAIL_SIMULATE_UNIFORM_EXPERTS", "1")
    return NS(
        patch=patch,
        router=BaseRouter,
        runner=Runner,
        model=Model,
        events=events,
        ids=ids,
        weights=weights,
        sim=sim,
    )


def test_installed_wrappers_and_original_markers(integration):
    h = integration
    originals = h.runner.__init__, h.model._init_mega_moe_experts
    h.patch.install()
    h.patch.install()  # Public installer is idempotent.
    assert (
        original_of(h.runner.__init__, RUNNER + ".MoERunner.__init__") is originals[0]
    )
    assert (
        original_of(
            h.model._init_mega_moe_experts,
            MODEL + ".DeepseekV4MoE._init_mega_moe_experts",
        )
        is originals[1]
    )
    router = h.runner(h.router()).router
    assert not router.supports_monolithic_kernels
    assert router._compute_routing(None, NS(shape=(3, 384))) == (h.weights, h.ids)
    assert h.events == ["native", "override"]
    moe = h.model()
    moe.gate = NS(tid2eid=None)
    moe._init_mega_moe_experts()
    assert moe.experts._routing_simulation is h.sim
    # Reapplying the actual patches, bypassing the public guard, fails.
    h.patch._installed = False
    with pytest.raises(RuntimeError):
        h.patch.install()


def test_hash_routes_remain_native(integration):
    h = integration
    h.patch.install()
    router = h.router()
    router._hash_indices_table = object()
    original = router._compute_routing
    assert h.runner(router).router._compute_routing == original
    moe = h.model()
    moe.gate = NS(tid2eid=object())
    moe._init_mega_moe_experts()
    assert not hasattr(moe.experts, "_routing_simulation")


@pytest.mark.upstream_source
def test_override_precedes_capture_and_eplb(integration, upstream_source_root):
    h = integration
    h.patch.install()
    router = h.runner(h.router()).router
    router._validate_eplb_state = lambda: None
    router.capture_fn = lambda ids: h.events.append("capture")

    def map_ids(ids):
        h.events.append("map")
        assert ids is h.ids
        return "physical"

    router._apply_eplb_mapping = map_ids
    router._convert_indices_dtype = lambda ids, dtype: ids
    select = function(
        upstream_source_root / (BASE.replace(".", "/") + ".py"),
        "BaseRouter._select_experts",
        {},
    )
    assert select(router, None, NS(shape=(3, 384))) == (h.weights, "physical")
    assert h.events == ["native", "override", "capture", "map"]


@pytest.mark.parametrize(
    "attribute,value",
    [("num_fused_shared_experts", 1), ("zero_expert_type", "identity")],
)
def test_unsupported_slots_fail_instead_of_silent_override(
    integration, attribute, value
):
    h = integration
    h.patch.install()
    router = h.router()
    setattr(router, attribute, value)
    with pytest.raises(NotImplementedError):
        h.runner(router)
