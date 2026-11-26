# SPDX-License-Identifier: Apache-2.0
"""Install opt-in benchmark routing at logical-route boundaries.

vLLM's router registry selects whole algorithms; it has no post-TopK,
pre-EPLB callback. Wrap the native compute method to retain its Gate/TopK cost.
"""

from functools import wraps

from vllm_sail.model_executor.layers.fused_moe.routing_simulation import (
    distributed_simulation,
    simulation_mode,
)
from vllm_sail.patch.utils import patch

_META = dict(
    reason="Benchmark routing must override logical IDs and weights after native TopK and before EPLB, including the separate DeepSeek V4 MegaMoE path.",
    affected_versions=">=0.32.0,<0.35.0",
    remove_when="vLLM provides post-TopK pre-EPLB simulation hooks for both FusedMoE and native MegaMoE.",
)
_installed = False


def wrap_router(router, simulation):
    """Retain native routing, including subsequent capture and EPLB mapping."""
    if getattr(router, "_hash_indices_table", None) is not None:
        return  # Preserve hash-routed layers, as in SGLang's Mega Gate.
    if getattr(router, "num_fused_shared_experts", 0):
        raise NotImplementedError("Routing simulation requires separate shared experts")
    if getattr(router, "zero_expert_type", None) is not None:
        raise NotImplementedError("Routing simulation does not support zero experts")
    original = router._compute_routing

    @wraps(original)
    def compute(hidden_states, router_logits, *args, **kwargs):
        from vllm.model_executor.layers.fused_moe.router.base_router import (
            get_moe_padding_mask,
        )

        weights, ids = original(hidden_states, router_logits, *args, **kwargs)
        simulation.apply(
            ids,
            weights,
            router_logits.shape[-1],
            padding=get_moe_padding_mask(ids.shape[0]),
        )
        return weights, ids

    router._compute_routing = compute


def install():
    global _installed
    mode = simulation_mode()
    if _installed or mode is None:
        return
    from vllm.platforms import current_platform

    if not current_platform.is_ppu():
        return
    import vllm.envs as envs

    if envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY:
        raise ValueError(
            "Disable VLLM_MOE_ROUTING_SIMULATION_STRATEGY when using SAIL routing simulation"
        )

    from vllm.logger import init_logger
    from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.models.deepseek_v4.nvidia.model import DeepseekV4MoE

    original_runner_init = MoERunner.__init__
    original_mega_init = DeepseekV4MoE._init_mega_moe_experts

    @patch(
        "vllm.model_executor.layers.fused_moe.router.fused_moe_router",
        "FusedMoERouter.supports_monolithic_kernels",
        **_META,
    )
    @property
    def supports_monolithic_kernels(self):
        # A monolithic kernel consumes logits and bypasses _compute_routing.
        return False

    @patch(
        "vllm.model_executor.layers.fused_moe.runner.moe_runner",
        "MoERunner.__init__",
        **_META,
    )
    @wraps(original_runner_init)
    def runner_init(self, *args, **kwargs):
        original_runner_init(self, *args, **kwargs)
        if not isinstance(self.router, BaseRouter):
            raise NotImplementedError("SAIL routing simulation requires a BaseRouter")
        config = self.moe_config
        simulation = distributed_simulation(
            mode, self.layer_name, config.is_sequence_parallel, config.ep_size
        )
        wrap_router(self.router, simulation)

    @patch(
        "vllm.models.deepseek_v4.nvidia.model",
        "DeepseekV4MoE._init_mega_moe_experts",
        **_META,
    )
    @wraps(original_mega_init)
    def mega_init(self, *args, **kwargs):
        original_mega_init(self, *args, **kwargs)
        if self.gate.tid2eid is None:
            self.experts._routing_simulation = distributed_simulation(
                mode, self.prefix, self.use_sequence_parallel, self.ep_size
            )

    init_logger(__name__).warning(
        "SAIL %s expert simulation is enabled: benchmark-only synthetic routing changes model outputs. Hash-routed layers retain native routing.",
        mode,
    )
    _installed = True
