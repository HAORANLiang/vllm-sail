# Synthetic MoE routing for benchmarks

SAIL can reproduce SGLang's artificial expert load for performance experiments.
It runs the normal Gate/TopK, then overwrites logical expert IDs and weights
before capture callbacks, EPLB mapping and dispatch. Expert communication and
computation still run. **This changes model outputs and is only for benchmarks.**
Both switches default to off. Set exactly one before starting the process:

```bash
# Random-offset, evenly spaced experts (SGLang prefill mode).
export VLLM_SAIL_SIMULATE_UNIFORM_EXPERTS=1

# Alternatively, deterministic EP-rank round-robin (SGLang decode mode).
# export VLLM_SAIL_SIMULATE_ROUND_ROBIN_EXPERTS=1
```

The corresponding `VLLM_PPU_*` names are aliases; explicit `VLLM_SAIL_*` values
take precedence. Enabling both modes raises an error. SGLang's environment
variables are not read. Disable upstream `VLLM_MOE_ROUTING_SIMULATION_STRATEGY`
and use **`--routing real` with `vllm bench forward`**, so its balanced fixture
does not replace gate logits or add another routing override.

For `E` logical experts and `K` choices, uniform mode selects
`(random_base + j * max(E // K, 1)) % E`. Round-robin deals consecutive slots
across EP ranks, then rotates through each rank's logical expert block; layer
and DP/PCP/SP shard offsets match SGLang. Replicated TP tokens share a fixture.
Both modes write `1/K` weights. Uniform seeds advance on eager calls and are
fixed at graph capture; CUDA graph replays reuse the captured distribution.
Padding stays invalid with zero weights.

The reference is [SGLang commit 7d996300b9](https://github.com/sgl-project/sglang/blob/7d996300b9/python/sglang/srt/layers/moe/topk.py).
Uniform routing balances experts in expectation. Round-robin balances logical
expert blocks within one slot per shard, and exactly when `tokens * K` is
divisible by the EP size. Neither makes arbitrary physical expert placement balanced.
Redundant expert placement and EPLB remain separate configuration choices.

Supported paths are ordinary `BaseRouter`-based FusedMoE and DeepSeek V4/V4.1
native MegaMoE, including its small-batch TopK and Mega Gate branches. Hash
layers retain native routing, following the reference Mega Gate's exclusion.
This is also applied consistently to ordinary hash routers. Separate shared
experts retain their normal behavior; fused shared slots, zero-expert routers
and non-BaseRouter implementations are rejected. Monolithic FusedMoE kernels
are disabled because they bypass the materialized TopK boundary. Other models'
native MegaMoE routes are not covered.

```bash
python -m pytest tests/ut/test_moe_routing_simulation.py -q
python -m pytest tests/e2e/kernels/test_moe_routing_simulation.py -q
```
