# Fused decode metadata reuse

The DeepSeek V4.1 fused FlashMLA decode path can reuse split-KV scheduler
metadata across layers with the same row lengths. This removes repeated
`get_mla_metadata_kernel` launches without changing the attention kernel,
split/combine calculation or output format. It applies when
`VLLM_SAIL_FUSED_NORM_ROPE_ATTN=1` selects fused attention.

## Dependency and configuration

This optimization requires FlashMLA **decode metadata ABI 1**. The companion
[FlashMLA patch](../../tools/patches/flashmla-2b70d8d-decode-metadata.patch)
targets FlashMLA-for-sail commit
`2b70d8d8a7c3d9d6f1bb610eddfb0d3604d1aed2`. Apply it to a separate checkout
of that revision and build a wheel using the same SAIL SDK and SAIL PyTorch
as the serving environment. Follow the
[native installation requirements](../getting_started/installation.md).
For example, with `SAIL_SRC` and `FLASHMLA_SRC` set to those checkout paths:

```bash
git -C "$FLASHMLA_SRC" apply --check \
  "$SAIL_SRC/tools/patches/flashmla-2b70d8d-decode-metadata.patch"
git -C "$FLASHMLA_SRC" apply \
  "$SAIL_SRC/tools/patches/flashmla-2b70d8d-decode-metadata.patch"
python -m pip wheel --no-build-isolation --no-deps "$FLASHMLA_SRC" -w ./wheels
```

After installing the rebuilt wheel, confirm the loaded API:

```bash
python -c 'from flash_mla import fused_norm_rope_attn_rope_cast as api; print(api.DECODE_METADATA_ABI)'
```

The result must be `1`. `VLLM_SAIL_FUSED_ATTN_METADATA_CACHE` defaults to `1`.
Set it to `0` for an uncached comparison with the same wheel. The legacy
`VLLM_PPU_FUSED_ATTN_METADATA_CACHE` alias is supported; the SAIL name takes
precedence. Older wheels retain their original decode behavior and emit a
one-time warning when reuse is requested. Updating only vLLM SAIL with an old
FlashMLA wheel does not reduce metadata launches.

## Reuse boundaries

Metadata is shared within a forward context, for matching query geometry,
TopK widths, SWA lengths and compressed-length producers. The key includes
the index source layer and KV source layer: different indexers overwrite a
shared TopK buffer and can produce different lengths. A matching batch size
or buffer address alone is insufficient.

Device, stream, capture status, capture ID and repeated layer visits invalidate
the cache. CUDA Graph capture retains one metadata-generation node per matching
group, so each replay recomputes that group's schedule from current lengths.
Independent graphs do not depend on one another's schedule buffers.
Complete-query kernels that do not need split-KV scheduling remain unchanged.

For a 40-layer topology with two SWA-only layers and index sources at layers
2, 8, 14, 20, 24, 28, 32 and 36, one full graph can use nine schedules when
the other length inputs match. Different shapes, length tensors, KV sources
or graph boundaries can require more. Do not replace these dynamic schedules
with a single schedule cached across serving steps.

The native API accepts `decode(..., metadata=..., return_metadata=True)` and
returns `(outputs, metadata)`; `metadata` is `None` for direct kernels.
Callers must preserve the length values, geometry, device and stream dependency
that produced a schedule. Tensor shape validation alone cannot establish that
two schedules are interchangeable. Existing calls return the original three
output tensors.

## Verification

Run the CPU cache and dispatch contracts, then the device checks in the
prepared serving environment:

```bash
python -m pytest tests/ut/test_fused_decode_metadata.py \
  tests/ut/test_dsv41_fused_attn_gate.py tests/ut/test_envs.py -q
python -m pytest tests/e2e/kernels/test_fused_decode_metadata.py -q -rs
```

The device checks compare cached and uncached outputs, cover FP8 and FP4
compressed records and both output-scale formats, update lengths between graph
replays, and replay independently captured graphs. Skips are not device evidence.
For performance, compare `get_mla_metadata_kernel` counts and latency with the
cache switch off/on under the same workload. Kernel checks do not replace
full-model accuracy and throughput measurements; follow the
[verification guide](verification_guide.md) for those claims.
