# FlashMLA caller-owned prefill outputs

`flashmla-2b70d8d-prefill-output.patch` adds optional `out_data` and `out_scale`
arguments to fused prefill at FlashMLA commit
`2b70d8d8a7c3d9d6f1bb610eddfb0d3604d1aed2`. It also applies after the decode
metadata extension for that commit. Apply it in the FlashMLA source tree:

```bash
git apply --check /path/to/vllm-sail/tools/patches/flashmla-2b70d8d-prefill-output.patch
git apply /path/to/vllm-sail/tools/patches/flashmla-2b70d8d-prefill-output.patch
```

Rebuild and install FlashMLA with the matching SAIL PyTorch and SAIL SDK using
that library's build instructions. Both the Python module and native extension
must be updated. Check the active installation with:

```bash
python -c 'import torch; from flash_mla import fused_norm_rope_attn_rope_cast as a; print(a.__file__); assert a.PREFILL_OUTPUT_ABI == 1'
```

With fused MegaAttention enabled, vLLM SAIL automatically uses this ABI to write
FP8 prefill results directly into the buffers consumed by WO-A. INT8 projection
keeps the existing output storage and conversion path. No new environment
switch is required. Older FlashMLA wheels remain compatible and retain the two
output copies per prefill chunk, with a one-time informational message.

The native host binding passes the supplied pointers and scale strides to the
existing kernel. FP8 data must be contiguous; scales may be contiguous FP32
per-token scales or packed int32 MN-major scales. The latter may be a token slice
of a larger allocation. Shape, device, dtype, layout and input/output overlap are
checked before launch. When ATen cannot establish disjointness for a strided
view, the binding rejects shared storage between outputs or with any input.
The old allocating entry point remains available.

The adapter writes disjoint chunk slices without replacing the outer activation
object. This preserves decode rows, padding handling and the addresses used by
partial and full graphs. Device checks cover both scale formats, mixed batches,
multiple chunks, WO-A equality and repeated replay:

```bash
python -m pytest tests/e2e/test_deepseek_v41_mega_prefill_output.py \
  tests/e2e/test_deepseek_v41_mega_attention_output.py -q
```

The copy-count check compares 40 prefill calls through Attention and WO-A against
the compatibility path. It requires 80 versus 0 `aten::copy_` calls and no
`aten::contiguous` calls. Measure full-model forward latency separately for the
deployment workload; copy duration is not an end-to-end speedup measurement.
