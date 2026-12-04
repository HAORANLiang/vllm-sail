# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark and sweep the Kimi-K3 AttnRes Triton kernel on PPU.

Ported from vllm-sail commit cb96715 (``benchmarks/kernels/benchmark_kimi_k3_attn_res.py``)
and extended with the sweep the launch-table tuning needs:

* ``--kernel upstream|patched|dspl|both|all``. ``upstream`` is the kernel vLLM ships in
  ``vllm/models/kimi_k3/nvidia/ops/attn_res.py`` (or the original a patch replaced);
  ``patched`` is the cb96715 kernel body -- the prefix seeds the online softmax instead
  of being re-read as the last source, and the output RMSNorm's denominator is folded
  into its epsilon term. ``patched`` resolves from ``vllm_sail.patch.performance.
  kimi_k3_attn_res`` when that patch exists, otherwise from the verbatim reference copy
  below,   so the A/B works before the patch lands. ``dspl`` is the software-pipelined
  body now shipped in the patch (identical to its installed ``_attn_res_kernel``);
  use it when the patch is already installed, because the double-patch guard
  makes ``patched`` fall back to the reference copy in that case.
* ``--block-l`` / ``--num-warps`` / ``--num-stages`` take lists. Every combination is
  timed for every ``(num_blocks, num_tokens)`` shape, next to the configuration the
  model launches today ("production") and the GB300 table from cb96715.
* Register / spill counts of each compiled specialization are reported where the Triton
  build exposes ``n_regs`` / ``n_spills``. At ``BLOCK_D=8192`` four fp32 tiles are live
  in the loop, and whether they fit the register file is what decides 4 vs 8 warps.

On PPU the Triton fallback is the production path: the native kernel is SM100-only and
``kimi_k3_attn_res`` is excluded from the PPU build.

The benchmark uses a zero delta so repeated in-place launches remain stable.

Record the PPU card, SAIL SDK and PyTorch versions with any result, and keep raw
measurement data outside version control (see ``benchmarks/README.md``).

Example: sweep the prefill shapes and write a markdown summary next to the JSON::

    python benchmarks/kernels/benchmark_kimi_k3_attn_res.py --kernel both \\
      --num-blocks 1 4 8 --num-tokens 8192 16384 32768 65536 131072 \\
      --block-l 1 4 --num-warps 4 8 16 --num-stages 1 2 3 4 \\
      --output /tmp/attn_res.json --markdown /tmp/attn_res.md

``benchmarks/kernels/sweep_kimi_k3_attn_res.sh`` runs the same sweep and records the
environment next to the results.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import partial
from importlib import import_module
from importlib import metadata as importlib_metadata
from pathlib import Path

import torch
import torch.nn.functional as F
import vllm._custom_ops  # noqa: F401 - loads torch.ops._C
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

# ``ops/__init__.py`` re-exports the function under the module's own name, so the
# submodule itself has to be resolved through the import system.
OPS_MODULE = "vllm.models.kimi_k3.nvidia.ops.attn_res"
KERNEL_TARGET = f"{OPS_MODULE}._attn_res_kernel"
PATCH_MODULE = "vllm_sail.patch.performance.kimi_k3_attn_res"
PATCH_MARKER = "__vllm_sail_patch__"

attn_res_ops = import_module(OPS_MODULE)

# Captured at import time, before any patch module is imported below: this is the
# launch configuration the model runs today.
_INSTALLED_CONFIG_FN = getattr(attn_res_ops, "attn_res_triton_config", None)

HIDDEN_SIZE = 7168
MAX_BLOCKS = 8
EPS = 1e-5
BLOCK_D = triton.next_power_of_2(HIDDEN_SIZE)


# ---------------------------------------------------------------------------
# Reference copy of the cb96715 kernel body (used only when the patch module
# does not exist yet). Keep byte-identical to the patch's `_attn_res_kernel`.
# ---------------------------------------------------------------------------
@triton.jit
def _patched_attn_res_kernel(
    prefix_ptr,
    delta_ptr,
    blocks_ptr,
    norm_weight_ptr,
    qk_weight_ptr,
    output_norm_weight_ptr,
    output_ptr,
    stride_prefix_m: tl.constexpr,
    stride_delta_m: tl.constexpr,
    stride_block_m: tl.constexpr,
    stride_block_r: tl.constexpr,
    stride_output_m: tl.constexpr,
    num_blocks: tl.constexpr,
    hidden_size: tl.constexpr,
    block_write_idx: tl.constexpr,
    eps: tl.constexpr,
    output_norm_eps: tl.constexpr,
    HAS_DELTA: tl.constexpr,
    WRITE_BLOCK: tl.constexpr,
    APPLY_OUTPUT_NORM: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_D: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    d_offsets = tl.max_contiguous(tl.arange(0, BLOCK_D), BLOCK_D)
    d_mask = d_offsets < hidden_size

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    updated_prefix = tl.load(
        prefix_ptr + row_idx * stride_prefix_m + d_offsets,
        mask=d_mask,
        other=0.0,
    ).to(tl.float32)
    if HAS_DELTA:
        delta = tl.load(
            delta_ptr + row_idx * stride_delta_m + d_offsets,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)
        updated_prefix += delta
        # Match the BF16 prefix-add result before using it as a residual source.
        updated_prefix = updated_prefix.to(prefix_ptr.dtype.element_ty).to(tl.float32)
        tl.store(
            prefix_ptr + row_idx * stride_prefix_m + d_offsets,
            updated_prefix,
            mask=d_mask,
        )
    if WRITE_BLOCK:
        tl.store(
            blocks_ptr
            + row_idx * stride_block_m
            + block_write_idx * stride_block_r
            + d_offsets,
            updated_prefix,
            mask=d_mask,
        )
    # The prefix is one of the AttnRes sources and its bf16-rounded value is already
    # live in `updated_prefix`, so it seeds the online softmax directly instead of
    # being re-read as the last source of the loop. With only the prefix source the
    # AttnRes softmax is exactly one, i.e. this seed is the result.
    mixed = updated_prefix
    denominator = tl.full((), 1.0, tl.float32)
    if num_blocks > 0:
        input_qk_weight = tl.load(
            norm_weight_ptr + d_offsets, mask=d_mask, other=0.0
        ).to(tl.float32) * tl.load(
            qk_weight_ptr + d_offsets, mask=d_mask, other=0.0
        ).to(tl.float32)
        max_logit = tl.sum(mixed * input_qk_weight, axis=0) * tl.rsqrt(
            tl.sum(mixed * mixed, axis=0) * (1.0 / hidden_size) + eps
        )

        # The loop only covers the block sources, so it never straddles the prefix
        # and needs no mask-based source selection.
        for source_start in range(0, num_blocks, BLOCK_L):
            source_offsets = source_start + tl.arange(0, BLOCK_L)
            source_mask = source_offsets < num_blocks
            values = tl.load(
                blocks_ptr
                + row_idx * stride_block_m
                + source_offsets[:, None] * stride_block_r
                + d_offsets[None, :],
                mask=source_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            reciprocal_std = tl.rsqrt(
                tl.sum(values * values, axis=1) * (1.0 / hidden_size) + eps
            )
            logits = tl.sum(values * input_qk_weight[None, :], axis=1) * reciprocal_std
            scores = tl.where(source_mask, logits, -float("inf"))

            new_max_logit = tl.maximum(max_logit, tl.max(scores, axis=0))
            old_scale = tl.exp(max_logit - new_max_logit)
            block_scales = tl.exp(scores - new_max_logit)
            denominator = denominator * old_scale + tl.sum(block_scales, axis=0)
            mixed = mixed * old_scale + tl.sum(block_scales[:, None] * values, axis=0)
            max_logit = new_max_logit

    # `mixed` stays un-divided so the fused output RMSNorm folds the denominator into
    # its epsilon term: (mixed / denom) * rsqrt(mean((mixed/denom)^2) + eps)
    # = mixed * rsqrt(mean(mixed^2) + eps * denom^2).
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    if APPLY_OUTPUT_NORM:
        output_reciprocal_std = tl.rsqrt(
            tl.sum(tl.where(d_mask, mixed * mixed, 0.0), axis=0) * (1.0 / hidden_size)
            + output_norm_eps * denominator * denominator
        )
        output_norm_weight = tl.load(
            output_norm_weight_ptr + d_offsets, mask=d_mask, other=0.0
        ).to(tl.float32)
        output = mixed * output_reciprocal_std * output_norm_weight
    elif num_blocks == 0:
        output = mixed
    else:
        output = mixed / denominator

    tl.store(
        output_ptr + row_idx * stride_output_m + d_offsets,
        output,
        mask=d_mask,
    )


# ---------------------------------------------------------------------------
# Launch configuration references
# ---------------------------------------------------------------------------
def production_config(num_tokens: int, num_blocks: int) -> tuple[int, int, int]:
    """The (BLOCK_L, num_warps, num_stages) the model launches today.

    With the cb96715 patch installed this is its table; without it, upstream 0.35.0's
    heuristic: one prefill/decode pair with num_stages=2.
    """
    if callable(_INSTALLED_CONFIG_FN):
        try:
            return tuple(_INSTALLED_CONFIG_FN(num_tokens, num_blocks))  # type: ignore[return-value]
        except Exception:
            pass
    if num_tokens >= 256 or num_blocks <= 1:
        return 1, 4, 2
    return 4, 8, 2


def gb300_config(num_tokens: int, num_blocks: int) -> tuple[int, int, int]:
    """The GB300-measured table of cb96715, kept as the reference to beat."""
    if num_blocks <= 1:
        if num_tokens < 128:
            return 1, 16, 3
        if 256 <= num_tokens < 4096:
            return 1, 8, 2
        return 1, 4, 2
    if num_tokens < 64:
        return 4, 16, 2
    if num_tokens < 128:
        return 4, 8, 2
    return 1, 8, 2


# ---------------------------------------------------------------------------
# Kernel variants
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KernelVariant:
    name: str
    kernel: object
    source: str


def resolve_kernels(selection: str) -> list[KernelVariant]:
    installed = attn_res_ops._attn_res_kernel
    try:
        from vllm_sail.patch.utils import PATCH_MARKER as marker_name
    except Exception:
        marker_name = PATCH_MARKER
    markers = getattr(installed, marker_name, None)
    markers = markers if isinstance(markers, dict) else {}
    # Resolved first: importing the patch module below installs itself.
    upstream = markers.get(KERNEL_TARGET, installed)

    if KERNEL_TARGET in markers:
        patched, patched_source = installed, f"{PATCH_MODULE} (installed)"
    else:
        patched, patched_source = None, None
        try:
            patched = import_module(PATCH_MODULE)._attn_res_kernel
            patched_source = PATCH_MODULE
        except Exception:
            patched = _patched_attn_res_kernel
            patched_source = "reference copy of the cb96715 kernel body"
    variants = {
        "upstream": KernelVariant(
            "upstream", upstream, f"{OPS_MODULE} (or the original a patch replaced)"
        ),
        "patched": KernelVariant("patched", patched, patched_source),  # type: ignore[arg-type]
    }
    names = ["upstream", "patched"] if selection == "both" else [selection]
    if selection == "dspl":
        variants["dspl"] = KernelVariant(
            "dspl", _dspl_attn_res_kernel, "D-split software-pipelined variant"
        )
        return [variants["dspl"]]
    if selection == "all":
        variants["dspl"] = KernelVariant(
            "dspl", _dspl_attn_res_kernel, "D-split software-pipelined variant"
        )
        return list(variants.values())
    return [variants[name] for name in names]


# ---------------------------------------------------------------------------
# D-split software-pipelined variant: keep the whole-row tile shapes (BLOCK_D
# wide loads, [BLOCK_L, BLOCK_D] source tiles) but fully unroll the source loop
# with tl.static_range and software-pipeline it -- source t+1's tl.load is
# emitted before source t's reductions, so the memory latency of the next row
# overlaps the current row's FMA/reduce chains. This attacks the measured
# whole-row serial chain (load -> 8192-wide reduce -> next load) that keeps the
# kernel 1.6-1.8x off the copy roofline at num_blocks 4/8, without changing any
# tile layout or math.
# ---------------------------------------------------------------------------
@triton.jit
def _dspl_attn_res_kernel(
    prefix_ptr,
    delta_ptr,
    blocks_ptr,
    norm_weight_ptr,
    qk_weight_ptr,
    output_norm_weight_ptr,
    output_ptr,
    stride_prefix_m: tl.constexpr,
    stride_delta_m: tl.constexpr,
    stride_block_m: tl.constexpr,
    stride_block_r: tl.constexpr,
    stride_output_m: tl.constexpr,
    num_blocks: tl.constexpr,
    hidden_size: tl.constexpr,
    block_write_idx: tl.constexpr,
    eps: tl.constexpr,
    output_norm_eps: tl.constexpr,
    HAS_DELTA: tl.constexpr,
    WRITE_BLOCK: tl.constexpr,
    APPLY_OUTPUT_NORM: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_D: tl.constexpr,
    D_SPLITS: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    d_offsets = tl.max_contiguous(tl.arange(0, BLOCK_D), BLOCK_D)
    d_mask = d_offsets < hidden_size

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    updated_prefix = tl.load(
        prefix_ptr + row_idx * stride_prefix_m + d_offsets,
        mask=d_mask,
        other=0.0,
    ).to(tl.float32)
    if HAS_DELTA:
        delta = tl.load(
            delta_ptr + row_idx * stride_delta_m + d_offsets,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)
        updated_prefix += delta
        # Match the BF16 prefix-add result before using it as a residual source.
        updated_prefix = updated_prefix.to(prefix_ptr.dtype.element_ty).to(tl.float32)
        tl.store(
            prefix_ptr + row_idx * stride_prefix_m + d_offsets,
            updated_prefix,
            mask=d_mask,
        )
    if WRITE_BLOCK:
        tl.store(
            blocks_ptr
            + row_idx * stride_block_m
            + block_write_idx * stride_block_r
            + d_offsets,
            updated_prefix,
            mask=d_mask,
        )

    mixed = updated_prefix
    denominator = tl.full((), 1.0, tl.float32)
    if num_blocks > 0:
        # The qk weight product is re-read per tile (L2-resident, 14 KB) so the
        # register budget stays with the pipelined tiles: three live fp32 rows
        # (values, mixed) plus the bf16 prefetch are what the register file can
        # hold at BLOCK_D=8192.
        input_qk_weight = tl.load(
            norm_weight_ptr + d_offsets, mask=d_mask, other=0.0
        ).to(tl.float32) * tl.load(
            qk_weight_ptr + d_offsets, mask=d_mask, other=0.0
        ).to(tl.float32)
        max_logit = tl.sum(mixed * input_qk_weight, axis=0) * tl.rsqrt(
            tl.sum(mixed * mixed, axis=0) * (1.0 / hidden_size) + eps
        )

        # Software pipeline over source tiles: prefetch t+1 before reducing t.
        # BLOCK_L wide source tiles keep the [BLOCK_L, BLOCK_D] layout so every
        # load stays coalesced; num_blocks is a constexpr so static_range fully
        # unrolls and the interleaving is visible to the scheduler.
        num_tiles: tl.constexpr = (num_blocks + BLOCK_L - 1) // BLOCK_L

        tile0 = tl.load(
            blocks_ptr
            + row_idx * stride_block_m
            + (tl.arange(0, BLOCK_L)[:, None]) * stride_block_r
            + d_offsets[None, :],
            mask=(tl.arange(0, BLOCK_L) < num_blocks)[:, None] & d_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        for t in tl.static_range(num_tiles):
            if t + 1 < num_tiles:
                # Kept in bf16 so the prefetch register footprint is half a
                # tile; converted on the swap below.
                tile_next = tl.load(
                    blocks_ptr
                    + row_idx * stride_block_m
                    + ((t + 1) * BLOCK_L + tl.arange(0, BLOCK_L))[:, None]
                    * stride_block_r
                    + d_offsets[None, :],
                    mask=(
                        ((t + 1) * BLOCK_L + tl.arange(0, BLOCK_L)) < num_blocks
                    )[:, None]
                    & d_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
            values = tile0
            source_offsets = t * BLOCK_L + tl.arange(0, BLOCK_L)
            source_mask = source_offsets < num_blocks
            reciprocal_std = tl.rsqrt(
                tl.sum(values * values, axis=1) * (1.0 / hidden_size) + eps
            )
            logits = (
                tl.sum(values * input_qk_weight[None, :], axis=1) * reciprocal_std
            )
            scores = tl.where(source_mask, logits, -float("inf"))

            new_max_logit = tl.maximum(max_logit, tl.max(scores, axis=0))
            old_scale = tl.exp(max_logit - new_max_logit)
            block_scales = tl.exp(scores - new_max_logit)
            denominator = denominator * old_scale + tl.sum(block_scales, axis=0)
            mixed = mixed * old_scale + tl.sum(
                block_scales[:, None] * values, axis=0
            )
            max_logit = new_max_logit
            if t + 1 < num_tiles:
                tile0 = tile_next.to(tl.float32)

    # `mixed` stays un-divided so the fused output RMSNorm folds the denominator
    # into its epsilon term (see the whole-row kernel).
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    if APPLY_OUTPUT_NORM:
        output_reciprocal_std = tl.rsqrt(
            tl.sum(tl.where(d_mask, mixed * mixed, 0.0), axis=0)
            * (1.0 / hidden_size)
            + output_norm_eps * denominator * denominator
        )
        output_norm_weight = tl.load(
            output_norm_weight_ptr + d_offsets, mask=d_mask, other=0.0
        ).to(tl.float32)
        output = mixed * output_reciprocal_std * output_norm_weight
    elif num_blocks == 0:
        output = mixed
    else:
        output = mixed / denominator

    tl.store(
        output_ptr + row_idx * stride_output_m + d_offsets,
        output,
        mask=d_mask,
    )


# Compiled-specialization introspection (best effort across Triton versions)
# ---------------------------------------------------------------------------
class CompileStats:
    """n_regs / n_spills / shared per (kernel, num_blocks, config) specialization."""

    def __init__(self) -> None:
        self._seen: set[int] = set()
        self._by_key: dict[tuple, dict | None] = {}

    @staticmethod
    def _compiled(jit_fn: object) -> list:
        found: list = []
        for attr in ("device_caches", "cache"):
            store = getattr(jit_fn, attr, None)
            if not isinstance(store, dict):
                continue
            for entry in store.values():
                caches: list = []
                if isinstance(entry, tuple):
                    caches = [e for e in entry if isinstance(e, dict)]
                elif isinstance(entry, dict):
                    caches = [entry]
                for cache in caches:
                    found.extend(cache.values())
        return found

    @staticmethod
    def _describe(compiled: object) -> dict:
        meta = getattr(compiled, "metadata", None)

        def get(obj: object, name: str):
            return getattr(obj, name, None)

        return {
            "n_regs": get(compiled, "n_regs"),
            "n_spills": get(compiled, "n_spills"),
            "shared": get(meta, "shared"),
            "meta_num_warps": get(meta, "num_warps"),
            "meta_num_stages": get(meta, "num_stages"),
        }

    def record(self, jit_fn: object, key: tuple) -> dict | None:
        """Call right after the first launch of `key`; later calls look it up."""
        if key in self._by_key:
            return self._by_key[key]
        compiled = self._compiled(jit_fn)
        fresh = [k for k in compiled if id(k) not in self._seen]
        for k in compiled:
            self._seen.add(id(k))
        desc = self._describe(fresh[-1]) if fresh else None
        self._by_key[key] = desc
        return desc


# ---------------------------------------------------------------------------
# Inputs, launch, reference
# ---------------------------------------------------------------------------
ROW_BYTES = HIDDEN_SIZE * 2  # one bf16 row: prefix / delta / block / output


@dataclass
class Inputs:
    prefix: torch.Tensor
    delta: torch.Tensor
    blocks: torch.Tensor
    norm_weight: torch.Tensor
    qk_weight: torch.Tensor
    output_norm_weight: torch.Tensor
    blocks_layout: str = "token_major"  # [T, R, H] (model) or [R, T, H]

    @property
    def block_m_stride(self) -> int:
        return self.blocks.stride(1 if self.blocks_layout == "block_major" else 0)

    @property
    def block_r_stride(self) -> int:
        return self.blocks.stride(0 if self.blocks_layout == "block_major" else 1)

    def block_values(self, num_blocks: int) -> torch.Tensor:
        """The first `num_blocks` block rows per token as a [T, num_blocks, H] view."""
        if self.blocks_layout == "block_major":
            return self.blocks[:num_blocks].transpose(0, 1)
        return self.blocks[:, :num_blocks]

    def blocks_with_written_row(self, idx: int, prefix: torch.Tensor) -> torch.Tensor:
        blocks = self.blocks.clone()
        if self.blocks_layout == "block_major":
            blocks[idx] = prefix
        else:
            blocks[:, idx] = prefix
        return blocks


@dataclass
class Result:
    kernel: str
    kernel_source: str
    num_tokens: int
    num_blocks: int
    block_l: int
    num_warps: int
    num_stages: int
    median_us: float | None
    p20_us: float | None
    p80_us: float | None
    n_regs: int | None = None
    n_spills: int | None = None
    shared: int | None = None
    d_splits: int | None = None
    error: str | None = None
    is_production: bool = False
    is_gb300: bool = False

    @property
    def cfg(self) -> tuple[int, int, int]:
        return self.block_l, self.num_warps, self.num_stages


def make_inputs(num_tokens: int, blocks_layout: str = "token_major") -> Inputs:
    bf16 = dict(device="cuda", dtype=torch.bfloat16)
    blocks_shape = (
        (MAX_BLOCKS, num_tokens, HIDDEN_SIZE)
        if blocks_layout == "block_major"
        else (num_tokens, MAX_BLOCKS, HIDDEN_SIZE)
    )
    return Inputs(
        prefix=torch.randn(num_tokens, HIDDEN_SIZE, **bf16),
        delta=torch.zeros(num_tokens, HIDDEN_SIZE, **bf16),
        blocks=torch.randn(*blocks_shape, **bf16),
        norm_weight=1 + 0.1 * torch.randn(HIDDEN_SIZE, **bf16),
        qk_weight=torch.randn(HIDDEN_SIZE, **bf16) / HIDDEN_SIZE**0.5,
        output_norm_weight=1 + 0.1 * torch.randn(HIDDEN_SIZE, **bf16),
        blocks_layout=blocks_layout,
    )


def bytes_per_call(kernel: str, num_blocks: int, *, has_delta: bool) -> int:
    """DRAM bytes per token for one call, for the bandwidth-bound regime.

    patched/dspl: nb block reads + prefix read + output write (+ delta read +
    prefix write); upstream additionally re-reads the prefix as the last source.
    """
    rows = num_blocks + 2 + (2 if has_delta else 0)
    if kernel == "upstream" and num_blocks > 0:
        rows += 1
    return rows * ROW_BYTES


def _write_idx(num_blocks: int) -> int:
    return num_blocks if num_blocks < MAX_BLOCKS else 0


def launch(
    variant: KernelVariant,
    inputs: Inputs,
    output: torch.Tensor,
    num_blocks: int,
    config: tuple[int, int, int],
    *,
    has_delta: bool,
    write_block: bool,
    d_splits: int = 1,
) -> None:
    block_l, num_warps, num_stages = config
    num_tokens = inputs.prefix.shape[0]
    extra = (
        {}
        if variant.name != "dspl"
        else {"D_SPLITS": d_splits}
    )
    variant.kernel[(num_tokens,)](
        inputs.prefix,
        inputs.delta if has_delta else None,
        inputs.blocks,
        inputs.norm_weight,
        inputs.qk_weight,
        inputs.output_norm_weight,
        output,
        inputs.prefix.stride(0),
        inputs.delta.stride(0) if has_delta else 0,
        inputs.block_m_stride,
        inputs.block_r_stride,
        output.stride(0),
        num_blocks,
        HIDDEN_SIZE,
        _write_idx(num_blocks) if write_block else -1,
        EPS,
        EPS,
        HAS_DELTA=has_delta,
        WRITE_BLOCK=write_block,
        APPLY_OUTPUT_NORM=True,
        BLOCK_L=block_l,
        BLOCK_D=BLOCK_D,
        num_warps=num_warps,
        num_stages=num_stages,
        launch_pdl=current_platform.is_arch_support_pdl(),
        **extra,
    )


def reference(
    inputs: Inputs, num_blocks: int, *, has_delta: bool, write_block: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prefix = inputs.prefix.clone()
    if has_delta:
        prefix = prefix + inputs.delta
    values = torch.cat((inputs.block_values(num_blocks), prefix.unsqueeze(1)), dim=1)
    values = values.float()
    keys = F.rms_norm(values, (HIDDEN_SIZE,), inputs.norm_weight.float(), EPS)
    probs = (keys @ inputs.qk_weight.float()).softmax(dim=-1)
    out = (probs.unsqueeze(1) @ values).squeeze(1)
    out = F.rms_norm(out, (HIDDEN_SIZE,), inputs.output_norm_weight.float(), EPS)
    expected_blocks = (
        inputs.blocks_with_written_row(_write_idx(num_blocks), prefix)
        if write_block
        else inputs.blocks.clone()
    )
    return out.to(torch.bfloat16), prefix, expected_blocks


def validate(
    variant: KernelVariant,
    num_blocks: int,
    stats: CompileStats,
    *,
    has_delta: bool,
    write_block: bool,
    blocks_layout: str = "token_major",
) -> None:
    torch.manual_seed(0)
    inputs = make_inputs(17, blocks_layout)
    expected_out, expected_prefix, expected_blocks = reference(
        inputs, num_blocks, has_delta=has_delta, write_block=write_block
    )
    output = torch.empty_like(inputs.prefix)
    config = (1, 4, 2)
    d_splits = 4 if variant.name == "dspl" else 1
    launch(
        variant, inputs, output, num_blocks, config, has_delta=has_delta,
        write_block=write_block, d_splits=d_splits,
    )
    torch.accelerator.synchronize()
    stats.record(variant.kernel, (variant.name, num_blocks, config))
    torch.testing.assert_close(output, expected_out, atol=8e-2, rtol=3e-2)
    torch.testing.assert_close(inputs.prefix, expected_prefix, atol=0, rtol=0)
    torch.testing.assert_close(inputs.blocks, expected_blocks, atol=0, rtol=0)


def copy_bandwidth(num_bytes: int, warmup_ms: int, repeat_ms: int) -> float:
    """Bytes/s a plain device copy sustains when moving `num_bytes` in total
    (half read, half written) -- the roofline for a streaming kernel."""
    numel = max(num_bytes // 4, 1 << 20)
    src = torch.randn(numel, device="cuda", dtype=torch.bfloat16)
    dst = torch.empty_like(src)
    median_us, _, _ = benchmark(partial(dst.copy_, src), warmup_ms, repeat_ms)
    del src, dst
    return 2 * numel * 2 / (median_us * 1e-6)


def benchmark(
    function: Callable[[], None], warmup_ms: int, repeat_ms: int
) -> tuple[float, float, float]:
    median_ms, p20_ms, p80_ms = triton.testing.do_bench(
        function, warmup=warmup_ms, rep=repeat_ms, quantiles=[0.5, 0.2, 0.8]
    )
    return median_ms * 1000, p20_ms * 1000, p80_ms * 1000


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_triton_config(value: str) -> tuple[int, int, int]:
    try:
        block_l, num_warps, num_stages = (int(part) for part in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected BLOCK_L,NUM_WARPS,NUM_STAGES, got {value!r}"
        ) from None
    if min(block_l, num_warps, num_stages) < 1:
        raise argparse.ArgumentTypeError("Triton config values must be >= 1")
    return block_l, num_warps, num_stages


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--kernel",
        choices=("both", "upstream", "patched", "dspl", "all"),
        default="both",
    )
    parser.add_argument(
        "--d-splits",
        type=int,
        nargs="+",
        default=[2, 4],
        help="D_SPLITS values to time for the dspl variant (BLOCK_D is split into "
        "this many segment tiles so loads overlap reductions)",
    )
    parser.add_argument(
        "--num-tokens",
        type=int,
        nargs="+",
        default=[8192, 16384, 32768, 65536, 131072],
        help="prefill-shaped token counts to sweep",
    )
    parser.add_argument("--num-blocks", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--block-l", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--num-warps", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--num-stages", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument(
        "--triton-config",
        type=_parse_triton_config,
        default=None,
        metavar="BLOCK_L,NUM_WARPS,NUM_STAGES",
        help="time exactly this configuration instead of sweeping (still next to the "
        "production and GB300 ones)",
    )
    parser.add_argument(
        "--no-delta", action="store_true",
        help="drop the prefix add (HAS_DELTA=False): the call right after a block "
        "write, or the model's final attn_res",
    )
    parser.add_argument(
        "--write-block", action="store_true",
        help="also store the updated prefix into a block (WRITE_BLOCK=True)",
    )
    parser.add_argument(
        "--blocks-layout",
        choices=("token_major", "block_major"),
        default="token_major",
        help="block_residual layout: token_major [T, R, H] is what model.py "
        "allocates; block_major [R, T, H] makes concurrent CTAs read consecutive "
        "addresses for the same block (DRAM locality experiment)",
    )
    parser.add_argument(
        "--no-roofline",
        action="store_true",
        help="skip the device-copy bandwidth measured next to each shape",
    )
    parser.add_argument("--no-validate", action="store_true")
    parser.add_argument("--warmup-ms", type=int, default=50)
    parser.add_argument("--repeat-ms", type=int, default=200)
    parser.add_argument("--output", type=Path, help="JSON with every timed point")
    parser.add_argument("--markdown", type=Path, help="markdown summary to write")
    return parser.parse_args()


def _version(package: str) -> str | None:
    try:
        return importlib_metadata.version(package)
    except Exception:
        return None


def environment(args: argparse.Namespace) -> dict:
    props = torch.cuda.get_device_properties(0)
    return {
        "host": socket.gethostname(),
        "date": datetime.now().isoformat(timespec="seconds"),
        "device": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(),
        "total_memory_gib": round(props.total_memory / 2**30, 1),
        "multi_processor_count": getattr(props, "multi_processor_count", None),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": getattr(triton, "__version__", None),
        "vllm": _version("vllm"),
        "vllm_sail": _version("vllm_sail"),
        "launch_pdl": bool(current_platform.is_arch_support_pdl()),
        "python": sys.version.split()[0],
        "has_delta": not args.no_delta,
        "write_block": args.write_block,
        "blocks_layout": args.blocks_layout,
        "warmup_ms": args.warmup_ms,
        "repeat_ms": args.repeat_ms,
    }


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------
def shape_configs(
    args: argparse.Namespace, num_tokens: int, num_blocks: int
) -> list[tuple[tuple[int, int, int], str]]:
    """(config, label) pairs to time for one shape, deduplicated in order.

    Grid entries whose BLOCK_L exceeds the source count only add masked lanes, so
    they are skipped; the production and GB300 configurations are always included.
    """
    out: list[tuple[tuple[int, int, int], str]] = []
    seen: set[tuple[int, int, int]] = set()

    def add(cfg: tuple[int, int, int], label: str) -> None:
        if cfg not in seen:
            seen.add(cfg)
            out.append((cfg, label))

    if args.triton_config is not None:
        add(args.triton_config, "explicit")
    else:
        for block_l in args.block_l:
            if block_l > max(num_blocks, 1):
                continue
            for num_warps in args.num_warps:
                for num_stages in args.num_stages:
                    add((block_l, num_warps, num_stages), "grid")
    production = production_config(num_tokens, num_blocks)
    gb300 = gb300_config(num_tokens, num_blocks)
    add(production, "production")
    add(gb300, "gb300" if gb300 != production else "production+gb300")
    return out


def _fmt_us(value: float | None) -> str:
    return "   --  " if value is None else f"{value:7.1f}"


def _tbps(bytes_moved: int, micros: float) -> float:
    return bytes_moved / (micros * 1e-6) / 1e12


def write_markdown(
    path: Path,
    results: list[Result],
    variants: list[KernelVariant],
    args: argparse.Namespace,
    env: dict,
    roofline: dict[tuple[int, int], float],
) -> None:
    lines = [
        "# Kimi-K3 AttnRes Triton sweep",
        "",
        f"- host: {env['host']}, date: {env['date']}",
        f"- device: {env['device']} (capability {env['capability']}, "
        f"{env['total_memory_gib']} GiB, {env['multi_processor_count']} SMs)",
        f"- torch {env['torch']}, triton {env['triton']}, vllm {env['vllm']}, "
        f"vllm_sail {env['vllm_sail']}",
        f"- HAS_DELTA={env['has_delta']}, WRITE_BLOCK={env['write_block']}, "
        f"blocks_layout={env['blocks_layout']}, warmup {env['warmup_ms']} ms, "
        f"repeat {env['repeat_ms']} ms",
        f"- grid: BLOCK_L={args.block_l}, num_warps={args.num_warps}, "
        f"num_stages={args.num_stages}",
        "",
        "Times are median `triton.testing.do_bench` in microseconds; ratio > 1 means "
        "the best grid configuration is faster than the reference. bytes/tok counts "
        "one DRAM touch per bf16 x 7168 row for the best kernel; copy TB/s is a "
        "plain device copy moving the same bytes; roofline = kernel us / copy us "
        "(1.00 = streaming at copy speed, above 1 = latency/structure overhead).",
        "",
    ]
    for variant in variants:
        rows_v = [r for r in results if r.kernel == variant.name]
        if not rows_v:
            continue
        lines += [f"## kernel = {variant.name}", "", f"source: {variant.source}", ""]
        lines += [
            "| blocks | tokens | production cfg | us | GB300 cfg | us | best cfg | us "
            "| best/production | best/GB300 | regs | spills | shared | bytes/tok "
            "| kernel TB/s | copy TB/s | roofline |",
            "| " + " | ".join(["---:"] * 16) + " |",
        ]
        for num_blocks in args.num_blocks:
            for num_tokens in args.num_tokens:
                rows = [
                    r for r in rows_v
                    if r.num_blocks == num_blocks and r.num_tokens == num_tokens
                    and r.median_us is not None
                ]
                if not rows:
                    lines.append("| " + " | ".join(["-"] * 16) + " |")
                    continue
                by_cfg = {r.cfg: r for r in rows}
                best = min(rows, key=lambda r: r.median_us)
                production = production_config(num_tokens, num_blocks)
                gb300 = gb300_config(num_tokens, num_blocks)
                prod_row = by_cfg.get(production)
                gb_row = by_cfg.get(gb300)
                best_cfg_label = (
                    f"{best.cfg} d{best.d_splits}" if best.d_splits not in (None, 1) else f"{best.cfg}"
                )
                bytes_tok = bytes_per_call(
                    variant.name, num_blocks, has_delta=env["has_delta"]
                )
                bytes_total = bytes_tok * num_tokens
                copy_bw = roofline.get((num_blocks, num_tokens))
                copy_us = bytes_total / copy_bw * 1e6 if copy_bw else None

                def ratio(row: Result | None) -> str:
                    if row is None or row.median_us is None:
                        return "-"
                    return f"{row.median_us / best.median_us:.2f}x"

                lines.append(
                    f"| {num_blocks} | {num_tokens} | {production} | "
                    f"{_fmt_us(prod_row.median_us if prod_row else None)} | {gb300} | "
                    f"{_fmt_us(gb_row.median_us if gb_row else None)} | {best_cfg_label} | "
                    f"{_fmt_us(best.median_us)} | {ratio(prod_row)} | {ratio(gb_row)} | "
                    f"{best.n_regs if best.n_regs is not None else '-'} | "
                    f"{best.n_spills if best.n_spills is not None else '-'} | "
                    f"{best.shared if best.shared is not None else '-'} | "
                    f"{bytes_tok // 1024} KB | {_tbps(bytes_total, best.median_us):.2f} | "
                    + (
                        f"{copy_bw / 1e12:.2f} | {best.median_us / copy_us:.2f} |"
                        if copy_us
                        else "- | - |"
                    )
                )
        lines.append("")

        # Best grid configuration per shape, the raw material for a launch table.
        lines += ["### best (BLOCK_L, num_warps, num_stages) per shape", ""]
        header = "| tokens \\ blocks | " + " | ".join(str(b) for b in args.num_blocks) + " |"
        lines += [header, "| ---: | " + " | ".join("---:" for _ in args.num_blocks) + " |"]
        for num_tokens in args.num_tokens:
            cells = []
            for num_blocks in args.num_blocks:
                rows = [
                    r for r in rows_v
                    if r.num_blocks == num_blocks and r.num_tokens == num_tokens
                    and r.median_us is not None
                ]
            cells_best = min(rows, key=lambda r: r.median_us)
            if rows:
                best_cfg_str = str(cells_best.cfg)
                if cells_best.d_splits not in (None, 1):
                    best_cfg_str += f" d{cells_best.d_splits}"
                cells.append(best_cfg_str)
            else:
                cells.append("-")
            lines.append(
                f"| {num_tokens} | " + " | ".join(str(c) for c in cells) + " |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if any(not 0 <= b <= MAX_BLOCKS for b in args.num_blocks):
        raise SystemExit(f"--num-blocks values must be in [0, {MAX_BLOCKS}]")
    env = environment(args)
    variants = resolve_kernels(args.kernel)
    stats = CompileStats()
    has_delta, write_block = not args.no_delta, args.write_block
    roofline: dict[tuple[int, int], float] = {}

    print(
        f"device: {env['device']} capability={env['capability']} "
        f"SMs={env['multi_processor_count']} | torch {env['torch']} "
        f"triton {env['triton']} vllm {env['vllm']} vllm_sail {env['vllm_sail']}",
        flush=True,
    )
    print(
        f"HAS_DELTA={has_delta} WRITE_BLOCK={write_block} "
        f"blocks_layout={args.blocks_layout} launch_pdl={env['launch_pdl']}",
        flush=True,
    )
    for variant in variants:
        print(f"kernel {variant.name}: {variant.source}", flush=True)

    if not args.no_validate:
        for variant in variants:
            for num_blocks in args.num_blocks:
                validate(
                    variant, num_blocks, stats, has_delta=has_delta,
                    write_block=write_block, blocks_layout=args.blocks_layout,
                )
        print(
            f"correctness: all selected block counts passed for "
            f"{', '.join(v.name for v in variants)}",
            flush=True,
        )

    results: list[Result] = []
    for num_blocks in args.num_blocks:
        for num_tokens in args.num_tokens:
            inputs = make_inputs(num_tokens, args.blocks_layout)
            output = torch.empty_like(inputs.prefix)
            configs = shape_configs(args, num_tokens, num_blocks)
            production = production_config(num_tokens, num_blocks)
            gb300 = gb300_config(num_tokens, num_blocks)
            if not args.no_roofline:
                shape_bytes = bytes_per_call(
                    "patched", num_blocks, has_delta=has_delta
                ) * num_tokens
                copy_bw = copy_bandwidth(shape_bytes, args.warmup_ms, args.repeat_ms)
                roofline[(num_blocks, num_tokens)] = copy_bw
                print(
                    f"blocks={num_blocks} tokens={num_tokens:6d} copy bandwidth "
                    f"{copy_bw / 1e12:.2f} TB/s ({shape_bytes / 2**30:.1f} GiB moved)",
                    flush=True,
                )
            for variant in variants:
                d_split_list = (
                    args.d_splits if variant.name == "dspl" else [1]
                )
                for d_splits in d_split_list:
                    for config, label in configs:
                        if variant.name == "dspl":
                            label = f"{label} d{d_splits}"
                        function = partial(
                            launch, variant, inputs, output, num_blocks, config,
                            has_delta=has_delta, write_block=write_block,
                            d_splits=d_splits,
                        )
                        result = Result(
                            kernel=variant.name,
                            kernel_source=variant.source,
                            num_tokens=num_tokens,
                            num_blocks=num_blocks,
                            block_l=config[0],
                            num_warps=config[1],
                            num_stages=config[2],
                            median_us=None,
                            p20_us=None,
                            p80_us=None,
                            d_splits=d_splits,
                            is_production=config == production,
                            is_gb300=config == gb300,
                        )
                        try:
                            function()
                            torch.accelerator.synchronize()
                            desc = stats.record(
                                variant.kernel,
                                (variant.name, num_blocks, config, d_splits),
                            )
                            if desc:
                                result.n_regs = desc["n_regs"]
                                result.n_spills = desc["n_spills"]
                                result.shared = desc["shared"]
                            result.median_us, result.p20_us, result.p80_us = benchmark(
                                function, args.warmup_ms, args.repeat_ms
                            )
                            print(
                                f"blocks={num_blocks} tokens={num_tokens:6d} "
                                f"kernel={variant.name:8s} cfg={config} "
                                f"[{label:16s}] "
                                f"{result.median_us:9.1f} us  regs={result.n_regs} "
                                f"spills={result.n_spills} shared={result.shared}",
                                flush=True,
                            )
                        except Exception as exc:  # keep sweeping; record the failure
                            result.error = f"{type(exc).__name__}: {exc}"
                            print(
                                f"blocks={num_blocks} tokens={num_tokens:6d} "
                                f"kernel={variant.name:8s} cfg={config} "
                                f"[{label:16s}] FAILED: {result.error}",
                                flush=True,
                            )
                        results.append(result)
            del inputs, output
            torch.cuda.empty_cache()

    for variant in variants:
        rows_v = [r for r in results if r.kernel == variant.name and r.median_us is not None]
        for num_blocks in args.num_blocks:
            for num_tokens in args.num_tokens:
                rows = [
                    r for r in rows_v
                    if r.num_blocks == num_blocks and r.num_tokens == num_tokens
                ]
                if not rows:
                    continue
                best = min(rows, key=lambda r: r.median_us)
                production_row = next(
                    (r for r in rows if r.cfg == production_config(num_tokens, num_blocks)),
                    None,
                )
                gain = (
                    f"{production_row.median_us / best.median_us:.2f}x vs production"
                    if production_row
                    else "production config not timed"
                )
                bytes_total = bytes_per_call(
                    variant.name, num_blocks, has_delta=has_delta
                ) * num_tokens
                copy_bw = roofline.get((num_blocks, num_tokens))
                roof = (
                    f" copy={copy_bw / 1e12:.2f} TB/s "
                    f"roofline={best.median_us / (bytes_total / copy_bw * 1e6):.2f}"
                    if copy_bw
                    else ""
                )
                print(
                    f"BEST blocks={num_blocks} tokens={num_tokens:6d} "
                    f"kernel={variant.name:8s} cfg={best.cfg} {best.median_us:9.1f} us "
                    f"({_tbps(bytes_total, best.median_us):.2f} TB/s, {gain}{roof})",
                    flush=True,
                )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "metadata": {**env, "args": vars(args)},
                    "kernels": {
                        v.name: {"source": v.source} for v in variants
                    },
                    "copy_bandwidth_bytes_per_s": {
                        f"{nb}x{nt}": bw for (nb, nt), bw in roofline.items()
                    },
                    "results": [asdict(r) for r in results],
                },
                indent=2,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.output}", flush=True)
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        write_markdown(args.markdown, results, variants, args, env, roofline)
        print(f"wrote {args.markdown}", flush=True)
        print(args.markdown.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
