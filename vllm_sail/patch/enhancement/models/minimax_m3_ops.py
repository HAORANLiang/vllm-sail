# SPDX-License-Identifier: Apache-2.0
"""Keep MiniMax's Triton ops importable without an SM100 CuTeDSL stack."""

from __future__ import annotations

import sys
import types
from importlib.machinery import ModuleSpec

from vllm.platforms import current_platform

from vllm_sail.patch.utils import PATCH_REGISTRY, PatchRecord

_KERNEL = "vllm.models.minimax_m3.nvidia.ops.index_decode_score"
_EXPORT = "minimax_m3_index_decode_score_cutedsl"
_TARGET = f"{_KERNEL}.{_EXPORT}"
_REASON = (
    "MiniMax eagerly imports its SM100 CuTeDSL index scorer from the ops "
    "package, which also hosts Triton ops used on PPU."
)
_REMOVE_WHEN = (
    "Upstream makes the CuTeDSL export lazy or capability-gated, or PPU "
    "supports the upstream CuTeDSL index scorer."
)


def minimax_m3_index_decode_score_cutedsl(*args, **kwargs):
    raise NotImplementedError(
        "MiniMax M3 CuTeDSL index-decode-score kernel is not supported on PPU"
    )


def install() -> None:
    if not current_platform.is_ppu() or _KERNEL in sys.modules:
        return

    # Satisfy the eager export without importing quack, CUTLASS, or CUDA bindings.
    kernel = types.ModuleType(_KERNEL)
    kernel.__spec__ = ModuleSpec(_KERNEL, loader=None)
    kernel.minimax_m3_index_decode_score_cutedsl = minimax_m3_index_decode_score_cutedsl
    sys.modules[_KERNEL] = kernel
    PATCH_REGISTRY.append(
        PatchRecord(
            target=_TARGET,
            reason=_REASON,
            remove_when=_REMOVE_WHEN,
            kind="module",
            was_missing=False,
            original_source=None,
        )
    )
