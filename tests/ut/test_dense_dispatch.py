# SPDX-License-Identifier: Apache-2.0
"""PPU dense dispatch and its upstream linear-constructor boundary.

Also covers the second entry point into the same BF16 DeepGEMM gate: Kimi-K3's
raw-weight ``low_latency_linear``, which never passes through a linear layer.
"""

from __future__ import annotations

import ast
import sys
from types import SimpleNamespace

import pytest

from tests.support.source import (
    PACKAGE_ROOT,
    assert_accepts_upstream_keywords,
    function,
)

DENSE_PATCH = "vllm_sail/patch/enhancement/dense.py"


@pytest.mark.parametrize("is_ppu", [False, True])
@pytest.mark.parametrize(
    "args,kwargs,expected_backend",
    [
        ((), {}, "auto"),
        (("auto",), {}, "auto"),
        (("torch",), {}, "torch"),
        ((), {"linear_backend": "flashinfer_cublas"}, "flashinfer_cublas"),
    ],
)
def test_dense_dispatch_accepts_and_preserves_linear_backend(
    is_ppu, args, kwargs, expected_backend
):
    ppu_gemm, upstream_gemm = object(), object()
    calls = []

    def original(linear_backend="auto"):
        calls.append(linear_backend)
        return upstream_gemm

    dispatch = function(
        "vllm_sail/patch/enhancement/dense.py",
        "dispatch_unquantized_gemm",
        {
            "current_platform": SimpleNamespace(is_ppu=lambda: is_ppu),
            "ppu_unquantized_gemm": ppu_gemm,
            "_original": original,
        },
    )

    assert dispatch(*args, **kwargs) is (ppu_gemm if is_ppu else upstream_gemm)
    assert calls == ([] if is_ppu else [expected_backend])


@pytest.mark.upstream_source
@pytest.mark.parametrize("linear_backend", [None, "auto", "torch"])
def test_upstream_unquantized_linear_init_accepts_ppu_dispatch(
    upstream_source_root, linear_backend
):
    """Run the real upstream constructor that compressed-tensors calls first."""
    ppu_gemm = object()
    namespace = {
        "current_platform": SimpleNamespace(is_ppu=lambda: True),
        "ppu_unquantized_gemm": ppu_gemm,
        "get_current_vllm_config_or_none": lambda: (
            None
            if linear_backend is None
            else SimpleNamespace(
                kernel_config=SimpleNamespace(linear_backend=linear_backend)
            )
        ),
    }
    function(
        "vllm_sail/patch/enhancement/dense.py",
        "dispatch_unquantized_gemm",
        namespace,
    )
    init = function(
        upstream_source_root / "vllm/model_executor/layers/linear.py",
        "UnquantizedLinearMethod.__init__",
        namespace,
    )
    method = SimpleNamespace()
    init(method)
    assert method._gemm_impl is ppu_gemm


@pytest.mark.upstream_source
@pytest.mark.parametrize(
    "local,local_name,upstream,upstream_name",
    [
        (
            "dense",
            "dispatch_unquantized_gemm",
            "model_executor/layers/utils",
            "dispatch_unquantized_gemm",
        ),
        (
            "dense",
            "low_latency_linear",
            "models/kimi_k3/nvidia/low_latency_gemm",
            "low_latency_linear",
        ),
    ],
)
def test_replacements_accept_upstream_keywords(
    upstream_source_root, local, local_name, upstream, upstream_name
):
    assert_accepts_upstream_keywords(
        local, local_name, upstream_source_root, upstream, upstream_name
    )


# ---------------------------------------------------------------------------
# low_latency_linear: the raw-weight entry into the BF16 DeepGEMM gate.
# ---------------------------------------------------------------------------
@pytest.fixture
def low_latency_linear(monkeypatch):
    """The real replacement body with the gate, the custom op and upstream doubled."""
    calls = []
    deepgemm_out = object()

    def fake_op(x, weight, bias):
        calls.append(("deepgemm", x, weight, bias))
        return deepgemm_out

    def upstream(x, weight):
        calls.append(("upstream", x, weight))
        return "upstream"

    # The body imports the gate lazily; a fake module keeps this test torch-free.
    gate = SimpleNamespace(should_use_deepgemm_for_bf16_linear=None)
    monkeypatch.setitem(sys.modules, "vllm_sail.utils.deep_gemm", gate)
    torch = SimpleNamespace(
        ops=SimpleNamespace(vllm=SimpleNamespace(ppu_bf16_deepgemm_linear=fake_op))
    )
    fn = function(
        DENSE_PATCH,
        "low_latency_linear",
        {"torch": torch, "_original_low_latency_linear": upstream},
    )
    return fn, gate, calls, deepgemm_out


@pytest.mark.parametrize("eligible", [True, False])
def test_low_latency_linear_consults_the_bf16_dense_gate(
    low_latency_linear, eligible
):
    """Only the gate decides; the custom op is called with no bias.

    ``should_use_deepgemm_for_bf16_linear`` already encodes the
    ``VLLM_SAIL_DENSE_BF16_DEEPGEMM`` switch, BF16/contiguity and the N rules,
    so the raw-weight path admits and rejects exactly what the layer path does.
    """
    fn, gate, calls, deepgemm_out = low_latency_linear
    x, weight = object(), object()
    seen = []

    def should_use(a, b, bias=None):
        seen.append((a, b, bias))
        return eligible

    gate.should_use_deepgemm_for_bf16_linear = should_use

    assert fn(x, weight) is (deepgemm_out if eligible else "upstream")
    assert seen == [(x, weight, None)]
    assert calls == (
        [("deepgemm", x, weight, None)] if eligible else [("upstream", x, weight)]
    )


@pytest.mark.upstream_source
def test_low_latency_consumers_list_every_by_name_importer(upstream_source_root):
    """`from ... import low_latency_linear` binds the name at import time.

    A by-name importer missing from ``_LOW_LATENCY_CONSUMERS`` keeps the original
    (acblas) function when it was imported before the patch module, so the list
    must track upstream's importers exactly.
    """
    provider = "vllm.models.kimi_k3.nvidia.low_latency_gemm"
    tree = ast.parse((PACKAGE_ROOT / DENSE_PATCH).read_text())
    consumers = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "_LOW_LATENCY_CONSUMERS"
            for target in node.targets
        )
    )
    importers = set()
    for path in sorted((upstream_source_root / "vllm").rglob("*.py")):
        text = path.read_text()
        if provider not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if (
                isinstance(node, ast.ImportFrom)
                and not node.level
                and node.module == provider
                and any(
                    alias.name == "low_latency_linear" and not alias.asname
                    for alias in node.names
                )
            ):
                parts = path.relative_to(upstream_source_root).with_suffix("").parts
                importers.add(
                    ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
                )
    assert set(consumers) == importers
