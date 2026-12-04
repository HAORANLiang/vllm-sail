# SPDX-License-Identifier: Apache-2.0
"""MiniMax's ops package can load on PPU without NVIDIA-only dependencies."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from tests.support.modules import load_patch

_KERNEL = "vllm.models.minimax_m3.nvidia.ops.index_decode_score"
_EXPORT = "minimax_m3_index_decode_score_cutedsl"
_PATCH = "vllm_sail/patch/enhancement/models/minimax_m3_ops.py"


@pytest.fixture
def installation(modules, monkeypatch, patch_utils_module):
    # Track the original entry even if it was absent before the test.
    monkeypatch.setitem(sys.modules, _KERNEL, None)
    monkeypatch.delitem(sys.modules, _KERNEL)
    platform = SimpleNamespace(ppu=True)
    platform.is_ppu = lambda: platform.ppu
    modules("vllm.platforms", current_platform=platform)
    modules(
        "vllm_sail.patch.utils",
        PATCH_REGISTRY=patch_utils_module.PATCH_REGISTRY,
        PatchRecord=patch_utils_module.PatchRecord,
    )
    return load_patch(_PATCH), platform, patch_utils_module.PATCH_REGISTRY


def test_install_exports_only_unsupported_cutedsl_kernel(installation, monkeypatch):
    patch, _, records = installation
    for dependency in ("quack", "cutlass", "cuda"):
        monkeypatch.setitem(sys.modules, dependency, None)

    patch.install()
    kernel = sys.modules[_KERNEL]
    with pytest.raises(NotImplementedError, match="not supported on PPU"):
        getattr(kernel, _EXPORT)(object())
    assert all(sys.modules[dep] is None for dep in ("quack", "cutlass", "cuda"))
    assert [record.target for record in records] == [f"{_KERNEL}.{_EXPORT}"]

    patch.install()
    assert sys.modules[_KERNEL] is kernel
    assert len(records) == 1


def test_existing_kernel_and_non_ppu_are_untouched(installation, monkeypatch):
    patch, platform, records = installation
    platform.ppu = False
    patch.install()
    assert _KERNEL not in sys.modules

    platform.ppu = True
    existing = ModuleType(_KERNEL)
    monkeypatch.setitem(sys.modules, _KERNEL, existing)
    patch.install()
    assert sys.modules[_KERNEL] is existing
    assert not records


@pytest.mark.upstream_source
def test_upstream_ops_package_reexports_the_kernel(installation, upstream_source_root):
    patch, _, _ = installation
    patch.install()
    ops = _KERNEL.rsplit(".", 1)[0]
    package_init = upstream_source_root.joinpath(*ops.split("."), "__init__.py")
    namespace = {"__package__": ops}
    exec(compile(package_init.read_text(), str(package_init), "exec"), namespace)
    assert namespace[_EXPORT] is getattr(sys.modules[_KERNEL], _EXPORT)
