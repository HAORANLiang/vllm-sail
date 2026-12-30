# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B uses one M890 worker for all six scenarios."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.light_perf import SCENARIOS, standard_shapes

ROOT = Path(__file__).resolve().parents[2]
SLUG = "qwen4-35b-a3b"
PREFILL = (2048, 4096, 16384, 32768, 65536, 102400)


def test_qwen4_tp1_matrix(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/ci"))
    import ppu_e2e_select as selector
    import ppu_recipe as recipe
    import ppu_recipe_light_perf as runner

    plans = {}
    cases = {}
    for entry, resolved in selector._recipe_entries(SLUG, "light_perf"):
        name = entry["preset"]
        scenario = name.removeprefix("TP_")
        assert resolved["variant"] == "default"
        assert resolved["hf_model_id"] == "Qwen/Qwen4-35B-A3B-FP8"
        assert resolved["precision"] == "fp8"
        assert resolved["hardware"] == "zhenwu_m890"
        assert resolved["ppu_count"] == resolved["dp_size"] == 1
        argv = resolved["argv"]
        opts = {k: v for k, v, _ in recipe._parse_flag_entries(argv[3:])}
        assert opts["--tensor-parallel-size"] == opts["--pipeline-parallel-size"] == "1"
        assert "--language-model-only" in opts and "--enable-chunked-prefill" in opts
        assert not opts.keys() & {
            "--enable-expert-parallel",
            "--kv-cache-dtype",
            "--block-size",
            "--tool-call-parser",
            "--reasoning-parser",
            "--hf-overrides",
        }
        assert opts["--load-format"] == "dummy" and opts["--routing"] == "zipf"
        assert opts["--seed"] == opts["--kv-len-jitter"] == "0"
        assert (opts["--iters"], opts["--samples"]) == ("20", "5")
        assert "--exclude-sampler" in opts
        verify = scenario == "verify"
        assert ("--exclude-drafter" in opts) == verify
        assert ("--speculative-config" in opts) == verify
        if verify:
            assert json.loads(opts["--speculative-config"]) == {
                "method": "mtp",
                "num_speculative_tokens": 3,
            }
        expected = standard_shapes(
            scenario, dp=1, drafts=3, cached=256, dep_budget=None, tp_prefill=PREFILL
        )
        if verify:
            del expected["verify_bs32_ctx128k"]
        actual = recipe.light_perf_cases(resolved)
        assert actual == {key: f"{key}={shape}" for key, shape in expected.items()}
        baseline_path = (
            ROOT / "tests/e2e/perf/baselines/890p" / f"{entry['key']}-light-perf.json"
        )
        baseline = json.loads(baseline_path.read_text())
        assert baseline["schema_version"] == 1
        metrics = baseline["metrics"]
        assert metrics.keys() == actual.keys()
        assert all(runner.positive(m["median_us"]) for m in metrics.values())
        cases[name] = list(actual)
        plans[name] = SimpleNamespace(
            resolved=resolved, argv=argv, server_env=resolved["server_env"]
        )

    names = [f"TP_{scenario}" for scenario in SCENARIOS]
    assert list(plans) == names
    matrix = selector.build_recipe_matrix(SLUG, "light_perf")
    assert matrix == selector.build_recipe_matrix(
        SLUG, "light_perf", capture_baseline=True
    )
    (job,) = matrix["include"]
    assert job["key"] == f"{SLUG}-tp" and job["ppu_count"] == 1
    assert json.loads(job["preset_cases"]) == cases
    launches = runner._group_commands(plans)
    assert [g["presets"] for g in launches] == [names[:1], names[1:-1], names[-1:]]
    assert [g["argv"].count("--case") for g in launches] == [6, 16, 5]
    assert all("--nproc-per-node=1" in g["argv"] for g in launches)


def test_qwen4_checkpoint(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/ci"))
    import ppu_recipe_light_perf as runner

    resolved = {"model_id": "Qwen/Qwen4-35B-A3B", "precision": "fp8"}
    text = {
        "num_hidden_layers": 40,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
    }
    quant = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    config = {
        "model_type": "qwen4_moe",
        "text_config": text,
        "quantization_config": quant,
    }
    runner.write_json(tmp_path / "config.json", config)
    assert runner.verify_checkpoint_precision(resolved, tmp_path) == 0
    for override in (
        {"model_type": "other"},
        {"text_config": dict(text, num_hidden_layers=1)},
        {"text_config": dict(text, indexer_compress_ratio=1)},
        {"text_config": dict(text, indexer_budget=1024)},
        {"quantization_config": {}},
        {"quantization_config": dict(quant, weight_block_size=[64, 128])},
    ):
        runner.write_json(tmp_path / "config.json", config | override)
        with pytest.raises(ValueError, match="Qwen4-35B-A3B"):
            runner.verify_checkpoint_precision(resolved, tmp_path)
