# SPDX-License-Identifier: Apache-2.0
"""Exercise distributed startup, retry and failure without torch or devices."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import yaml

from scripts.ci import ppu_recipe_runner as runner


class Store:
    """The blocking subset of TCPStore used by the runner."""

    def __init__(self):
        self.values = {}
        self.cv = threading.Condition()
        self.shutdown_timeouts = []

    def set(self, key, value):
        with self.cv:
            self.values[key] = value
            self.cv.notify_all()

    def check(self, keys):
        with self.cv:
            return all(k in self.values for k in keys)

    def wait(self, keys, timeout=None):
        with self.cv:
            if timeout is not None and keys[0].endswith("/shutdown"):
                self.shutdown_timeouts.append(timeout.total_seconds())
            assert self.cv.wait_for(lambda: self.check(keys), timeout=10), keys

    def get(self, key):
        self.wait([key])
        return self.values[key]


class BoundedStore(Store):
    def wait(self, keys, timeout=None):
        if not self.check(keys):
            raise RuntimeError(f"Socket Timeout at 192.0.2.1 waiting for {keys}")


@pytest.mark.parametrize(
    "bad",
    [
        {"NNODES": "3"},
        {"NODE_RANK": "2"},
        {"NPROC_PER_NODE": "16"},
        {"MASTER_ADDR": ""},
        {"MASTER_PORT": "65535"},
        {"MASTER_PORT": "9984"},
        {"MASTER_PORT": "29549"},
    ],
)
def test_reject_inconsistent_allocation(monkeypatch, bad):
    env = dict(
        NNODES="2",
        NODE_RANK="1",
        NPROC_PER_NODE="8",
        MASTER_ADDR="worker-0",
        MASTER_PORT="29500",
    )
    for key, val in (env | bad).items():
        monkeypatch.setenv(key, val)
    with pytest.raises(ValueError, match="allocation"):
        runner.FastSanityCluster.connect({"nodes": 2, "devices_per_node": 8}, 9985)


def _kimi_policy(tmp_path, preset):
    recipe = "recipes/models/moonshotai/Kimi-K3.1-Pro.yaml"
    policy = tmp_path / "kimi.yaml"
    policy.write_text(
        yaml.safe_dump(
            {
                "schema_version": "ppu-test-policy/v1",
                "model_id": "moonshotai/Kimi-K3.1-Pro",
                "hardware": "zhenwu_m890",
                "recipe": recipe,
                "tiers": {
                    "fast_sanity": {
                        "dummy_weights": True,
                        "cache": "enabled",
                        "preset": preset,
                        "probe": {"prompt": "hello", "max_tokens": 4},
                    }
                },
            }
        )
    )
    return runner.REPO_ROOT / recipe, policy


@pytest.mark.parametrize(
    ("preset", "nodes", "scenario", "mode"),
    [
        ("prefill", 2, "retry", "auto"),
        ("decode_ep", 4, "pass", "auto"),
        ("prefill", 2, "crash", "auto"),
        ("prefill", 2, "late_crash", "both"),
        ("prefill", 2, "recover", "auto"),
        ("prefill", 2, "recover", "both"),
        ("prefill", 2, "stream_pass_worker_exit", "auto"),
    ],
)
def test_distributed_fast_sanity(tmp_path, monkeypatch, preset, nodes, scenario, mode):
    recipe, policy = _kimi_policy(tmp_path, preset)
    if scenario == "stream_pass_worker_exit":
        doc = yaml.safe_load(policy.read_text())
        doc["tiers"]["fast_sanity"]["probe"]["stream"] = {"max_tokens": 16}
        policy.write_text(yaml.safe_dump(doc))
        monkeypatch.setattr(
            runner,
            "_send_stream_chat_probe",
            lambda **kw: {"status": "pass", "elapsed_s": 0.01},
        )
    store = Store()
    local = threading.local()
    launches, stops, probes, inferred = [], [], [], []
    monkeypatch.setattr(
        runner, "validate_paths", lambda *a, **kw: {"parser_checked": False}
    )
    monkeypatch.setattr(runner, "resolve_local_checkpoint_dir", lambda *a, **kw: None)
    monkeypatch.setenv("WORLD_SIZE", str(nodes))
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("PPU_CI_RECIPE_NODES", str(nodes))

    def connect(topo, port):
        assert topo["nodes"] == nodes
        return runner.FastSanityCluster(local.rank, nodes, "127.0.0.1", 29500, store)

    def infer(*args, **kw):
        inferred.append(local.rank)
        return {"layer_override": 4}

    def launch(argv, *, stdout, env, **kwargs):
        rank = local.rank
        name = argv[argv.index("--served-model-name") + 1]
        assert argv[argv.index("--node-rank") + 1] == str(rank)
        assert argv[argv.index("--master-port") + 1] == "29500"
        assert ("--headless" in argv) == bool(rank)
        assert not {"WORLD_SIZE", "RANK"}.intersection(env)
        if "fast_full" in name:
            assert set(stops) == set(range(nodes))
        stdout.write(f"node {rank} log\n")
        launches.append((rank, name))
        code = (
            7
            if rank
            and (
                scenario == "crash"
                or (
                    scenario in {"recover", "stream_pass_worker_exit"}
                    and "fast_2l" in name
                )
                or (scenario == "late_crash" and "fast_full" in name)
            )
            else None
        )
        return SimpleNamespace(poll=lambda: code, returncode=code)

    def probe(*, port, served_name, probe):
        probes.append((local.rank, port))
        if scenario in {"retry", "recover"} and port == 9985:
            raise RuntimeError("retry full layers")
        return {"status": "pass", "elapsed_s": 0.01}

    monkeypatch.setattr(runner.FastSanityCluster, "connect", connect)
    monkeypatch.setattr(runner, "infer_fast_sanity_layer_override", infer)
    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    monkeypatch.setattr(
        runner, "_stop_server", lambda *a, **kw: stops.append(local.rank)
    )
    monkeypatch.setattr(runner, "_wait_server_ready", lambda *a, **kw: 0.01)
    monkeypatch.setattr(runner, "_send_chat_probe", probe)

    def run(rank):
        local.rank = rank
        return runner.run_fast_sanity(
            recipe_path=recipe,
            policy_path=policy,
            results_dir=tmp_path / str(rank),
            layer_mode=mode,
            ready_timeout=10,
            max_devices=8,
        )

    with ThreadPoolExecutor(max_workers=nodes) as pool:
        results = list(pool.map(run, range(nodes)))
    assert inferred == [0]
    assert probes == ([(0, 9985)] if scenario == "pass" else [(0, 9985), (0, 9986)])
    assert len(launches) == len(stops) == nodes * len(probes)
    assert len({name for _, name in launches}) == len(probes)
    assert list(tmp_path.glob("*/summary.json")) == [tmp_path / "0/summary.json"]
    summary = json.loads((tmp_path / "0/summary.json").read_text())
    assert all(res["attempts"] == summary["attempts"] for res in results)
    assert summary["status"] == ("fail" if scenario.endswith("crash") else "pass")
    if scenario.endswith("crash"):
        assert "worker 1" in summary["attempts"][-1]["error"]
    if scenario == "recover":
        short, full = summary["attempts"]
        assert short["worker_failed"]
        assert short["error"] == "retry full layers"
        assert full["status"] == "pass"
        # The primary may still need all three probe deadlines after a peer exit.
        assert len(store.shutdown_timeouts) == 2
        assert min(store.shutdown_timeouts) >= 420
    log = (tmp_path / "0/vllm_serve_fast_2l.log").read_text()
    for rank in range(nodes):
        assert f"node {rank} log" in log


@pytest.mark.parametrize("missing", ["ack", "log", "received"])
def test_lost_worker_keeps_primary_summary_and_healthy_logs(
    tmp_path, monkeypatch, missing
):
    # Worker 1 disappears at the indicated barrier. Workers 2 and 3 finish.
    store = BoundedStore()
    for rank in range(1, 4):
        for key in ("ack", "log", "received"):
            if rank == 1 and key == missing:
                break
            store.set(f"fast_2l/{key}/{rank}", f"node {rank} log".encode())
    cluster = runner.FastSanityCluster(0, 4, "127.0.0.1", 29500, store)
    recipe, policy = _kimi_policy(tmp_path, "decode_ep")
    monkeypatch.setattr(runner.FastSanityCluster, "connect", lambda *a: cluster)
    monkeypatch.setattr(
        runner, "validate_paths", lambda *a, **kw: {"parser_checked": False}
    )
    monkeypatch.setattr(runner, "resolve_local_checkpoint_dir", lambda *a, **kw: None)
    monkeypatch.setenv("PPU_CI_RECIPE_NODES", "4")

    def fail(*args, **kwargs):
        raise RuntimeError("primary startup failed")

    monkeypatch.setattr(runner, "_launch_resolved_server", fail)
    runner.run_fast_sanity(
        recipe_path=recipe,
        policy_path=policy,
        results_dir=tmp_path,
        layer_mode="both",
        max_devices=8,
    )
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "fail"
    (attempt,) = summary["attempts"]
    assert attempt["sync_failed"]
    assert attempt["error"] == "primary startup failed"
    assert "192.0.2.1" not in json.dumps(summary)
    assert "fast_2l/shutdown" in store.values
    assert not json.loads(store.values.get("fast_2l/retry", "false"))
    assert "fast_full/target" not in store.values
    log = (tmp_path / "vllm_serve_fast_2l.log").read_text()
    assert "node 2 log" in log and "node 3 log" in log


def test_missing_heartbeat_fails_readiness(monkeypatch):
    cluster = runner.FastSanityCluster(0, 2, "primary", 29500, Store())
    monkeypatch.setattr("ppu_fast_sanity_cluster.SYNC_TIMEOUT", 0)
    cluster.check_workers("first")
    with pytest.raises(RuntimeError, match="Lost Fast Sanity worker 1"):
        cluster.check_workers("first")


def test_healthy_worker_cannot_retry_after_another_worker_loses_result(tmp_path):
    store = BoundedStore()
    store.set(
        "fast_2l/result", json.dumps({"status": "fail", "error": "primary failed"})
    )
    peer = runner.FastSanityCluster(2, 4, "primary", 29500, store)
    attempt = peer.collect("fast_2l", tmp_path / "log", {"status": "pass"})
    assert store.check(["fast_2l/received/2"])
    # The primary could not confirm another peer's result receipt.
    store.set("fast_2l/retry", "false")
    assert not peer.confirm_retry(attempt)
    assert attempt["sync_failed"]
    assert attempt["error"] == "primary failed"


def test_worker_losing_primary_fails_without_waiting_for_retry(tmp_path):
    store = BoundedStore()
    peer = runner.FastSanityCluster(1, 2, "primary", 29500, store)
    peer.stop("fast_2l", failed=False)
    attempt = peer.collect("fast_2l", tmp_path / "log", {"status": "pass"})
    assert store.check(["fast_2l/unconfirmed/1"])
    assert attempt["status"] == "fail"
    assert attempt["sync_failed"]
    assert not peer.confirm_retry(attempt)
