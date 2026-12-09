"""Execution safety, config, models, logging, store."""

import json
import logging

import pytest

from gpu_performance_lab import execution
from gpu_performance_lab.config import list_profiles, load_profile
from gpu_performance_lab.logging_utils import JsonFormatter
from gpu_performance_lab.models import BenchmarkResult, EvidenceTier, Status
from gpu_performance_lab.store import EvidenceStore


@pytest.mark.parametrize("argv", [["rm", "-rf", "/"], ["bash", "-c", "x"], ["curl", "http://x"], ["sh"]])
def test_non_allowlisted_refused(argv):
    with pytest.raises(execution.CommandRefused):
        execution.validate(argv)


@pytest.mark.parametrize("argv", [["nvidia-smi", "-pl", "300"], ["nvidia-smi", "-r"], ["ethtool", "-s", "eth0"],
                                  ["kubectl", "apply", "-f", "x"], ["helm", "install", "x"], ["sbatch", "job.sh"],
                                  ["scontrol", "update", "x"], ["nvidia-smi", "-mig", "1"]])
def test_mutating_refused_by_default(argv):
    with pytest.raises(execution.CommandRefused):
        execution.validate(argv)


@pytest.mark.parametrize("argv", [["nvidia-smi", "-q"], ["ethtool", "-S", "eth0"], ["kubectl", "get", "nodes"],
                                  ["ibstat"], ["./build/all_reduce_perf", "-g", "8"]])
def test_read_only_allowed(argv):
    execution.validate(argv)


def test_mutation_needs_both_flag_and_env(monkeypatch):
    argv = ["kubectl", "apply", "-f", "x"]
    with pytest.raises(execution.CommandRefused):
        execution.validate(argv, allow_mutation=True)
    monkeypatch.setenv("GPULAB_ALLOW_MUTATION", "1")
    execution.validate(argv, allow_mutation=True)


def test_control_chars_and_bad_types_refused():
    with pytest.raises(execution.CommandRefused):
        execution.validate(["nvidia-smi", "a\nb"])
    with pytest.raises(execution.CommandRefused):
        execution.validate("nvidia-smi -L")  # type: ignore[arg-type]
    with pytest.raises(execution.CommandRefused):
        execution.validate([])


def test_run_unavailable_tool_is_explicit():
    out = execution.run(["ibstat"]) if not execution.tool_available("ibstat") else None
    if out is not None:
        assert out.available is False and not out.ok and out.returncode is None


def test_run_real_command_with_timeout():
    out = execution.run(["python", "-c", "print('hi')"], timeout=30)
    assert out.ok and out.stdout.strip() == "hi"
    slow = execution.run(["python", "-c", "import time; time.sleep(5)"], timeout=0.5)
    assert slow.timed_out and not slow.ok


def test_profiles_load():
    names = list_profiles()
    for n in ("cpu-simulation", "single-gpu", "multi-gpu", "multi-node-rdma", "h100-reference", "h200-reference",
              "blackwell-reference"):
        assert n in names
        p = load_profile(n)
        assert p.name == n


def test_hardware_profiles_unverified():
    for n in ("h100-reference", "h200-reference", "blackwell-reference", "multi-node-rdma"):
        assert load_profile(n).hardware.verified is False


def test_profile_not_found():
    with pytest.raises(FileNotFoundError):
        load_profile("does-not-exist")


def test_benchmark_result_measured_flag():
    r = BenchmarkResult(run_id="r", suite="s", name="n", status=Status.SKIPPED, tier=EvidenceTier.CPU)
    assert not r.measured
    assert BenchmarkResult(run_id="r", suite="s", name="n", status=Status.FAIL, tier=EvidenceTier.CPU).measured


def test_status_values():
    assert [s.value for s in Status] == ["PASS", "FAIL", "SKIPPED", "NOT RUN"]


def test_json_formatter():
    rec = logging.LogRecord("x", logging.INFO, __file__, 1, "hello", (), None)
    rec.argv = ["a"]
    d = json.loads(JsonFormatter().format(rec))
    assert d["msg"] == "hello" and d["argv"] == ["a"] and d["level"] == "info"


def test_store_roundtrip(tmp_path):
    s = EvidenceStore(tmp_path / "db.sqlite3")
    r = BenchmarkResult(run_id="run1", suite="nccl", name="all_reduce", status=Status.SKIPPED, tier=EvidenceTier.CPU,
                        reason="no gpu")
    rid = s.add_result(r)
    rows = s.list("benchmark")
    assert rows[0]["status"] == "SKIPPED" and rows[0]["tier"] == "cpu_measurement"
    assert s.get(rid)["payload"]["reason"] == "no gpu"
    assert s.get(9999) is None and len(s.run("run1")) == 1
