"""Physical hardware tests. Skipped (reported as NOT RUN) unless nvidia-smi is present.

These never run in hosted CI. They are executed on GPU nodes via the
gpu-benchmark workflow (self-hosted runner) or manually. A skipped hardware
test never counts toward qualification.
"""

import os
from pathlib import Path

import pytest

from gpu_performance_lab.inventory import discover
from gpu_performance_lab.models import Status

pytestmark = pytest.mark.hardware


def test_live_discovery_finds_gpus():
    inv = discover.discover_live()
    assert inv["gpu_count"] >= 1
    assert inv["sources"]["gpu_list"] == "collected"
    assert inv["evidence_tier"] in ("single_gpu", "multi_gpu")


def test_live_topology_parsed():
    inv = discover.discover_live()
    assert inv["topology"]["devices"], "nvidia-smi topo -m returned no devices"


def test_torch_sees_cuda():
    torch = pytest.importorskip("torch")
    assert torch.cuda.is_available()


def test_single_gpu_training_tier():
    from gpu_performance_lab.benchmarks import training

    r = training.run("single", steps=5, extra=["--device", "cuda"])
    assert r.status == Status.PASS and r.tier.value in ("single_gpu", "multi_gpu")
    assert r.metrics["peak_memory_mib"] is not None


def test_nccl_tests_single_node():
    build = os.environ.get("NCCL_TESTS_BUILD", "./build")
    if not (Path(build) / "all_reduce_perf").exists():
        pytest.skip(f"NOT RUN: nccl-tests not built at {build}")
    from gpu_performance_lab.benchmarks import nccl

    gpus = discover.discover_live()["gpu_count"]
    r = nccl.run_suite(["all_reduce"], build_dir=build, gpus=gpus)[0]
    assert r.status == Status.PASS and r.metrics["correctness_errors"] == 0
