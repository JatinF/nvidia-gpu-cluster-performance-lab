"""Real CPU distributed training runs (Gloo). These are genuine executions, tagged cpu_measurement."""

import pytest

from gpu_performance_lab.benchmarks import training
from gpu_performance_lab.models import EvidenceTier, Status

torch = pytest.importorskip("torch")
pytestmark = [pytest.mark.integration, pytest.mark.slow]

SMALL = ["--d-model", "64", "--layers", "1", "--seq-len", "32", "--vocab", "512"]


def test_single_process_training_runs():
    r = training.run("single", steps=3, batch_size=4, checkpoint=True, extra=SMALL + ["--warmup", "1"])
    assert r.status == Status.PASS, r.raw_log
    expected = EvidenceTier.CPU if not torch.cuda.is_available() else EvidenceTier.SINGLE_GPU
    assert r.tier == expected
    assert r.metrics["samples_per_s"] > 0 and r.metrics["checkpoint_integrity_ok"] is True


def test_ddp_two_process_gloo():
    r = training.run("ddp", nproc=2, steps=4, batch_size=4, extra=SMALL + ["--warmup", "1"])
    assert r.status == Status.PASS, r.raw_log
    m = r.metrics
    assert m["world_size"] == 2 and m["backend"] in ("gloo", "nccl")
    assert len(m["per_rank_step_median_s"]) == 2 and m["exposed_comm_s"] >= 0


def test_fsdp_two_process_shards_parameters():
    r = training.run("fsdp", nproc=2, steps=2, batch_size=4, extra=SMALL + ["--warmup", "1"])
    assert r.status == Status.PASS, r.raw_log
    assert r.metrics["world_size"] == 2 and r.metrics["local_param_shard"] > 0


def test_grad_accum_and_checkpointing_flags():
    r = training.run("single", steps=2, batch_size=2, grad_accum=2, grad_checkpointing=True,
                     extra=SMALL + ["--warmup", "1"])
    assert r.status == Status.PASS and r.metrics["grad_accum"] == 2 and r.metrics["grad_checkpointing"] is True
