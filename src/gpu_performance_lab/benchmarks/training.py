"""Distributed training benchmark orchestration (Module 4).

Runs the scripts in ``workloads/training`` and turns their ``GPULAB_METRICS``
line into a ``BenchmarkResult``. The evidence tier is taken from what the
workload reports it actually ran on (CPU vs CUDA), never from the request.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import uuid
from typing import Any

from ..models import BenchmarkResult, CommandRecord, EvidenceTier, Status
from ..provenance import collect as collect_provenance

from ..paths import repo_root

WORKLOAD_DIR = repo_root() / "workloads" / "training"
SCRIPTS = {"single": "train_single_gpu.py", "ddp": "train_ddp.py", "fsdp": "train_fsdp.py"}


def parse_metrics(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith("GPULAB_METRICS "):
            return json.loads(line[len("GPULAB_METRICS "):])
    return None


def build_command(mode: str, nproc: int = 1, steps: int = 20, batch_size: int = 8, precision: str = "fp32",
                  grad_accum: int = 1, grad_checkpointing: bool = False, checkpoint: bool = False,
                  launcher: str = "auto", nnodes: int = 1, rdzv_endpoint: str | None = None,
                  extra: list[str] | None = None) -> list[str]:
    if mode not in SCRIPTS:
        raise ValueError(f"mode must be one of {sorted(SCRIPTS)}")
    script = str(WORKLOAD_DIR / SCRIPTS[mode])
    wl = ["--steps", str(steps), "--batch-size", str(batch_size), "--precision", precision,
          "--grad-accum", str(grad_accum)]
    if grad_checkpointing:
        wl.append("--grad-checkpointing")
    if checkpoint:
        wl.append("--checkpoint")
    wl += extra or []
    if mode == "single":
        return [sys.executable, script, *wl]
    use_torchrun = launcher == "torchrun" or (launcher == "auto" and nnodes > 1)
    if use_torchrun:
        cmd = ["torchrun", f"--nnodes={nnodes}", f"--nproc-per-node={nproc}"]
        cmd += [f"--rdzv-endpoint={rdzv_endpoint}", "--rdzv-backend=c10d"] if rdzv_endpoint else ["--standalone"]
        return [*cmd, script, *wl]
    return [sys.executable, script, "--spawn", str(nproc), *wl]


def run(mode: str, nproc: int = 1, timeout: float = 1800.0, **kw: Any) -> BenchmarkResult:
    argv = build_command(mode, nproc=nproc, **kw)
    run_id = uuid.uuid4().hex[:12]
    if argv[0] == "torchrun" and shutil.which("torchrun") is None:
        return BenchmarkResult(run_id=run_id, suite="training", name=mode, status=Status.SKIPPED,
                               tier=EvidenceTier.CPU, reason="torchrun not found on PATH",
                               commands=[CommandRecord(argv=argv)], provenance=collect_provenance())
    try:
        import torch  # noqa: F401
    except ImportError:
        return BenchmarkResult(run_id=run_id, suite="training", name=mode, status=Status.SKIPPED,
                               tier=EvidenceTier.CPU, reason="PyTorch not installed (pip install '.[training]')",
                               commands=[CommandRecord(argv=argv)], provenance=collect_provenance())
    t0 = time.perf_counter()
    # Workload scripts are repo files executed with the current interpreter; argv is a fixed array.
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False,  # noqa: S603
                          env={**__import__("os").environ, "USE_LIBUV": "0"})
    dur = time.perf_counter() - t0
    metrics = parse_metrics(proc.stdout)
    cmd = CommandRecord(argv=argv, returncode=proc.returncode, duration_s=round(dur, 3))
    if proc.returncode != 0 or metrics is None:
        return BenchmarkResult(run_id=run_id, suite="training", name=mode, status=Status.FAIL, tier=EvidenceTier.CPU,
                               reason=f"workload failed rc={proc.returncode}", commands=[cmd],
                               raw_log=(proc.stdout + proc.stderr)[-10000:], provenance=collect_provenance())
    tier = EvidenceTier(metrics.get("evidence_tier", "cpu_measurement"))
    return BenchmarkResult(
        run_id=run_id, suite="training", name=mode, status=Status.PASS, tier=tier, metrics=metrics,
        units={"step_time": "s", "samples_per_s": "samples/s", "tokens_per_s": "tokens/s", "memory": "MiB"},
        repetitions=metrics.get("measured_steps", 0), config={"mode": mode, "nproc": nproc, **kw},
        commands=[cmd], raw_log=proc.stdout[-5000:], provenance=collect_provenance(),
    )


def scaling_efficiency(single: dict[str, Any], multi: dict[str, Any]) -> dict[str, Any]:
    """Weak-scaling efficiency: multi throughput / (world_size x single throughput)."""
    s, m = single.get("samples_per_s"), multi.get("samples_per_s")
    w = multi.get("world_size") or 1
    if not s or not m:
        return {"scaling_efficiency": None}
    return {"scaling_efficiency": round(m / (s * w), 4), "speedup": round(m / s, 3), "world_size": w}


def throughput_regression_pct(baseline: dict[str, Any], candidate: dict[str, Any]) -> float | None:
    b, c = baseline.get("samples_per_s"), candidate.get("samples_per_s")
    if not b or c is None:
        return None
    return round((b - c) / b * 100, 2)
