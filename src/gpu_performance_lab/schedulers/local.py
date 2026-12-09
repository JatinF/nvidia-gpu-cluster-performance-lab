"""Local capability discovery and preflight.

Preflight answers: "Given this host, which suites of a profile can run, and why
not the others?" Missing capabilities become explicit SKIPPED reasons.
"""

from __future__ import annotations

from typing import Any

from .. import execution
from ..config import Profile

CAPABILITY_TOOLS: dict[str, list[str]] = {
    "nvidia_driver": ["nvidia-smi"],
    "cuda_toolkit": ["nvcc"],
    "dcgm": ["dcgmi"],
    "nsight_systems": ["nsys"],
    "rdma_core": ["ibv_devinfo", "rdma"],
    "infiniband_diags": ["ibstat"],
    "perftest": ["ib_write_bw"],
    "mpi": ["mpirun"],
    "torchrun": ["torchrun"],
    "fio": ["fio"],
    "gds": ["gdsio"],
    "kubectl": ["kubectl"],
    "helm": ["helm"],
    "slurm": ["sbatch", "srun"],
    "docker": ["docker"],
}

SUITE_REQUIREMENTS: dict[str, list[str]] = {
    "discovery": [],
    "nccl": ["nvidia_driver", "gpu>=1"],
    "nccl_multinode": ["nvidia_driver", "mpi", "rdma_core", "gpu>=1", "nodes>=2"],
    "rdma": ["rdma_core", "perftest"],
    "training": ["torch"],
    "training_gpu": ["torch", "nvidia_driver", "gpu>=1"],
    "inference": ["nvidia_driver", "gpu>=1"],
    "storage": ["fio"],
    "gds": ["gds", "nvidia_driver", "gpu>=1"],
    "dcgm": ["dcgm", "nvidia_driver"],
    "nsight": ["nsight_systems", "nvidia_driver"],
    "kubernetes": ["kubectl"],
    "slurm": ["slurm"],
    "simulation": [],
}


def detect_capabilities(gpu_count: int | None = None, nodes: int = 1) -> dict[str, Any]:
    caps: dict[str, Any] = {k: all(execution.tool_available(t) for t in tools) for k, tools in CAPABILITY_TOOLS.items()}
    try:
        import torch  # noqa: F401

        caps["torch"] = True
        caps["torch_cuda"] = bool(torch.cuda.is_available())
    except ImportError:
        caps["torch"] = False
        caps["torch_cuda"] = False
    if gpu_count is None:
        gpu_count = 0
        if caps["nvidia_driver"]:
            out = execution.run(["nvidia-smi", "-L"], timeout=15)
            gpu_count = sum(1 for ln in out.stdout.splitlines() if ln.startswith("GPU ")) if out.ok else 0
    caps["gpu_count"] = gpu_count
    caps["nodes"] = nodes
    return caps


def _requirement_met(req: str, caps: dict[str, Any]) -> bool:
    if req.startswith("gpu>="):
        return int(caps.get("gpu_count", 0)) >= int(req[5:])
    if req.startswith("nodes>="):
        return int(caps.get("nodes", 1)) >= int(req[7:])
    return bool(caps.get(req))


def preflight(profile: Profile, caps: dict[str, Any]) -> dict[str, Any]:
    suites = []
    for suite in profile.suites:
        reqs = SUITE_REQUIREMENTS.get(suite, [])
        missing = [r for r in reqs if not _requirement_met(r, caps)]
        suites.append({"suite": suite, "runnable": not missing, "missing": missing,
                       "status": "READY" if not missing else "SKIPPED"})
    missing_caps = [c for c in profile.required_capabilities if not _requirement_met(c, caps)]
    return {
        "profile": profile.name,
        "required_tier": profile.required_tier.value,
        "capabilities": caps,
        "suites": suites,
        "missing_profile_capabilities": missing_caps,
        "ready": not missing_caps and all(s["runnable"] for s in suites),
        "hardware_profile_verified": profile.hardware.verified,
    }
