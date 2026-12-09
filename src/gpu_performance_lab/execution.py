"""Safe command execution.

Rules enforced here (see SECURITY.md):

* argv arrays only - never ``shell=True``;
* the executable must be on an allowlist;
* read-only diagnostics by default - mutating subcommands are refused unless the
  caller passes ``allow_mutation=True`` *and* the operator set
  ``GPULAB_ALLOW_MUTATION=1``;
* every call has a timeout and a bounded output size;
* a missing tool is reported as unavailable, never as a failure or a pass.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field

from .logging_utils import get_logger

log = get_logger(__name__)

# Executables the framework may invoke. Anything else is refused.
ALLOWED_EXECUTABLES: frozenset[str] = frozenset(
    {
        # GPU
        "nvidia-smi", "dcgmi", "nsys", "ncu", "nvcc",
        # CPU / NUMA / PCIe
        "lscpu", "numactl", "lspci", "lstopo",
        # RDMA / network
        "rdma", "ibv_devinfo", "ibstat", "iblinkinfo", "ibdev2netdev", "ethtool", "ip",
        "ib_write_bw", "ib_read_bw", "ib_send_bw", "ib_write_lat", "ib_read_lat", "iperf3",
        # Storage
        "lsblk", "fio", "gdsio", "gdscheck", "df",
        # NCCL tests and launchers
        "all_reduce_perf", "all_gather_perf", "reduce_scatter_perf", "alltoall_perf",
        "broadcast_perf", "sendrecv_perf", "all_reduce_perf_mpi", "mpirun", "torchrun",
        # Schedulers
        "kubectl", "helm", "sbatch", "srun", "squeue", "sacct", "sinfo", "scontrol",
        # Software inventory
        "uname", "git", "python", "python3", "docker", "nvidia-ctk",
    }
)

# Subcommand fragments that change state. Refused unless explicitly approved.
MUTATING_MARKERS: tuple[tuple[str, str], ...] = (
    ("nvidia-smi", "-pm"), ("nvidia-smi", "-pl"), ("nvidia-smi", "-r"), ("nvidia-smi", "-mig"),
    ("nvidia-smi", "-lgc"), ("nvidia-smi", "-ac"), ("nvidia-smi", "--gpu-reset"),
    ("ethtool", "-s"), ("ethtool", "-K"), ("ethtool", "-A"), ("ethtool", "-G"),
    ("ip", "set"), ("ip", "add"), ("ip", "del"),
    ("kubectl", "apply"), ("kubectl", "delete"), ("kubectl", "label"), ("kubectl", "taint"),
    ("kubectl", "create"), ("helm", "install"), ("helm", "upgrade"), ("helm", "uninstall"),
    ("sbatch", ""), ("scontrol", "update"),
)

MAX_OUTPUT_BYTES = 8 * 1024 * 1024


class CommandRefused(PermissionError):
    pass


@dataclass
class CommandOutput:
    argv: list[str]
    available: bool
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""
    duration_s: float = 0.0
    timed_out: bool = False
    env_overrides: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.available and not self.timed_out and self.returncode == 0


def tool_available(name: str) -> bool:
    return shutil.which(name) is not None


def is_mutating(argv: list[str]) -> bool:
    exe = os.path.basename(argv[0])
    rest = argv[1:]
    for tool, marker in MUTATING_MARKERS:
        if exe != tool:
            continue
        if marker == "":
            return True
        if marker in rest:
            return True
    return False


def validate(argv: list[str], allow_mutation: bool = False) -> None:
    if not argv or not isinstance(argv, list) or not all(isinstance(a, str) for a in argv):
        raise CommandRefused("argv must be a non-empty list of strings")
    exe = os.path.basename(argv[0])
    if exe.endswith(".exe"):
        exe = exe[:-4]
    if exe not in ALLOWED_EXECUTABLES and not argv[0].startswith(("./build/", "build/")):
        raise CommandRefused(f"executable not allowlisted: {exe}")
    for a in argv:
        if any(ch in a for ch in ("\n", "\x00")):
            raise CommandRefused("control characters in argument")
    if is_mutating(argv):
        approved = allow_mutation and os.environ.get("GPULAB_ALLOW_MUTATION") == "1"
        if not approved:
            raise CommandRefused(
                f"mutating command refused (read-only default): {' '.join(argv)}. "
                "Requires allow_mutation=True and GPULAB_ALLOW_MUTATION=1."
            )


def run(
    argv: list[str],
    timeout: float = 60.0,
    env: dict[str, str] | None = None,
    allow_mutation: bool = False,
) -> CommandOutput:
    validate(argv, allow_mutation=allow_mutation)
    if shutil.which(argv[0]) is None and not os.path.exists(argv[0]):
        log.info("tool unavailable", extra={"argv": argv})
        return CommandOutput(argv=argv, available=False, env_overrides=env or {})
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    start = time.perf_counter()
    try:
        proc = subprocess.run(  # noqa: S603 - argv array, allowlisted, no shell
            argv,
            capture_output=True,
            timeout=timeout,
            env=full_env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return CommandOutput(
            argv=argv,
            available=True,
            timed_out=True,
            stdout=(exc.stdout or b"")[:MAX_OUTPUT_BYTES].decode("utf-8", "replace"),
            duration_s=time.perf_counter() - start,
            env_overrides=env or {},
        )
    out = CommandOutput(
        argv=argv,
        available=True,
        returncode=proc.returncode,
        stdout=proc.stdout[:MAX_OUTPUT_BYTES].decode("utf-8", "replace"),
        stderr=proc.stderr[:MAX_OUTPUT_BYTES].decode("utf-8", "replace"),
        duration_s=time.perf_counter() - start,
        env_overrides=env or {},
    )
    log.info("command finished", extra={"argv": argv, "rc": proc.returncode, "s": round(out.duration_s, 3)})
    return out
