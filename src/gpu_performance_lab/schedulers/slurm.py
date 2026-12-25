"""Slurm HPC scheduling (Module 7).

Renders sbatch scripts and gres.conf fragments, and parses ``sinfo``, ``squeue``
and ``sacct --parsable2`` output. Submission (``sbatch``) is a mutating action:
``submit`` refuses unless the operator approved mutation (see execution.py).
"""

from __future__ import annotations

import re
import shlex
from typing import Any

from .. import execution


def sbatch_script(job_name: str = "nccl-benchmark", nodes: int = 2, gpus_per_node: int = 4,
                  cpus_per_task: int = 8, time_limit: str = "00:20:00", partition: str | None = None,
                  exclusive: bool = True, mpi: str = "pmix", command: list[str] | None = None,
                  account: str | None = None, env: dict[str, str] | None = None,
                  output: str = "results/slurm-%x-%j.out", gpu_bind: str = "closest") -> str:
    command = command or ["./build/all_reduce_perf_mpi", "-b", "8", "-e", "128M", "-f", "2", "-g", "1"]
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --nodes={nodes}",
        f"#SBATCH --ntasks-per-node={gpus_per_node}",
        f"#SBATCH --gres=gpu:{gpus_per_node}",
        f"#SBATCH --cpus-per-task={cpus_per_task}",
        f"#SBATCH --time={time_limit}",
        f"#SBATCH --output={output}",
    ]
    if partition:
        lines.append(f"#SBATCH --partition={partition}")
    if account:
        lines.append(f"#SBATCH --account={account}")
    if exclusive:
        lines.append("#SBATCH --exclusive")
    lines += ["", "set -euo pipefail", 'echo "job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST"',
              "export NCCL_DEBUG=INFO", "export NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH",
              'export GPULAB_NNODES="$SLURM_NNODES"']
    for k, v in (env or {}).items():
        if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", k):
            raise ValueError(f"invalid env name {k}")
        lines.append(f"export {k}={shlex.quote(v)}")
    lines += ["", "# Record what the scheduler actually allocated.",
              "srun --ntasks-per-node=1 nvidia-smi -L || true",
              "srun --ntasks-per-node=1 nvidia-smi topo -m || true", "",
              f"srun --mpi={mpi} --cpu-bind=cores --gpu-bind={gpu_bind} \\",
              "  " + " ".join(shlex.quote(c) for c in command), ""]
    return "\n".join(lines)


def gres_conf(node_name: str, gpus: int, gpu_type: str = "h100", nic_cpus: dict[int, str] | None = None,
              autodetect: str | None = "nvml") -> str:
    """gres.conf fragment. With AutoDetect=nvml Slurm derives Cores= affinity itself."""
    if autodetect:
        return f"AutoDetect={autodetect}\nNodeName={node_name} Name=gpu Type={gpu_type} Count={gpus}\n"
    lines = []
    for i in range(gpus):
        cores = f" Cores={nic_cpus[i]}" if nic_cpus and i in nic_cpus else ""
        lines.append(f"NodeName={node_name} Name=gpu Type={gpu_type} File=/dev/nvidia{i}{cores}")
    return "\n".join(lines) + "\n"


def parse_sinfo(text: str) -> list[dict[str, Any]]:
    """Parse ``sinfo -N -h -o '%N|%P|%T|%G|%c|%m'``."""
    out = []
    for line in text.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 4:
            continue
        gres = parts[3]
        m = re.search(r"gpu(?::([\w-]+))?:(\d+)", gres)
        out.append({"node": parts[0], "partition": parts[1].rstrip("*"), "state": parts[2],
                    "gpu_type": m.group(1) if m else None, "gpus": int(m.group(2)) if m else 0,
                    "cpus": int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else None,
                    "memory_mb": int(parts[5]) if len(parts) > 5 and parts[5].isdigit() else None})
    return out


def parse_squeue(text: str) -> list[dict[str, Any]]:
    """Parse ``squeue -h -o '%i|%j|%T|%M|%D|%R|%b'``."""
    out = []
    for line in text.splitlines():
        p = line.strip().split("|")
        if len(p) < 6:
            continue
        out.append({"job_id": p[0], "name": p[1], "state": p[2], "elapsed": p[3], "nodes": int(p[4]) if p[4].isdigit()
                    else None, "reason_or_nodelist": p[5], "tres_per_node": p[6] if len(p) > 6 else None})
    return out


def parse_sacct(text: str) -> list[dict[str, Any]]:
    """Parse ``sacct --parsable2`` (first line is the header)."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    header = lines[0].split("|")
    rows = []
    for ln in lines[1:]:
        vals = ln.split("|")
        rec: dict[str, Any] = dict(zip(header, vals))
        tres = rec.get("AllocTRES", "")
        m = re.search(r"gres/gpu(?::[\w-]+)?=(\d+)", tres)
        rec["alloc_gpus"] = int(m.group(1)) if m else 0
        rec["elapsed_s"] = elapsed_to_seconds(rec.get("Elapsed", ""))
        rows.append(rec)
    return rows


def elapsed_to_seconds(s: str) -> int | None:
    """Slurm elapsed format: [DD-]HH:MM:SS or MM:SS."""
    if not s:
        return None
    days = 0
    if "-" in s:
        d, s = s.split("-", 1)
        days = int(d)
    parts = [int(x) for x in s.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, sec = parts[-3:]
    return days * 86400 + h * 3600 + m * 60 + sec


def gpu_hours(rows: list[dict[str, Any]]) -> float:
    """GPU-hours from sacct job-level rows (steps like ``123.batch`` excluded)."""
    total = 0.0
    for r in rows:
        if "." in r.get("JobID", ""):
            continue
        if r.get("elapsed_s") and r.get("alloc_gpus"):
            total += r["elapsed_s"] * r["alloc_gpus"] / 3600
    return round(total, 3)


def submit(script_path: str, approved: bool = False) -> execution.CommandOutput:
    """Submit a job. Refused unless approved and GPULAB_ALLOW_MUTATION=1."""
    return execution.run(["sbatch", script_path], timeout=30, allow_mutation=approved)
