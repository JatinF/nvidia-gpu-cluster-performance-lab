"""Nsight Systems profiling workflow (Module 8).

Builds ``nsys profile`` / ``nsys stats`` command lines and parses the CSV
kernel summary to quantify NCCL communication share and top kernels.
"""

from __future__ import annotations

import csv
import io
from typing import Any

from .. import execution


def profile_command(output: str, program: list[str], trace: str = "cuda,nvtx,osrt",
                    sample: str = "none", cuda_memory_usage: bool = False, duration_s: int | None = None) -> list[str]:
    argv = ["nsys", "profile", f"--trace={trace}", f"--sample={sample}", f"--output={output}", "--force-overwrite=true"]
    if cuda_memory_usage:
        argv.append("--cuda-memory-usage=true")
    if duration_s:
        argv.append(f"--duration={duration_s}")
    return [*argv, *program]


def stats_command(report: str, rep_file: str, fmt: str = "csv") -> list[str]:
    return ["nsys", "stats", "--report", report, "--format", fmt, "--force-export=true", rep_file]


def parse_kernel_summary(text: str) -> list[dict[str, Any]]:
    """Parse ``nsys stats --report cuda_gpu_kern_sum --format csv``."""
    # nsys prints preamble lines before the CSV header; start at the header.
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith('"Time') or ln.startswith("Time")), None)
    if start is None:
        return []
    rows = []
    for rec in csv.DictReader(io.StringIO("\n".join(lines[start:]))):
        try:
            rows.append({
                "name": rec.get("Name", ""),
                "time_pct": float(rec.get("Time (%)", 0) or 0),
                "total_ns": int(float(rec.get("Total Time (ns)", 0) or 0)),
                "instances": int(float(rec.get("Instances", 0) or 0)),
                "avg_ns": float(rec.get("Avg (ns)", 0) or 0),
            })
        except ValueError:
            continue
    return rows


def kernel_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = sum(r["total_ns"] for r in rows) or 1
    nccl = sum(r["total_ns"] for r in rows if "nccl" in r["name"].lower())
    gemm = sum(r["total_ns"] for r in rows if any(t in r["name"].lower() for t in ("gemm", "cutlass", "sm90_xmma",
                                                                                     "ampere_", "matmul")))
    top = sorted(rows, key=lambda r: -r["total_ns"])[:5]
    return {
        "kernel_time_ns": total,
        "nccl_fraction": round(nccl / total, 4),
        "gemm_fraction": round(gemm / total, 4),
        "top_kernels": [{"name": r["name"][:120], "time_pct": r["time_pct"]} for r in top],
    }


def available() -> bool:
    return execution.tool_available("nsys")
