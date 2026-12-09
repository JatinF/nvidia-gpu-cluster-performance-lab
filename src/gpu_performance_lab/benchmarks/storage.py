"""Storage and data-pipeline benchmarking (Module 9).

* fio: argv builder (read-only by default) and JSON parser.
* gdsio: GPUDirect Storage vs CPU-mediated output parser.
* checkpoint: real local write/read/verify benchmark (runs on CPU; tagged as such).
* dataloader: synthetic DataLoader throughput probe.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

GDS_XFER = {"0": "GPU_DIRECT", "1": "CPU_ONLY", "2": "CPU_GPU", "3": "CPU_ASYNC_GPU", "4": "CPU_CACHED_GPU",
            "5": "GPU_DIRECT_ASYNC", "6": "GPU_BATCH"}


def fio_command(filename: str, rw: str = "read", bs: str = "1M", iodepth: int = 32, runtime_s: int = 30,
                direct: bool = True, numjobs: int = 1, size: str | None = None, allow_write: bool = False,
                name: str = "gpulab") -> list[str]:
    """Build a fio argv. Write workloads are refused unless ``allow_write`` is set.

    Read workloads add ``--readonly`` so fio itself refuses to write to the target.
    """
    writes = any(w in rw for w in ("write", "trim", "rw", "randrw"))
    if writes and not allow_write:
        raise PermissionError("write workloads require allow_write=True and a disposable target file")
    argv = ["fio", f"--name={name}", f"--filename={filename}", f"--rw={rw}", f"--bs={bs}",
            f"--iodepth={iodepth}", f"--direct={1 if direct else 0}", f"--runtime={runtime_s}", "--time_based",
            f"--numjobs={numjobs}", "--group_reporting", "--ioengine=libaio", "--output-format=json"]
    if size:
        argv.append(f"--size={size}")
    if not writes:
        argv.append("--readonly")
    return argv


def parse_fio_json(text: str) -> dict[str, Any]:
    # fio may print warnings before the JSON document.
    start = text.find("{")
    data = json.loads(text[start:])
    jobs = data.get("jobs", [])
    out: dict[str, Any] = {"fio_version": data.get("fio version"), "jobs": []}
    for j in jobs:
        rec: dict[str, Any] = {"name": j.get("jobname")}
        for d in ("read", "write"):
            s = j.get(d) or {}
            if not s.get("io_bytes"):
                continue
            clat = (s.get("clat_ns") or {}).get("percentile") or {}
            rec[d] = {
                "bw_mib_s": round(s.get("bw", 0) / 1024, 2),  # fio bw is KiB/s
                "iops": round(s.get("iops", 0), 1),
                "lat_mean_us": round((s.get("lat_ns") or {}).get("mean", 0) / 1000, 2),
                "clat_p99_us": round(clat.get("99.000000", 0) / 1000, 2) if clat else None,
                "io_bytes": s.get("io_bytes"),
            }
        out["jobs"].append(rec)
    return out


_GDS = re.compile(
    r"IoType:\s*(\w+)\s+XferType:\s*(\w+)\s+Threads:\s*(\d+).*?IOSize:\s*(\d+)\(KiB\)\s+"
    r"Throughput:\s*([\d.]+)\s*GiB/sec,\s*Avg_Latency:\s*([\d.]+)\s*usecs")


def gdsio_command(directory: str, gpu: int = 0, xfer_type: int = 0, io_type: int = 0, threads: int = 8,
                  size: str = "1G", io_size: str = "1M", duration_s: int = 30) -> list[str]:
    """``gdsio`` argv. ``io_type`` 0=read (default, non-destructive), 1=write."""
    return ["gdsio", "-D", directory, "-d", str(gpu), "-w", str(threads), "-s", size, "-i", io_size,
            "-x", str(xfer_type), "-I", str(io_type), "-T", str(duration_s)]


def parse_gdsio(text: str) -> list[dict[str, Any]]:
    out = []
    for m in _GDS.finditer(text):
        out.append({"io_type": m.group(1), "xfer_type": m.group(2), "threads": int(m.group(3)),
                    "io_size_kib": int(m.group(4)), "throughput_gib_s": float(m.group(5)),
                    "avg_latency_us": float(m.group(6))})
    return out


def gds_speedup(rows: list[dict[str, Any]]) -> float | None:
    gpud = [r["throughput_gib_s"] for r in rows if r["xfer_type"].upper() in ("GPUD", "GPU_DIRECT")]
    cpu = [r["throughput_gib_s"] for r in rows if r["xfer_type"].upper() in ("CPUONLY", "CPU_GPU", "CPU_ONLY")]
    if gpud and cpu and max(cpu) > 0:
        return round(max(gpud) / max(cpu), 3)
    return None


def checkpoint_benchmark(size_mib: int = 256, shards: int = 4, directory: str | None = None,
                         fsync: bool = True) -> dict[str, Any]:
    """Write, read back and verify ``shards`` files totalling ``size_mib``.

    Measures what this host's filesystem does; it is a CPU-tier measurement and
    says nothing about GPU or GPUDirect Storage paths.
    """
    shard_bytes = (size_mib * 2**20) // shards
    payloads = [hashlib.sha256(str(i).encode()).digest() * (shard_bytes // 32) for i in range(shards)]
    digests = [hashlib.sha256(p).hexdigest() for p in payloads]
    with tempfile.TemporaryDirectory(dir=directory) as d:
        paths = [Path(d) / f"shard_{i:03d}.bin" for i in range(shards)]
        t0 = time.perf_counter()
        for p, data in zip(paths, payloads):
            with open(p, "wb") as f:
                f.write(data)
                if fsync:
                    f.flush()
                    os.fsync(f.fileno())
        write_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        read_digests = []
        for p in paths:
            read_digests.append(hashlib.sha256(p.read_bytes()).hexdigest())
        read_s = time.perf_counter() - t0
    ok = sum(1 for a, b in zip(digests, read_digests) if a == b)
    total = shard_bytes * shards
    return {
        "bytes": total,
        "shards": shards,
        "write_s": round(write_s, 4),
        "read_s": round(read_s, 4),
        "write_mib_s": round(total / 2**20 / write_s, 1) if write_s else None,
        "read_mib_s": round(total / 2**20 / read_s, 1) if read_s else None,
        "integrity_pct": round(ok / shards * 100, 2),
        "fsync": fsync,
        "note": "read path likely served from page cache; use fio --direct=1 for device bandwidth",
    }


def dataloader_benchmark(num_samples: int = 2048, sample_kib: int = 64, batch_size: int = 32, workers: int = 0,
                         decode_us: float = 0.0) -> dict[str, Any]:
    """Synthetic DataLoader throughput probe (requires torch)."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    class Synthetic(Dataset):
        def __len__(self) -> int:
            return num_samples

        def __getitem__(self, i: int):
            if decode_us:
                end = time.perf_counter() + decode_us / 1e6
                while time.perf_counter() < end:
                    pass
            return torch.full((sample_kib * 256,), i % 255, dtype=torch.float32)

    dl = DataLoader(Synthetic(), batch_size=batch_size, num_workers=workers)
    t0 = time.perf_counter()
    n = 0
    for b in dl:
        n += b.shape[0]
    dt = time.perf_counter() - t0
    return {"samples": n, "seconds": round(dt, 4), "samples_per_s": round(n / dt, 1),
            "mib_per_s": round(n * sample_kib / 1024 / dt, 1), "workers": workers}
