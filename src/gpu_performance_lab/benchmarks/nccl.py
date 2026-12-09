"""NCCL collective benchmarking (Module 2) built on NVIDIA/nccl-tests.

* ``build_command`` - argv for single-node (``-g N``) or MPI multi-node runs.
* ``parse_output`` - parses nccl-tests tables (with or without redop/root columns).
* ``analyze_debug_log`` - reads ``NCCL_DEBUG=INFO`` output to establish which
  transport was *actually* used (P2P/NVLink, SHM, NET/IB, GDRDMA, Socket).
  The project never assumes a transport from configuration alone.
* ``run_suite`` - executes when binaries exist, otherwise returns SKIPPED.
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any

from .. import execution
from ..models import BenchmarkResult, CommandRecord, EvidenceTier, Status
from ..provenance import collect as collect_provenance

COLLECTIVES: dict[str, str] = {
    "all_reduce": "all_reduce_perf",
    "all_gather": "all_gather_perf",
    "reduce_scatter": "reduce_scatter_perf",
    "alltoall": "alltoall_perf",
    "broadcast": "broadcast_perf",
    "sendrecv": "sendrecv_perf",
}


def busbw_factor(collective: str, nranks: int) -> float:
    """nccl-tests bus-bandwidth correction factor (see nccl-tests doc/PERFORMANCE.md)."""
    n = max(nranks, 1)
    if collective == "all_reduce":
        return 2 * (n - 1) / n
    if collective in ("all_gather", "reduce_scatter", "alltoall"):
        return (n - 1) / n
    return 1.0  # broadcast, reduce, sendrecv


def build_command(
    collective: str = "all_reduce",
    min_bytes: str = "8",
    max_bytes: str = "128M",
    factor: int = 2,
    gpus_per_process: int = 8,
    iters: int = 20,
    warmup: int = 5,
    check: bool = True,
    build_dir: str = "./build",
    mpi: bool = False,
    nprocs: int | None = None,
    hostfile: str | None = None,
    procs_per_node: int | None = None,
) -> list[str]:
    if collective not in COLLECTIVES:
        raise ValueError(f"unknown collective {collective}; expected one of {sorted(COLLECTIVES)}")
    binary = f"{build_dir.rstrip('/')}/{COLLECTIVES[collective]}"
    args = ["-b", str(min_bytes), "-e", str(max_bytes), "-f", str(factor), "-n", str(iters),
            "-w", str(warmup), "-c", "1" if check else "0"]
    if not mpi:
        return [binary, *args, "-g", str(gpus_per_process)]
    if not nprocs:
        raise ValueError("mpi runs require nprocs")
    cmd = ["mpirun", "-np", str(nprocs)]
    if hostfile:
        cmd += ["--hostfile", hostfile]
    if procs_per_node:
        cmd += ["--map-by", f"ppr:{procs_per_node}:node"]
    # Forward NCCL environment to remote ranks.
    cmd += ["-x", "NCCL_DEBUG", "-x", "NCCL_DEBUG_SUBSYS", "-x", "NCCL_IB_DISABLE", "-x", "NCCL_SOCKET_IFNAME"]
    return [*cmd, binary + "_mpi", *args, "-g", "1"]


_HDR_RE = re.compile(r"^#\s*nThread\s+(\d+)\s+nGpus\s+(\d+).*?minBytes\s+(\d+)\s+maxBytes\s+(\d+)")
_DEV_RE = re.compile(r"^#\s+Rank\s+(\d+).*?Pid\s+(\d+)\s+on\s+(\S+)\s+device\s+(\d+)\s+\[(0x[0-9a-fA-F]+)\]\s+(.+)$")
_AVG_RE = re.compile(r"^#\s*Avg bus bandwidth\s*:\s*([\d.]+)")
_OOB_RE = re.compile(r"^#\s*Out of bounds values\s*:\s*(\d+)\s*(\w+)?")


def _f(tok: str) -> float | None:
    try:
        return float(tok)
    except ValueError:
        return None


def parse_output(text: str) -> dict[str, Any]:
    """Parse nccl-tests stdout into rows and run-level metadata."""
    rows: list[dict[str, Any]] = []
    ranks: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    avg_busbw = None
    oob = None
    oob_ok = None
    for line in text.splitlines():
        s = line.rstrip()
        if not s.strip():
            continue
        if s.lstrip().startswith("#"):
            m = _HDR_RE.match(s.strip())
            if m:
                meta.update(nthread=int(m.group(1)), ngpus=int(m.group(2)),
                            min_bytes=int(m.group(3)), max_bytes=int(m.group(4)))
            m = _DEV_RE.match(s.strip())
            if m:
                ranks.append({"rank": int(m.group(1)), "pid": int(m.group(2)), "host": m.group(3),
                              "device": int(m.group(4)), "bus_id": m.group(5), "name": m.group(6).strip()})
            m = _AVG_RE.match(s.strip())
            if m:
                avg_busbw = float(m.group(1))
            m = _OOB_RE.match(s.strip())
            if m:
                oob = int(m.group(1))
                oob_ok = (m.group(2) or "").upper() == "OK"
            continue
        toks = s.split()
        if len(toks) < 11 or not toks[0].isdigit():
            continue
        tail = toks[-8:]
        head = toks[:-8]
        size, count, dtype = int(head[0]), int(head[1]), head[2]
        redop = head[3] if len(head) > 3 else None
        root = int(head[4]) if len(head) > 4 and head[4].lstrip("-").isdigit() else None

        def wrong(t: str) -> int | None:
            return int(t) if t.isdigit() else None

        rows.append(
            {
                "size_bytes": size, "count": count, "type": dtype, "redop": redop, "root": root,
                "oop_time_us": _f(tail[0]), "oop_algbw_gbs": _f(tail[1]), "oop_busbw_gbs": _f(tail[2]),
                "oop_wrong": wrong(tail[3]),
                "ip_time_us": _f(tail[4]), "ip_algbw_gbs": _f(tail[5]), "ip_busbw_gbs": _f(tail[6]),
                "ip_wrong": wrong(tail[7]),
            }
        )
    hosts = sorted({r["host"] for r in ranks})
    return {
        "meta": meta,
        "ranks": ranks,
        "hosts": hosts,
        "nranks": len(ranks) or meta.get("ngpus"),
        "rows": rows,
        "avg_busbw_gbs": avg_busbw,
        "out_of_bounds": oob,
        "out_of_bounds_ok": oob_ok,
    }


def summarize(parsed: dict[str, Any]) -> dict[str, Any]:
    rows = parsed["rows"]
    if not rows:
        return {"valid": False, "reason": "no data rows"}
    busbw = [max(r["oop_busbw_gbs"] or 0, r["ip_busbw_gbs"] or 0) for r in rows]
    algbw = [max(r["oop_algbw_gbs"] or 0, r["ip_algbw_gbs"] or 0) for r in rows]
    small = [r for r in rows if r["size_bytes"] <= 8192]
    errors = sum((r["oop_wrong"] or 0) + (r["ip_wrong"] or 0) for r in rows)
    unchecked = any(r["oop_wrong"] is None for r in rows)
    largest = max(rows, key=lambda r: r["size_bytes"])
    return {
        "valid": True,
        "peak_busbw_gbs": round(max(busbw), 3),
        "peak_algbw_gbs": round(max(algbw), 3),
        "large_msg_busbw_gbs": round(max(largest["oop_busbw_gbs"] or 0, largest["ip_busbw_gbs"] or 0), 3),
        "large_msg_bytes": largest["size_bytes"],
        "avg_busbw_gbs": parsed.get("avg_busbw_gbs"),
        "small_msg_latency_us": round(min((r["oop_time_us"] or 1e18) for r in small), 3) if small else None,
        "correctness_errors": errors,
        "correctness_checked": not unchecked,
        "nranks": parsed.get("nranks"),
        "hosts": parsed.get("hosts"),
        "inter_node": len(parsed.get("hosts") or []) > 1,
        "sizes": len(rows),
    }


# --- NCCL_DEBUG=INFO log analysis ------------------------------------------------------------

_CHAN_RE = re.compile(r"Channel\s+\d+/\d+\s*:\s*(\d+)\[[^\]]*\]\s*->\s*(\d+)\[[^\]]*\](?:\s*\[(send|receive)\])?\s*via\s+(\S+)")
_NET_RE = re.compile(r"NET/(IB|Socket)\s*:\s*Using\s+(.+)$")
_VER_RE = re.compile(r"NCCL version\s+([\d.]+)(?:\+cuda([\d.]+))?")
_NETWORK_RE = re.compile(r"Using network\s+(\S+)")
_ENV_RE = re.compile(r"(NCCL_[A-Z_]+)\s+set by environment to\s+(\S+)")
_WARN_RE = re.compile(r"NCCL WARN\s+(.+)$")


def classify_transport(via: str) -> str:
    v = via.upper()
    if v.startswith("NET/IB") and "GDRDMA" in v:
        return "IB_GDRDMA"
    if v.startswith("NET/IB"):
        return "IB"
    if v.startswith("NET/SOCKET"):
        return "SOCKET"
    if v.startswith("NET/"):
        return "NET_PLUGIN"
    if v.startswith("P2P/CUMEM") or v.startswith("P2P/IPC") or v.startswith("P2P/DIRECT"):
        return "P2P"
    if v.startswith("P2P"):
        return "P2P"
    if v.startswith("SHM"):
        return "SHM"
    if v.startswith("COLLNET") or v.startswith("NVLS"):
        return v.split("/")[0]
    return "UNKNOWN"


def analyze_debug_log(text: str) -> dict[str, Any]:
    transports: dict[str, int] = {}
    nets: list[dict[str, str]] = []
    env: dict[str, str] = {}
    warnings: list[str] = []
    version = cuda = network = None
    for line in text.splitlines():
        m = _CHAN_RE.search(line)
        if m:
            t = classify_transport(m.group(4))
            transports[t] = transports.get(t, 0) + 1
        m = _NET_RE.search(line)
        if m:
            nets.append({"type": m.group(1), "detail": m.group(2).strip()})
        m = _VER_RE.search(line)
        if m and version is None:
            version, cuda = m.group(1), m.group(2)
        m = _NETWORK_RE.search(line)
        if m and network is None:
            network = m.group(1)
        m = _ENV_RE.search(line)
        if m:
            env[m.group(1)] = m.group(2).rstrip(".")
        m = _WARN_RE.search(line)
        if m:
            warnings.append(m.group(1).strip())
    inter = {k: v for k, v in transports.items() if k in ("IB", "IB_GDRDMA", "SOCKET", "NET_PLUGIN")}
    if inter:
        primary_inter: str | None = max(inter, key=inter.get)  # type: ignore[arg-type]
    elif network:
        primary_inter = {"IB": "IB", "Socket": "SOCKET"}.get(network, network.upper())
    else:
        primary_inter = None
    return {
        "nccl_version": version,
        "cuda_version": cuda,
        "network": network,
        "transport_counts": transports,
        "inter_node_transport": primary_inter,
        "gpudirect_rdma": transports.get("IB_GDRDMA", 0) > 0,
        "socket_fallback": primary_inter == "SOCKET",
        "net_devices": nets,
        "env": env,
        "warnings": warnings,
        "ib_disabled_by_env": env.get("NCCL_IB_DISABLE") == "1",
    }


def compare(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Regression % for bus bandwidth (positive = slower) and latency."""
    b, c = baseline.get("large_msg_busbw_gbs"), candidate.get("large_msg_busbw_gbs")
    out: dict[str, Any] = {}
    if b and c is not None:
        out["busbw_regression_pct"] = round((b - c) / b * 100, 2)
    bl, cl = baseline.get("small_msg_latency_us"), candidate.get("small_msg_latency_us")
    if bl and cl is not None:
        out["latency_increase_pct"] = round((cl - bl) / bl * 100, 2)
    return out


def scaling_efficiency(single_node_busbw: float, multi_node_busbw: float) -> float:
    """Fraction of intra-node bus bandwidth retained across nodes."""
    if single_node_busbw <= 0:
        return 0.0
    return round(multi_node_busbw / single_node_busbw, 4)


def node_variation(per_node_busbw: dict[str, float]) -> dict[str, Any]:
    """Coefficient of variation and the slowest node across per-node runs."""
    vals = list(per_node_busbw.values())
    if not vals:
        return {}
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    slowest = min(per_node_busbw, key=per_node_busbw.get)  # type: ignore[arg-type]
    return {
        "mean_gbs": round(mean, 3),
        "cv_pct": round((var ** 0.5) / mean * 100, 2) if mean else None,
        "slowest_node": slowest,
        "slowest_vs_mean_pct": round((per_node_busbw[slowest] - mean) / mean * 100, 2) if mean else None,
    }


def result_from_text(stdout: str, collective: str, tier: EvidenceTier, debug_log: str | None = None,
                     argv: list[str] | None = None, run_id: str | None = None) -> BenchmarkResult:
    parsed = parse_output(stdout)
    summary = summarize(parsed)
    metrics: dict[str, Any] = dict(summary)
    if debug_log:
        metrics["transport"] = analyze_debug_log(debug_log)
    status = Status.PASS if summary.get("valid") and summary.get("correctness_errors", 0) == 0 else Status.FAIL
    return BenchmarkResult(
        run_id=run_id or uuid.uuid4().hex[:12],
        suite="nccl",
        name=collective,
        status=status,
        tier=tier,
        reason="" if status == Status.PASS else (summary.get("reason") or "correctness errors reported"),
        metrics=metrics,
        units={"busbw": "GB/s", "algbw": "GB/s", "latency": "us"},
        repetitions=1,
        config={"collective": collective},
        commands=[CommandRecord(argv=argv or [])] if argv else [],
        raw_log=stdout[-20000:],
        provenance=collect_provenance(),
    )


def run_suite(collectives: list[str] | None = None, build_dir: str = "./build", gpus: int = 0,
              env: dict[str, str] | None = None, timeout: float = 900.0) -> list[BenchmarkResult]:
    """Run nccl-tests locally. Returns SKIPPED results when hardware/binaries are absent."""
    collectives = collectives or list(COLLECTIVES)
    results: list[BenchmarkResult] = []
    run_id = uuid.uuid4().hex[:12]
    for coll in collectives:
        binary = Path(build_dir) / COLLECTIVES[coll]
        argv = build_command(coll, gpus_per_process=max(gpus, 1), build_dir=build_dir)
        if gpus < 1:
            results.append(_skipped(run_id, coll, "no NVIDIA GPU detected (nvidia-smi unavailable or 0 GPUs)", argv))
            continue
        if not binary.exists() and not binary.with_suffix(".exe").exists():
            results.append(_skipped(run_id, coll, f"nccl-tests binary not built: {binary} (run workloads/nccl/build.sh)",
                                    argv))
            continue
        run_env = {"NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,NET,GRAPH", **(env or {})}
        out = execution.run(argv, timeout=timeout, env=run_env)
        tier = EvidenceTier.SINGLE_GPU if gpus == 1 else EvidenceTier.MULTI_GPU
        if not out.ok:
            r = BenchmarkResult(run_id=run_id, suite="nccl", name=coll, status=Status.FAIL, tier=tier,
                                reason=f"nccl-tests exited rc={out.returncode} timed_out={out.timed_out}",
                                raw_log=(out.stdout + out.stderr)[-20000:], provenance=collect_provenance(),
                                commands=[CommandRecord(argv=argv, returncode=out.returncode,
                                                        duration_s=out.duration_s, timed_out=out.timed_out,
                                                        env_overrides=run_env)])
        else:
            r = result_from_text(out.stdout, coll, tier, debug_log=out.stdout + "\n" + out.stderr, argv=argv,
                                 run_id=run_id)
            r.commands[0].returncode = out.returncode
            r.commands[0].duration_s = out.duration_s
            r.commands[0].env_overrides = run_env
        results.append(r)
    return results


def _skipped(run_id: str, coll: str, reason: str, argv: list[str]) -> BenchmarkResult:
    return BenchmarkResult(run_id=run_id, suite="nccl", name=coll, status=Status.SKIPPED,
                           tier=EvidenceTier.CPU, reason=reason,
                           commands=[CommandRecord(argv=argv)], provenance=collect_provenance())
