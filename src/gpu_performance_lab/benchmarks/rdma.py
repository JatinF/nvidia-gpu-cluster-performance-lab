"""RDMA perftest benchmarking and controlled A/B experiments (Module 3).

Parses ``ib_write_bw`` / ``ib_read_bw`` / ``ib_send_bw`` and ``*_lat`` output,
builds server/client argv, and evaluates A/B experiments such as RDMA vs TCP
(``NCCL_IB_DISABLE=1``) or local vs remote GPU-to-NIC placement.
"""

from __future__ import annotations

import re
from typing import Any

PERFTEST_TOOLS = ("ib_write_bw", "ib_read_bw", "ib_send_bw", "ib_write_lat", "ib_read_lat")


def build_perftest(tool: str, device: str, server: str | None = None, size: int = 65536,
                   iters: int = 5000, gid_index: int | None = None, use_cuda: int | None = None,
                   report_gbits: bool = True, port: int = 18515) -> list[str]:
    """Build a perftest argv. ``server=None`` builds the listening side."""
    if tool not in PERFTEST_TOOLS:
        raise ValueError(f"unsupported perftest tool: {tool}")
    argv = [tool, "-d", device, "-s", str(size), "-n", str(iters), "-p", str(port), "-F"]
    if tool.endswith("_bw") and report_gbits:
        argv.append("--report_gbits")
    if gid_index is not None:  # RoCE requires an explicit GID index (RoCE v2 usually 3)
        argv += ["-x", str(gid_index)]
    if use_cuda is not None:  # GPUDirect RDMA path (perftest built with CUDA)
        argv.append(f"--use_cuda={use_cuda}")
    if server:
        argv.append(server)
    return argv


def _split_header(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"\s{2,}|\t+", line.strip().lstrip("#").strip()) if c.strip()]


def parse_perftest(text: str) -> dict[str, Any]:
    meta: dict[str, str] = {}
    header: list[str] | None = None
    rows: list[dict[str, float]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or set(s) <= {"-"}:
            continue
        if s.startswith("#bytes"):
            header = ["bytes" if h == "bytes" or h == "#bytes" else h for h in _split_header(s)]
            header[0] = "bytes"
            continue
        if header and s[0].isdigit():
            vals = s.split()
            if len(vals) >= len(header):
                row = {}
                for h, v in zip(header, vals):
                    try:
                        row[h] = float(v)
                    except ValueError:
                        pass
                rows.append(row)
            continue
        # perftest separates key/value pairs on one line with tabs; keys are space-padded.
        for part in re.split(r"\t+", s):
            if ":" in part:
                k, _, v = part.partition(":")
                if k.strip() and v.strip():
                    meta[k.strip()] = v.strip()
    kind = "bandwidth" if header and any("BW" in h for h in header) else "latency" if header else "unknown"
    result: dict[str, Any] = {"kind": kind, "meta": meta, "rows": rows}
    if rows and kind == "bandwidth":
        unit_gbit = any("Gb/sec" in h for h in header or [])
        avg_key = next(h for h in header if "average" in h)  # type: ignore[union-attr]
        peak_key = next((h for h in header if "peak" in h), avg_key)  # type: ignore[union-attr]
        last = rows[-1]
        avg = last[avg_key]
        result.update(
            bw_avg_gbps=round(avg if unit_gbit else avg * 8 / 1000, 3),
            bw_peak_gbps=round(last[peak_key] if unit_gbit else last[peak_key] * 8 / 1000, 3),
            msg_bytes=int(last["bytes"]),
            link_type=meta.get("Link type"),
        )
    elif rows and kind == "latency":
        last = rows[-1]
        result.update(
            lat_typical_us=last.get("t_typical[usec]"),
            lat_avg_us=last.get("t_avg[usec]"),
            lat_p99_us=last.get("99% percentile[usec]"),
            msg_bytes=int(last["bytes"]),
            link_type=meta.get("Link type"),
        )
    return result


def line_rate_efficiency(bw_gbps: float, link_rate_gbps: float) -> float:
    """Measured bandwidth as a fraction of the negotiated port rate."""
    return round(bw_gbps / link_rate_gbps, 4) if link_rate_gbps else 0.0


def ab_experiment(name: str, a_label: str, a_value: float, b_label: str, b_value: float,
                  higher_is_better: bool = True, min_effect_pct: float = 5.0,
                  a_samples: list[float] | None = None, b_samples: list[float] | None = None) -> dict[str, Any]:
    """Evaluate a controlled A/B comparison.

    The verdict is only "significant" when the effect exceeds ``min_effect_pct`` and,
    if repeated samples are given, the ranges do not overlap. This is a simple
    deterministic rule, not a statistical test; reports state it as such.
    """
    if a_value == 0:
        delta_pct = 0.0
    else:
        delta_pct = (b_value - a_value) / a_value * 100
    better = b_label if (delta_pct > 0) == higher_is_better else a_label
    overlap = None
    if a_samples and b_samples:
        overlap = not (max(a_samples) < min(b_samples) or max(b_samples) < min(a_samples))
    significant = abs(delta_pct) >= min_effect_pct and overlap is not True
    return {
        "experiment": name,
        "a": {"label": a_label, "value": a_value, "samples": a_samples},
        "b": {"label": b_label, "value": b_value, "samples": b_samples},
        "delta_pct": round(delta_pct, 2),
        "better": better if significant else None,
        "significant": significant,
        "ranges_overlap": overlap,
        "rule": f"|delta| >= {min_effect_pct}% and non-overlapping sample ranges",
    }


def rdma_vs_tcp_plan(collective: str = "all_reduce") -> list[dict[str, Any]]:
    """The two arms of the RDMA-vs-TCP experiment. Transport must be verified from logs."""
    return [
        {"arm": "A_default", "env": {"NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,NET"},
         "expect_transport": ["IB", "IB_GDRDMA"], "collective": collective},
        {"arm": "B_tcp", "env": {"NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,NET", "NCCL_IB_DISABLE": "1"},
         "expect_transport": ["SOCKET"], "collective": collective},
    ]


def verify_arm_transport(arm: dict[str, Any], log_analysis: dict[str, Any]) -> dict[str, Any]:
    actual = log_analysis.get("inter_node_transport")
    return {"arm": arm["arm"], "expected": arm["expect_transport"], "actual": actual,
            "verified": actual in arm["expect_transport"]}
