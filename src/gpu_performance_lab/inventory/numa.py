"""NUMA discovery: ``numactl --hardware`` parser and GPU/NIC locality checks."""

from __future__ import annotations

import re
from typing import Any


def parse_numactl_hardware(text: str) -> dict[str, Any]:
    nodes: dict[int, dict[str, Any]] = {}
    distances: dict[int, dict[int, int]] = {}
    dist_header: list[int] | None = None
    for line in text.splitlines():
        s = line.strip()
        m = re.match(r"^node (\d+) cpus:\s*(.*)$", s)
        if m:
            nodes.setdefault(int(m.group(1)), {})["cpus"] = [int(x) for x in m.group(2).split()]
            continue
        m = re.match(r"^node (\d+) size:\s*(\d+)\s*MB", s)
        if m:
            nodes.setdefault(int(m.group(1)), {})["size_mb"] = int(m.group(2))
            continue
        m = re.match(r"^node (\d+) free:\s*(\d+)\s*MB", s)
        if m:
            nodes.setdefault(int(m.group(1)), {})["free_mb"] = int(m.group(2))
            continue
        if s.startswith("node") and "distances" not in s and re.fullmatch(r"node(\s+\d+)+", s):
            dist_header = [int(x) for x in s.split()[1:]]
            continue
        m = re.match(r"^(\d+):\s+([\d\s]+)$", s)
        if m and dist_header is not None:
            distances[int(m.group(1))] = dict(zip(dist_header, (int(x) for x in m.group(2).split())))
    available = re.search(r"available:\s*(\d+)\s*nodes", text)
    return {
        "available_nodes": int(available.group(1)) if available else len(nodes),
        "nodes": nodes,
        "distances": distances,
    }


def gpu_nic_numa_mismatches(topo: dict[str, Any], gpu_numa: dict[str, int | None],
                            nic_numa: dict[str, int | None]) -> list[dict[str, Any]]:
    """GPU/NIC pairs that NCCL is likely to use but sit on different NUMA nodes.

    For each GPU, the NIC with the best ``topo -m`` class is the one NCCL prefers.
    A mismatch means traffic crosses the inter-socket link.
    """
    from .gpu import nearest_nic

    out = []
    legend = topo.get("nic_legend", {})
    for gpu in topo.get("devices", []):
        if not gpu.startswith("GPU"):
            continue
        nic, cell = nearest_nic(topo, gpu)
        if nic is None:
            continue
        nic_name = legend.get(nic, nic)
        g, n = gpu_numa.get(gpu), nic_numa.get(nic_name)
        if cell == "SYS" or (g is not None and n is not None and g != n):
            out.append({"gpu": gpu, "nic": nic_name, "connection": cell, "gpu_numa": g, "nic_numa": n})
    return out
