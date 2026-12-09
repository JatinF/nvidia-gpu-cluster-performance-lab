"""Cluster inventory discovery (Module 1).

``discover_live`` runs the native read-only tools that exist on this host.
``discover_from_dir`` parses the same tool outputs captured as files, which is
how fixtures, air-gapped customer captures and CI all use identical parsers.

Every source records whether it was collected, so a missing tool shows up as
``not_available`` rather than silently empty data.
"""

from __future__ import annotations

import json
import platform
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .. import execution
from ..models import EvidenceTier
from ..provenance import collect as collect_provenance
from . import cpu, gpu, network, numa, pcie, storage


@dataclass(frozen=True)
class Source:
    key: str
    argv: list[str]
    filename: str
    parser: Callable[[str], Any]


SOURCES: list[Source] = [
    Source("gpu_list", ["nvidia-smi", "-L"], "nvidia-smi-L.txt", gpu.parse_list),
    Source("gpu_query", gpu.QUERY_ARGV, "nvidia-smi-query.csv", gpu.parse_query_csv),
    Source("gpu_detail", ["nvidia-smi", "-q"], "nvidia-smi-q.txt", gpu.parse_query_full),
    Source("topology", ["nvidia-smi", "topo", "-m"], "nvidia-smi-topo-m.txt", gpu.parse_topo_matrix),
    Source("nvlink", ["nvidia-smi", "nvlink", "-s"], "nvidia-smi-nvlink-s.txt", gpu.parse_nvlink_status),
    Source("cpu", ["lscpu"], "lscpu.txt", cpu.parse_lscpu),
    Source("numa", ["numactl", "--hardware"], "numactl-hardware.txt", numa.parse_numactl_hardware),
    Source("pcie", ["lspci", "-vv"], "lspci-vv.txt", pcie.parse_lspci_vv),
    Source("rdma_links", ["rdma", "link", "show"], "rdma-link.txt", network.parse_rdma_link),
    Source("ibv_devinfo", ["ibv_devinfo"], "ibv_devinfo.txt", network.parse_ibv_devinfo),
    Source("ibstat", ["ibstat"], "ibstat.txt", network.parse_ibstat),
    Source("storage", storage.LSBLK_ARGV, "lsblk.json", storage.parse_lsblk_json),
]


def _parse(source: Source, text: str) -> tuple[str, Any]:
    try:
        return "collected", source.parser(text)
    except Exception as exc:  # noqa: BLE001 - parse failure must be recorded, not hidden
        return f"parse_error: {exc}", None


def normalize(raw: dict[str, Any], status: dict[str, str]) -> dict[str, Any]:
    """Build the normalized inventory document from parsed sources."""
    gpus: list[dict[str, Any]] = []
    query = {r.get("index"): r for r in (raw.get("gpu_query") or [])}
    detail = {(d.get("uuid") or ""): d for d in ((raw.get("gpu_detail") or {}).get("gpus") or [])}
    topo = raw.get("topology") or {}
    for g in raw.get("gpu_list") or []:
        q = query.get(g["index"], {})
        d = detail.get(g["uuid"], {})
        name = f"GPU{g['index']}"
        aff = topo.get("affinity", {}).get(name, {})
        nic, conn = gpu.nearest_nic(topo, name) if topo else (None, None)
        numa_id = aff.get("numa_affinity")
        gpus.append(
            {
                "index": g["index"],
                "name": g["name"],
                "uuid": g["uuid"],
                "memory_total_mib": q.get("memory.total"),
                "utilization_pct": q.get("utilization.gpu"),
                "temperature_c": q.get("temperature.gpu"),
                "power_w": q.get("power.draw"),
                "pci_bus_id": q.get("pci.bus_id"),
                "pcie_gen": d.get("pcie_gen_current"),
                "pcie_gen_max": d.get("pcie_gen_max"),
                "pcie_width": d.get("pcie_width_current"),
                "pcie_width_max": d.get("pcie_width_max"),
                "cpu_affinity": aff.get("cpu_affinity"),
                "numa_node": int(numa_id) if numa_id and numa_id.isdigit() else None,
                "nearest_nic": topo.get("nic_legend", {}).get(nic, nic) if nic else None,
                "nearest_nic_connection": conn,
                "nvlink": (raw.get("nvlink") or {}).get(g["index"]),
                "mig": g.get("mig", []),
            }
        )
    rdma = network.summarize_rdma(raw.get("ibstat") or {})
    detail_root = raw.get("gpu_detail") or {}
    cpu_info = raw.get("cpu") or {}
    if cpu_info:
        cpu_info = {k: v for k, v in cpu_info.items() if k != "raw"}
    return {
        "schema_version": 1,
        "gpus": gpus,
        "gpu_count": len(gpus),
        "cpu": cpu_info,
        "numa": raw.get("numa"),
        "topology": topo,
        "pcie_degraded": pcie.degraded_links(raw.get("pcie") or []),
        "rdma_ports": rdma,
        "rdma_links": raw.get("rdma_links") or [],
        "ibv_devices": raw.get("ibv_devinfo") or {},
        "storage": raw.get("storage") or [],
        "software": {
            "driver_version": detail_root.get("driver_version"),
            "cuda_version": detail_root.get("cuda_version"),
            **(raw.get("versions") or {}),
        },
        "sources": status,
    }


def discover_from_dir(path: Path | str, tier: EvidenceTier = EvidenceTier.SYNTHETIC) -> dict[str, Any]:
    base = Path(path)
    raw: dict[str, Any] = {}
    status: dict[str, str] = {}
    for src in SOURCES:
        f = base / src.filename
        if not f.exists():
            status[src.key] = "not_captured"
            continue
        status[src.key], raw[src.key] = _parse(src, f.read_text(encoding="utf-8"))
    vfile = base / "versions.json"
    if vfile.exists():
        raw["versions"] = json.loads(vfile.read_text(encoding="utf-8"))
    inv = normalize(raw, status)
    meta = {}
    mfile = base / "meta.json"
    if mfile.exists():
        meta = json.loads(mfile.read_text(encoding="utf-8"))
    inv["host"] = meta.get("hostname", base.name)
    inv["evidence_tier"] = meta.get("evidence_tier", tier.value)
    inv["capture_source"] = str(base.as_posix())
    return inv


def discover_live(timeout: float = 30.0, capture_dir: Path | None = None) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    status: dict[str, str] = {}
    for src in SOURCES:
        res = execution.run(src.argv, timeout=timeout)
        if not res.available:
            status[src.key] = "not_available"
            continue
        if not res.ok:
            status[src.key] = f"error rc={res.returncode}{' timeout' if res.timed_out else ''}"
            continue
        if capture_dir:
            capture_dir.mkdir(parents=True, exist_ok=True)
            (capture_dir / src.filename).write_text(res.stdout, encoding="utf-8")
        status[src.key], raw[src.key] = _parse(src, res.stdout)
    raw["versions"] = software_versions()
    inv = normalize(raw, status)
    prov = collect_provenance()
    inv["host"] = prov.hostname
    gpu_count = inv["gpu_count"]
    nodes = 1
    inv["evidence_tier"] = (
        EvidenceTier.CPU.value if gpu_count == 0 else
        EvidenceTier.SINGLE_GPU.value if gpu_count == 1 else EvidenceTier.MULTI_GPU.value
    )
    inv["node_count"] = nodes
    inv["provenance"] = prov.model_dump()
    inv["capture_source"] = "live"
    return inv


def software_versions() -> dict[str, str]:
    versions: dict[str, str] = {"os": platform.platform(), "kernel": platform.release()}
    try:
        import torch  # type: ignore

        versions["torch"] = torch.__version__
        cuda = getattr(torch.version, "cuda", None)
        if cuda:
            versions["torch_cuda"] = cuda
        if hasattr(torch.cuda, "nccl") and torch.cuda.is_available():
            v = torch.cuda.nccl.version()
            versions["nccl"] = ".".join(map(str, v)) if isinstance(v, tuple) else str(v)
    except Exception:  # noqa: BLE001
        pass
    res = execution.run(["nvidia-ctk", "--version"], timeout=5)
    if res.ok:
        m = re.search(r"version\s+(\S+)", res.stdout)
        versions["nvidia_container_toolkit"] = m.group(1) if m else res.stdout.strip()[:40]
    return versions


def topology_graph(inv: dict[str, Any]) -> dict[str, Any]:
    """GPU-GPU, GPU-NIC and GPU-CPU(NUMA) graph for the dashboard topology view."""
    topo = inv.get("topology") or {}
    legend = topo.get("nic_legend", {})
    nodes, edges = [], []
    seen_numa = set()
    for dev in topo.get("devices", []):
        kind = "gpu" if dev.startswith("GPU") else "nic"
        nodes.append({"id": dev, "kind": kind, "label": legend.get(dev, dev)})
    for g in inv.get("gpus", []):
        if g.get("numa_node") is not None:
            nid = f"NUMA{g['numa_node']}"
            if nid not in seen_numa:
                nodes.append({"id": nid, "kind": "numa", "label": f"CPU / NUMA {g['numa_node']}"})
                seen_numa.add(nid)
            edges.append({"source": f"GPU{g['index']}", "target": nid, "type": "AFFINITY"})
    matrix = topo.get("matrix", {})
    devs = topo.get("devices", [])
    for i, a in enumerate(devs):
        for b in devs[i + 1:]:
            cell = matrix.get(a, {}).get(b)
            if not cell or cell == "X":
                continue
            if a.startswith("NIC") and b.startswith("NIC"):
                continue
            edges.append({"source": a, "target": b, "type": gpu.topo_class(cell), "label": cell})
    return {"nodes": nodes, "edges": edges}
