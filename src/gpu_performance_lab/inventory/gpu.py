"""GPU discovery parsers for nvidia-smi output.

Every parser takes raw tool text and returns plain data, so the same code runs
against live output and against committed fixtures.
"""

from __future__ import annotations

import csv
import io
import re
from typing import Any

QUERY_FIELDS = [
    "index", "uuid", "name", "memory.total", "memory.used", "utilization.gpu", "temperature.gpu",
    "power.draw", "power.limit", "pci.bus_id", "driver_version", "clocks.sm", "clocks.max.sm",
]

QUERY_ARGV = [
    "nvidia-smi",
    f"--query-gpu={','.join(QUERY_FIELDS)}",
    "--format=csv,noheader,nounits",
]

_L_RE = re.compile(r"^GPU\s+(\d+):\s+(.+?)\s+\(UUID:\s+(\S+?)\)")
_MIG_RE = re.compile(r"^\s+MIG\s+(\S+)\s+Device\s+(\d+):\s+\(UUID:\s+(\S+?)\)")


def parse_list(text: str) -> list[dict[str, Any]]:
    """Parse ``nvidia-smi -L``. MIG devices are attached to their parent GPU."""
    gpus: list[dict[str, Any]] = []
    for line in text.splitlines():
        m = _L_RE.match(line.strip())
        if m:
            gpus.append({"index": int(m.group(1)), "name": m.group(2), "uuid": m.group(3), "mig": []})
            continue
        mm = _MIG_RE.match(line)
        if mm and gpus:
            gpus[-1]["mig"].append({"profile": mm.group(1), "device": int(mm.group(2)), "uuid": mm.group(3)})
    return gpus


def _num(v: str) -> float | int | None:
    v = v.strip()
    if v in ("", "[N/A]", "N/A", "[Not Supported]", "[Unknown Error]"):
        return None
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return None


def parse_query_csv(text: str, fields: list[str] = QUERY_FIELDS) -> list[dict[str, Any]]:
    """Parse ``nvidia-smi --query-gpu=... --format=csv,noheader,nounits``."""
    rows = []
    for rec in csv.reader(io.StringIO(text.strip())):
        if not rec or len(rec) != len(fields):
            continue
        row: dict[str, Any] = {}
        for k, v in zip(fields, rec):
            v = v.strip()
            if k in ("uuid", "name", "pci.bus_id", "driver_version"):
                row[k] = v
            else:
                row[k] = _num(v)
        rows.append(row)
    return rows


def parse_indented(text: str) -> dict[str, Any]:
    """Parse nvidia-smi -q style ``Key : Value`` text into a nested dict.

    Section headers (lines without a colon-separated value) open a nested dict
    keyed by their text; nesting follows indentation.
    """
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw in text.splitlines():
        if not raw.strip() or raw.strip().startswith("="):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        line = raw.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if " : " in line or line.endswith(" :"):
            key, _, val = line.partition(":")
            key, val = key.strip(), val.strip()
            if key in parent and isinstance(parent[key], dict) and val == "":
                stack.append((indent, parent[key]))
            elif val == "":
                parent[key] = {}
                stack.append((indent, parent[key]))
            else:
                parent[key] = val
        else:
            node: dict[str, Any] = {}
            parent[line] = node
            stack.append((indent, node))
    return root


def parse_query_full(text: str) -> dict[str, Any]:
    """Extract the fields we use from ``nvidia-smi -q``."""
    tree = parse_indented(text)
    result: dict[str, Any] = {
        "driver_version": tree.get("Driver Version"),
        "cuda_version": tree.get("CUDA Version"),
        "gpus": [],
    }
    for key, node in tree.items():
        if not (key.startswith("GPU ") and isinstance(node, dict)):
            continue
        pci = node.get("PCI", {}) if isinstance(node.get("PCI"), dict) else {}
        link = pci.get("GPU Link Info", {}) if isinstance(pci, dict) else {}
        gen = link.get("PCIe Generation", {}) if isinstance(link, dict) else {}
        width = link.get("Link Width", {}) if isinstance(link, dict) else {}
        ecc = node.get("ECC Errors", {})
        vol = ecc.get("Volatile", {}) if isinstance(ecc, dict) else {}
        agg = ecc.get("Aggregate", {}) if isinstance(ecc, dict) else {}
        throttle = node.get("Clocks Event Reasons") or node.get("Clocks Throttle Reasons") or {}
        active_throttle = [k for k, v in throttle.items() if isinstance(v, str) and v == "Active"] if isinstance(
            throttle, dict) else []

        def _w(v: Any) -> int | None:
            return _num(str(v).rstrip("x")) if v is not None else None  # type: ignore[return-value]

        def _ecc(section: dict[str, Any], kind: str) -> int | None:
            # Hopper+ reports "DRAM Uncorrectable"; older parts "Double Bit" / "Total".
            for k in (f"DRAM {kind}", f"SRAM {kind}"):
                if k in section:
                    return _num(str(section[k]))  # type: ignore[return-value]
            dbl = section.get("Double Bit") if kind == "Uncorrectable" else section.get("Single Bit")
            if isinstance(dbl, dict):
                return _num(str(dbl.get("Total", "")))  # type: ignore[return-value]
            return None

        result["gpus"].append(
            {
                "bus_id": key[4:].strip(),
                "name": node.get("Product Name"),
                "uuid": node.get("GPU UUID"),
                "pcie_gen_current": _num(str(gen.get("Current", ""))),
                "pcie_gen_max": _num(str(gen.get("Max", ""))),
                "pcie_width_current": _w(width.get("Current")),
                "pcie_width_max": _w(width.get("Max")),
                "ecc_volatile_uncorrectable": _ecc(vol, "Uncorrectable") if isinstance(vol, dict) else None,
                "ecc_aggregate_uncorrectable": _ecc(agg, "Uncorrectable") if isinstance(agg, dict) else None,
                "active_clock_event_reasons": active_throttle,
                "mig_mode": (node.get("MIG Mode") or {}).get("Current") if isinstance(node.get("MIG Mode"), dict)
                else None,
            }
        )
    return result


# ``nvidia-smi topo -m`` connection types, ordered best to worst.
TOPO_RANK = {"X": 0, "NV": 1, "PIX": 2, "PXB": 3, "PHB": 4, "NODE": 5, "SYS": 6}
TOPO_MEANING = {
    "X": "self",
    "NV": "NVLink",
    "PIX": "single PCIe bridge",
    "PXB": "multiple PCIe bridges, no host bridge",
    "PHB": "PCIe host bridge (same CPU)",
    "NODE": "across PCIe host bridges within a NUMA node",
    "SYS": "across the SMP interconnect between NUMA nodes (QPI/UPI/xGMI)",
}


def topo_class(cell: str) -> str:
    cell = cell.strip()
    if cell.startswith("NV"):
        return "NV"
    return cell


def parse_topo_matrix(text: str) -> dict[str, Any]:
    """Parse ``nvidia-smi topo -m``.

    Returns devices, the connection matrix, per-GPU CPU/NUMA affinity and the
    NIC legend (``NIC0 -> mlx5_0``).
    """
    lines = [ln.rstrip() for ln in text.splitlines()]
    header_idx = next((i for i, ln in enumerate(lines) if re.match(r"^\s+GPU0\b", ln)), None)
    if header_idx is None:
        return {"devices": [], "matrix": {}, "affinity": {}, "nic_legend": {}}
    header_line = lines[header_idx]
    cols = [c.strip() for c in re.split(r"\t+|\s{2,}", header_line.strip()) if c.strip()]
    devices = [c for c in cols if re.match(r"^(GPU|NIC|mlx|CX)\w*$", c) and "Affinity" not in c]
    matrix: dict[str, dict[str, str]] = {}
    affinity: dict[str, dict[str, str]] = {}
    for ln in lines[header_idx + 1:]:
        if not ln.strip() or ln.strip().startswith("Legend"):
            break
        parts = [p.strip() for p in re.split(r"\t+", ln.strip())]
        if len(parts) < 2:
            parts = ln.split()
        name = parts[0]
        if name not in devices:
            continue
        values = parts[1:]
        matrix[name] = {devices[i]: values[i] for i in range(min(len(devices), len(values)))}
        extra = values[len(devices):]
        aff: dict[str, str] = {}
        if len(extra) >= 1:
            aff["cpu_affinity"] = extra[0]
        if len(extra) >= 2:
            aff["numa_affinity"] = extra[1]
        if len(extra) >= 3:
            aff["gpu_numa_id"] = extra[2]
        if aff:
            affinity[name] = aff
    legend: dict[str, str] = {}
    for ln in lines:
        m = re.match(r"^\s*(NIC\d+):\s*(\S+)", ln)
        if m:
            legend[m.group(1)] = m.group(2)
    return {"devices": devices, "matrix": matrix, "affinity": affinity, "nic_legend": legend}


def nearest_nic(topo: dict[str, Any], gpu: str) -> tuple[str | None, str | None]:
    """Return (nic, connection) with the best PCIe/NVLink class for a GPU."""
    row = topo.get("matrix", {}).get(gpu, {})
    best: tuple[int, str | None, str | None] = (99, None, None)
    for dev, cell in row.items():
        if not dev.startswith(("NIC", "mlx")):
            continue
        rank = TOPO_RANK.get(topo_class(cell), 50)
        if rank < best[0]:
            best = (rank, dev, cell)
    return best[1], best[2]


_NVL_GPU = re.compile(r"^GPU\s+(\d+):")
_NVL_LINK = re.compile(r"^\s*Link\s+(\d+):\s*(.+)$")


def parse_nvlink_status(text: str) -> dict[int, dict[str, Any]]:
    """Parse ``nvidia-smi nvlink -s``: per-GPU active/inactive link counts and speeds."""
    out: dict[int, dict[str, Any]] = {}
    cur: int | None = None
    for line in text.splitlines():
        m = _NVL_GPU.match(line.strip())
        if m:
            cur = int(m.group(1))
            out[cur] = {"links": {}, "active": 0, "inactive": 0}
            continue
        lm = _NVL_LINK.match(line)
        if lm and cur is not None:
            idx, val = int(lm.group(1)), lm.group(2).strip()
            if "inactive" in val.lower():
                out[cur]["links"][idx] = None
                out[cur]["inactive"] += 1
            else:
                speed = re.search(r"([\d.]+)\s*GB/s", val)
                out[cur]["links"][idx] = float(speed.group(1)) if speed else None
                out[cur]["active"] += 1
    return out
