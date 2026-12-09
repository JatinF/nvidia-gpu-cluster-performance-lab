"""PCIe discovery: ``lspci -vv`` link status parser and degradation checks."""

from __future__ import annotations

import re
from typing import Any

# PCIe generation from transfer rate (GT/s).
GT_TO_GEN = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5, 64.0: 6}

_DEV = re.compile(r"^([0-9a-fA-F]{2,4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.\d|[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.\d)\s+(.+)$")
_LNK = re.compile(r"(LnkCap|LnkSta):.*?Speed\s+([\d.]+)GT/s[^,]*,\s*Width\s+x(\d+)")


def parse_lspci_vv(text: str) -> list[dict[str, Any]]:
    """Return devices with capability vs. current link speed/width."""
    devices: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in text.splitlines():
        m = _DEV.match(line)
        if m:
            cur = {"bdf": m.group(1), "description": m.group(2)}
            devices.append(cur)
            continue
        if cur is None:
            continue
        lm = _LNK.search(line)
        if lm:
            prefix = "cap" if lm.group(1) == "LnkCap" else "sta"
            speed = float(lm.group(2))
            cur[f"{prefix}_speed_gts"] = speed
            cur[f"{prefix}_gen"] = GT_TO_GEN.get(speed)
            cur[f"{prefix}_width"] = int(lm.group(3))
        if "(downgraded)" in line:
            cur["downgraded_flag"] = True
    return devices


def is_gpu_or_nic(dev: dict[str, Any]) -> str | None:
    d = dev.get("description", "")
    if "NVIDIA" in d and ("3D controller" in d or "VGA" in d):
        return "gpu"
    if "Mellanox" in d or "ConnectX" in d or "BlueField" in d or "Infiniband" in d.title():
        return "nic"
    return None


def degraded_links(devices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Devices whose negotiated link is below capability (gen or width)."""
    out = []
    for d in devices:
        if "sta_width" not in d or "cap_width" not in d:
            continue
        reasons = []
        if d["sta_width"] < d["cap_width"]:
            reasons.append(f"width x{d['sta_width']} < capable x{d['cap_width']}")
        if (d.get("sta_gen") or 0) < (d.get("cap_gen") or 0):
            reasons.append(f"Gen{d.get('sta_gen')} < capable Gen{d.get('cap_gen')}")
        if reasons:
            out.append({**d, "kind": is_gpu_or_nic(d), "reasons": reasons})
    return out


def pcie_bandwidth_gbs(gen: int | None, width: int | None) -> float | None:
    """Approximate unidirectional PCIe payload bandwidth in GB/s (after encoding)."""
    if not gen or not width:
        return None
    per_lane = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.563}.get(gen)
    return round(per_lane * width, 2) if per_lane else None
