"""Network / RDMA discovery parsers: ibstat, ibv_devinfo, rdma link, ethtool."""

from __future__ import annotations

import re
from typing import Any


def parse_ibstat(text: str) -> dict[str, dict[str, Any]]:
    cas: dict[str, dict[str, Any]] = {}
    ca: dict[str, Any] | None = None
    port: dict[str, Any] | None = None
    for line in text.splitlines():
        s = line.strip()
        m = re.match(r"^CA '([^']+)'", s)
        if m:
            ca = {"ports": {}}
            cas[m.group(1)] = ca
            port = None
            continue
        if ca is None:
            continue
        m = re.match(r"^Port (\d+):$", s)
        if m:
            port = {}
            ca["ports"][int(m.group(1))] = port
            continue
        if ":" in s:
            k, _, v = s.partition(":")
            k, v = k.strip(), v.strip()
            target = port if port is not None else ca
            key = k.lower().replace(" ", "_")
            if key == "rate":
                try:
                    target[key] = int(v)
                except ValueError:
                    target[key] = v
            else:
                target[key] = v
    return cas


def parse_ibv_devinfo(text: str) -> dict[str, dict[str, Any]]:
    devs: dict[str, dict[str, Any]] = {}
    dev: dict[str, Any] | None = None
    port: dict[str, Any] | None = None
    for line in text.splitlines():
        s = line.strip()
        m = re.match(r"^hca_id:\s*(\S+)", s)
        if m:
            dev = {"ports": {}}
            devs[m.group(1)] = dev
            port = None
            continue
        if dev is None or ":" not in s:
            continue
        k, _, v = s.partition(":")
        k, v = k.strip(), v.strip()
        if k == "port":
            port = {}
            dev["ports"][int(v)] = port
            continue
        target = port if port is not None else dev
        target[k] = re.sub(r"\s*\(\d+\)$", "", v)
    return devs


def parse_rdma_link(text: str) -> list[dict[str, Any]]:
    """Parse ``rdma link show``."""
    out = []
    for line in text.splitlines():
        m = re.match(r"^link\s+(\S+)/(\d+)\s+(.*)$", line.strip())
        if not m:
            continue
        rec: dict[str, Any] = {"device": m.group(1), "port": int(m.group(2))}
        toks = m.group(3).split()
        for i in range(0, len(toks) - 1, 2):
            rec[toks[i]] = toks[i + 1]
        out.append(rec)
    return out


def parse_ethtool_stats(text: str) -> dict[str, int]:
    """Parse ``ethtool -S <if>`` into counter -> value."""
    stats: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line or line.strip().endswith("statistics:"):
            continue
        k, _, v = line.partition(":")
        try:
            stats[k.strip()] = int(v.strip())
        except ValueError:
            continue
    return stats


def parse_ethtool_info(text: str) -> dict[str, Any]:
    """Parse ``ethtool <if>`` link settings (speed, duplex, link detected)."""
    out: dict[str, Any] = {}
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("Speed:"):
            m = re.search(r"(\d+)Mb/s", s)
            out["speed_mbps"] = int(m.group(1)) if m else None
        elif s.startswith("Duplex:"):
            out["duplex"] = s.split(":", 1)[1].strip()
        elif s.startswith("Link detected:"):
            out["link_detected"] = s.split(":", 1)[1].strip() == "yes"
    return out


def parse_ethtool_driver(text: str) -> dict[str, str]:
    """Parse ``ethtool -i <if>`` (driver, firmware-version, bus-info)."""
    out = {}
    for line in text.splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            out[k.strip()] = v.strip()
    return out


def summarize_rdma(ibstat: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten ibstat into per-port records with health flags."""
    out = []
    for ca, info in ibstat.items():
        for pnum, p in info.get("ports", {}).items():
            out.append(
                {
                    "device": ca,
                    "port": pnum,
                    "firmware": info.get("firmware_version"),
                    "ca_type": info.get("ca_type"),
                    "state": p.get("state"),
                    "physical_state": p.get("physical_state"),
                    "rate_gbps": p.get("rate"),
                    "link_layer": p.get("link_layer"),
                    "healthy": p.get("state") == "Active" and p.get("physical_state") == "LinkUp",
                }
            )
    return out
