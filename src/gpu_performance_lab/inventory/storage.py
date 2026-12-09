"""Storage discovery: ``lsblk -J`` parser."""

from __future__ import annotations

import json
from typing import Any

LSBLK_ARGV = ["lsblk", "-J", "-b", "-o", "NAME,TYPE,SIZE,ROTA,TRAN,MODEL,MOUNTPOINT,FSTYPE"]


def parse_lsblk_json(text: str) -> list[dict[str, Any]]:
    data = json.loads(text)
    out: list[dict[str, Any]] = []

    def walk(devs: list[dict[str, Any]], parent: str | None) -> None:
        for d in devs:
            rota = d.get("rota")
            out.append(
                {
                    "name": d.get("name"),
                    "type": d.get("type"),
                    "size_bytes": int(d["size"]) if str(d.get("size", "")).isdigit() else d.get("size"),
                    "rotational": rota in (True, "1", 1),
                    "transport": d.get("tran"),
                    "model": (d.get("model") or "").strip() or None,
                    "mountpoint": d.get("mountpoint"),
                    "fstype": d.get("fstype"),
                    "parent": parent,
                    "nvme": (d.get("tran") == "nvme") or str(d.get("name", "")).startswith("nvme"),
                }
            )
            walk(d.get("children", []) or [], d.get("name"))

    walk(data.get("blockdevices", []), None)
    return out
