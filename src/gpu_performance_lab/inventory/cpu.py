"""CPU discovery: ``lscpu`` parser and CPU-list helpers."""

from __future__ import annotations

from typing import Any


def parse_lscpu(text: str) -> dict[str, Any]:
    raw: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        raw[k.strip()] = v.strip()

    def _int(key: str) -> int | None:
        try:
            return int(raw[key])
        except (KeyError, ValueError):
            return None

    sockets = _int("Socket(s)")
    cores_per_socket = _int("Core(s) per socket")
    threads_per_core = _int("Thread(s) per core")
    numa_nodes = _int("NUMA node(s)")
    numa_cpus = {k.split()[1]: v for k, v in raw.items() if k.startswith("NUMA node") and "CPU(s)" in k}
    return {
        "architecture": raw.get("Architecture"),
        "model_name": raw.get("Model name"),
        "cpus": _int("CPU(s)"),
        "sockets": sockets,
        "cores_per_socket": cores_per_socket,
        "threads_per_core": threads_per_core,
        "physical_cores": (sockets or 0) * (cores_per_socket or 0) or None,
        "numa_nodes": numa_nodes,
        "numa_cpus": numa_cpus,
        "raw": raw,
    }


def expand_cpulist(spec: str) -> list[int]:
    """Expand ``0-3,8,10-11`` into a list of CPU ids. Tolerates ``N/A``."""
    cpus: list[int] = []
    spec = spec.strip()
    if not spec or spec.upper() == "N/A":
        return cpus
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            cpus.extend(range(int(a), int(b) + 1))
        else:
            cpus.append(int(part))
    return cpus
