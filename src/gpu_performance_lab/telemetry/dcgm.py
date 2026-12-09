"""DCGM telemetry processing (Module 8).

Consumes DCGM Exporter scrapes (Prometheus text format) - live or captured - and
reduces them to per-GPU health and efficiency signals used by the diagnostics
and qualification engines.
"""

from __future__ import annotations

from statistics import mean, pstdev
from typing import Any

from . import prometheus

# Field names as exposed by dcgm-exporter's default counters CSV.
FIELDS = {
    "util": "DCGM_FI_DEV_GPU_UTIL",
    "temp": "DCGM_FI_DEV_GPU_TEMP",
    "mem_temp": "DCGM_FI_DEV_MEMORY_TEMP",
    "power": "DCGM_FI_DEV_POWER_USAGE",
    "fb_used": "DCGM_FI_DEV_FB_USED",
    "fb_free": "DCGM_FI_DEV_FB_FREE",
    "sm_clock": "DCGM_FI_DEV_SM_CLOCK",
    "xid": "DCGM_FI_DEV_XID_ERRORS",
    "ecc_dbe": "DCGM_FI_DEV_ECC_DBE_VOL_TOTAL",
    "ecc_sbe": "DCGM_FI_DEV_ECC_SBE_VOL_TOTAL",
    "sm_active": "DCGM_FI_PROF_SM_ACTIVE",
    "tensor_active": "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE",
    "dram_active": "DCGM_FI_PROF_DRAM_ACTIVE",
    "pcie_tx": "DCGM_FI_PROF_PCIE_TX_BYTES",
    "pcie_rx": "DCGM_FI_PROF_PCIE_RX_BYTES",
    "nvlink_tx": "DCGM_FI_PROF_NVLINK_TX_BYTES",
    "nvlink_rx": "DCGM_FI_PROF_NVLINK_RX_BYTES",
    "throttle": "DCGM_FI_DEV_CLOCK_THROTTLE_REASONS",
    "clocks_event": "DCGM_FI_DEV_CLOCKS_EVENT_REASONS",
    "row_remap_fail": "DCGM_FI_DEV_ROW_REMAP_FAILURE",
}

# Bit flags of the clocks-event (throttle) reason mask (nvml.h).
THROTTLE_BITS = {
    0x1: "gpu_idle",
    0x2: "applications_clocks_setting",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown",
    0x100: "display_clock_setting",
}


def decode_throttle(mask: int) -> list[str]:
    return [name for bit, name in THROTTLE_BITS.items() if mask & bit]


def load_scrapes(texts: list[str]) -> list[list[dict[str, Any]]]:
    return [prometheus.parse_text(t) for t in texts]


def per_gpu_series(scrapes: list[list[dict[str, Any]]]) -> dict[str, dict[str, list[float]]]:
    """gpu -> field -> list of values across scrapes."""
    rev = {v: k for k, v in FIELDS.items()}
    out: dict[str, dict[str, list[float]]] = {}
    for samples in scrapes:
        for s in samples:
            key = rev.get(s["name"])
            if key is None:
                continue
            gpu = s["labels"].get("gpu", "?")
            host = s["labels"].get("Hostname")
            gid = f"{host}/{gpu}" if host else gpu
            out.setdefault(gid, {}).setdefault(key, []).append(s["value"])
    return out


def summarize(scrapes: list[list[dict[str, Any]]]) -> dict[str, Any]:
    series = per_gpu_series(scrapes)
    gpus: dict[str, dict[str, Any]] = {}
    for gid, fields in series.items():
        def avg(k: str, fields: dict[str, list[float]] = fields) -> float | None:
            v = fields.get(k)
            return round(mean(v), 2) if v else None

        def mx(k: str, fields: dict[str, list[float]] = fields) -> float | None:
            v = fields.get(k)
            return max(v) if v else None

        def growth(k: str, fields: dict[str, list[float]] = fields) -> float | None:
            v = fields.get(k)
            return (v[-1] - v[0]) if v and len(v) > 1 else (0.0 if v else None)

        reasons: set[str] = set()
        for k in ("throttle", "clocks_event"):
            for m in fields.get(k, []):
                reasons.update(decode_throttle(int(m)))
        util = fields.get("util", [])
        fb_used, fb_free = avg("fb_used"), avg("fb_free")
        gpus[gid] = {
            "util_avg_pct": avg("util"),
            "idle_fraction": round(sum(1 for u in util if u < 10) / len(util), 3) if util else None,
            "temp_max_c": mx("temp"),
            "power_avg_w": avg("power"),
            "sm_clock_avg_mhz": avg("sm_clock"),
            "sm_active_avg": avg("sm_active"),
            "tensor_active_avg": avg("tensor_active"),
            "fb_used_mib": fb_used,
            "fb_total_mib": (fb_used + fb_free) if fb_used is not None and fb_free is not None else None,
            "xid_last": mx("xid"),
            "xid_events": sorted({int(x) for x in fields.get("xid", []) if x}),
            "ecc_dbe_new": growth("ecc_dbe"),
            "ecc_sbe_new": growth("ecc_sbe"),
            "pcie_tx_avg_bps": avg("pcie_tx"),
            "nvlink_tx_avg_bps": avg("nvlink_tx"),
            "throttle_reasons": sorted(reasons),
            "row_remap_failure": mx("row_remap_fail"),
        }
    utils = [g["util_avg_pct"] for g in gpus.values() if g["util_avg_pct"] is not None]
    cluster = {
        "gpus": len(gpus),
        "util_mean_pct": round(mean(utils), 2) if utils else None,
        "util_spread_pct": round(max(utils) - min(utils), 2) if utils else None,
        "util_cv_pct": round(pstdev(utils) / mean(utils) * 100, 2) if utils and mean(utils) else None,
        "scrapes": len(scrapes),
    }
    return {"cluster": cluster, "gpus": gpus}


XID_GUIDE: dict[int, str] = {
    13: "Graphics engine exception - often an application fault (illegal address/instruction)",
    31: "GPU memory page fault - usually application or driver bug",
    43: "GPU stopped processing - application-level fault, process was killed",
    45: "Preemptive cleanup after another fault - look for the preceding XID",
    48: "Double-bit ECC error - hardware memory error",
    61: "Internal micro-controller breakpoint/warning",
    62: "Internal micro-controller halt",
    63: "ECC page retirement or row remapping recorded",
    64: "ECC page retirement or row remapping failure",
    74: "NVLink error - check NVLink/NVSwitch connectivity",
    79: "GPU has fallen off the bus - PCIe/power/thermal/hardware",
    92: "High single-bit ECC error rate",
    94: "Contained ECC error - application impacted, GPU continues",
    95: "Uncontained ECC error - GPU reset required",
    119: "GSP RPC timeout",
    120: "GSP error",
}

HARDWARE_XIDS = {48, 63, 64, 74, 79, 92, 94, 95, 119, 120}
