"""Fabric telemetry: RoCE congestion counters, IB port errors, UFM / Spectrum-X adapters.

Counter names differ by driver and firmware. The classifier below matches the
common mlx5 names (``rx_prio3_pause``, ``rx_pause_ctrl_phy``,
``np_ecn_marked_roce_packets``, ``rx_discards_phy``, ``out_of_sequence``...);
unknown names are kept but not interpreted.
"""

from __future__ import annotations

import re
from typing import Any

import httpx

_PAUSE = re.compile(r"(rx|tx)_(prio\d+_)?pause(_ctrl_phy)?$|(rx|tx)_pause_ctrl_phy$|(rx|tx)_prio\d+_pause$")
_ECN = re.compile(r"ecn_marked|np_cnp_sent|rp_cnp_handled|cnp")
_DROP = re.compile(r"rx_discards_phy|rx_out_of_buffer|tx_discards_phy|rx_symbol_err_phy|rx_crc_errors_phy|"
                   r"rx_buffer_passed_thres_phy")
_RETX = re.compile(r"out_of_sequence|packet_seq_err|local_ack_timeout_err|duplicate_request|implied_nak_seq_err")


def classify_counters(stats: dict[str, int]) -> dict[str, dict[str, int]]:
    groups: dict[str, dict[str, int]] = {"pause": {}, "ecn": {}, "drops": {}, "retransmit": {}}
    for k, v in stats.items():
        if _PAUSE.search(k):
            groups["pause"][k] = v
        elif _ECN.search(k):
            groups["ecn"][k] = v
        elif _DROP.search(k):
            groups["drops"][k] = v
        elif _RETX.search(k):
            groups["retransmit"][k] = v
    return groups


def counter_deltas(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    """Per-counter increase. Counter resets (after < before) are reported as the new value."""
    out = {}
    for k, v in after.items():
        b = before.get(k, 0)
        out[k] = v - b if v >= b else v
    return out


def congestion_assessment(deltas: dict[str, int], interval_s: float, pause_warn_per_s: float = 1000.0
                          ) -> dict[str, Any]:
    groups = classify_counters(deltas)
    interval_s = max(interval_s, 1e-9)
    pause_total = sum(groups["pause"].values())
    ecn_total = sum(groups["ecn"].values())
    drops_total = sum(groups["drops"].values())
    retx_total = sum(groups["retransmit"].values())
    rate = pause_total / interval_s
    return {
        "interval_s": interval_s,
        "pause_frames": pause_total,
        "pause_rate_per_s": round(rate, 2),
        "ecn_cnp_events": ecn_total,
        "drops": drops_total,
        "retransmits": retx_total,
        "pfc_storm_suspected": rate >= pause_warn_per_s,
        "lossless_violation": drops_total > 0 and pause_total > 0,
        "top_pause_counters": sorted(groups["pause"].items(), key=lambda kv: -kv[1])[:3],
    }


def parse_gid_table(text: str) -> list[dict[str, Any]]:
    """Parse ``show_gids`` output: DEV PORT INDEX GID IPv4 VER DEV."""
    out = []
    for line in text.splitlines():
        toks = line.split()
        if len(toks) >= 6 and toks[2].isdigit() and ":" in toks[3]:
            ver = next((t for t in toks if t in ("v1", "v2")), None)
            ipv4 = next((t for t in toks[4:] if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", t)), None)
            out.append({"device": toks[0], "port": int(toks[1]), "index": int(toks[2]), "gid": toks[3],
                        "ipv4": ipv4, "roce_version": ver, "netdev": toks[-1]})
    return out


def recommended_roce_gid(gids: list[dict[str, Any]], device: str) -> int | None:
    """Lowest-index RoCE v2 GID with an IPv4 address - the usual NCCL_IB_GID_INDEX choice."""
    cands = [g for g in gids if g["device"] == device and g["roce_version"] == "v2" and g["ipv4"]]
    return min((g["index"] for g in cands), default=None)


def parse_ib_port_counters(text: str) -> dict[str, int]:
    """Parse ``perfquery`` style ``Name:.....value`` output."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"^\s*(\w+):\.*\s*(\d+)\s*$", line)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


IB_ERROR_COUNTERS = ("SymbolErrorCounter", "LinkErrorRecoveryCounter", "LinkDownedCounter", "PortRcvErrors",
                     "PortRcvRemotePhysicalErrors", "PortXmitDiscards", "LocalLinkIntegrityErrors",
                     "ExcessiveBufferOverrunErrors")


def ib_port_errors(counters: dict[str, int]) -> dict[str, int]:
    return {k: v for k, v in counters.items() if k in IB_ERROR_COUNTERS and v > 0}


class UFMAdapter:
    """Read-only NVIDIA UFM REST adapter (optional integration profile, UNVERIFIED).

    Only GET requests are issued. Endpoint paths follow the public UFM REST API
    documentation and must be validated against the deployed UFM version.
    """

    verified = False

    def __init__(self, base_url: str, token: str | None = None, verify_tls: bool = True, timeout: float = 10.0,
                 transport: httpx.BaseTransport | None = None):
        headers = {"Authorization": f"Basic {token}"} if token else {}
        self._client = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, verify=verify_tls,
                                    timeout=timeout, transport=transport)

    def _get(self, path: str) -> Any:
        r = self._client.get(path)
        r.raise_for_status()
        return r.json()

    def ports(self) -> Any:
        return self._get("/ufmRest/resources/ports")

    def alarms(self) -> Any:
        return self._get("/ufmRest/app/alarms")

    def unhealthy_ports(self) -> list[dict[str, Any]]:
        ports = self.ports() or []
        return [p for p in ports if str(p.get("logical_state", "")).lower() != "active"
                or str(p.get("physical_state", "")).lower() not in ("linkup", "link up")]


class SpectrumXTelemetry:
    """Placeholder adapter boundary for Spectrum-X telemetry (UNVERIFIED, not implemented against hardware).

    Accepts already-exported counter dictionaries (e.g. from a switch telemetry
    pipeline) so the congestion rules can consume them without vendor access.
    """

    verified = False

    @staticmethod
    def from_counters(port_counters: dict[str, dict[str, int]]) -> dict[str, dict[str, Any]]:
        return {port: {"groups": classify_counters(c)} for port, c in port_counters.items()}
