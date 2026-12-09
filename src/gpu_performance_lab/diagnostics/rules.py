"""Deterministic diagnostic rules (Module 10).

Each rule inspects an ``EvidenceBundle`` and returns a ``Finding`` or ``None``.
Confidence is derived from the number of *independent* corroborating signals:
1 -> low, 2 -> medium, 3+ -> high. A rule never fires on configuration alone;
it needs observed evidence (log line, counter, measurement).
"""

from __future__ import annotations

from typing import Any, Callable

from ..models import Confidence, Finding, Severity
from ..telemetry.dcgm import HARDWARE_XIDS, XID_GUIDE
from . import remediation
from .correlator import EvidenceBundle

Rule = Callable[[EvidenceBundle], "Finding | None"]
RULES: list[tuple[str, Rule]] = []

SEVERITY_WEIGHT = {Severity.INFO: 0, Severity.LOW: 1, Severity.MEDIUM: 2, Severity.HIGH: 3, Severity.CRITICAL: 4}


def rule(name: str) -> Callable[[Rule], Rule]:
    def deco(fn: Rule) -> Rule:
        RULES.append((name, fn))
        return fn
    return deco


def confidence_from(signals: int) -> Confidence:
    return Confidence.HIGH if signals >= 3 else Confidence.MEDIUM if signals == 2 else Confidence.LOW


def make(b: EvidenceBundle, incident_id: str, name: str, cause: str, severity: Severity, symptom: str,
         root_cause_text: str, evidence: list[str], alternatives: list[str], component: str) -> Finding:
    validate, remediate = remediation.for_cause(cause)
    conf = confidence_from(len(evidence))
    return Finding(
        incident_id=incident_id, rule=name, evidence_type=b.tier, severity=severity, symptom=symptom,
        candidate_root_cause=root_cause_text, confidence=conf, evidence=evidence,
        alternative_explanations=alternatives, recommended_validation=validate, remediation=remediate,
        automatic_remediation=False, component=component,
        score=SEVERITY_WEIGHT[severity] * 10 + {"low": 1, "medium": 2, "high": 3}[conf.value],
    )


def _bw_regression(b: EvidenceBundle) -> float | None:
    if b.nccl and b.nccl_baseline and b.nccl_baseline.get("large_msg_busbw_gbs"):
        base = b.nccl_baseline["large_msg_busbw_gbs"]
        return round((base - b.nccl["large_msg_busbw_gbs"]) / base * 100, 1)
    return None


def _expected_busbw(b: EvidenceBundle) -> float | None:
    if not b.nccl:
        return None
    key = "expected_inter_node_busbw_gbs" if b.nccl.get("inter_node") else "expected_intra_node_busbw_gbs"
    return b.expected.get(key)


def _active_rdma_ports(b: EvidenceBundle) -> list[dict[str, Any]]:
    return [p for p in b.inventory.get("rdma_ports", []) if p.get("healthy")]


# --- Network / transport -------------------------------------------------------------------

@rule("rdma_transport_fallback")
def rdma_fallback(b: EvidenceBundle) -> Finding | None:
    log = b.nccl_log
    if not log or not log.get("socket_fallback"):
        return None
    ev = [f"NCCL log shows inter-node transport {log['inter_node_transport']} (NET/Socket)"]
    if log.get("ib_disabled_by_env"):
        ev.append("NCCL_IB_DISABLE=1 set by environment (from NCCL INFO log)")
    ports = _active_rdma_ports(b)
    if ports:
        ev.append(f"{len(ports)} RDMA port(s) Active/LinkUp in inventory ({', '.join(p['device'] for p in ports[:4])})"
                  " - RDMA was available but unused")
    reg = _bw_regression(b)
    if reg is not None and reg > 10:
        ev.append(f"all_reduce large-message busbw {reg}% below baseline")
    if b.dcgm and (b.dcgm["cluster"].get("util_mean_pct") or 100) < 60:
        ev.append(f"mean GPU utilization {b.dcgm['cluster']['util_mean_pct']}% (collectives stalling compute)")
    alts = ["No RDMA fabric on this cluster (TCP is then expected, not a fault)",
            "RDMA device not exposed to the container (missing device plugin / IPC_LOCK)",
            "NCCL_IB_HCA filter excludes all available HCAs"]
    return make(b, "GPU-NET-001", "rdma_transport_fallback", "rdma_transport_fallback", Severity.HIGH,
                "NCCL bandwidth regression with socket transport", "RDMA transport fallback to TCP sockets", ev, alts,
                "network")


@rule("gpudirect_rdma_disabled")
def gdr_disabled(b: EvidenceBundle) -> Finding | None:
    log = b.nccl_log
    # Require channel-level evidence of NET/IB use; "Using network IB" alone is
    # printed even for single-node jobs that never touch the network.
    if not log or log.get("gpudirect_rdma") or not log.get("transport_counts", {}).get("IB"):
        return None
    ev = ["NCCL selected NET/IB without GDRDMA (staging through host memory)"]
    close = [g for g in b.inventory.get("gpus", []) if g.get("nearest_nic_connection") in ("PIX", "PXB")]
    if close:
        ev.append(f"{len(close)} GPU(s) share a PCIe switch with a NIC (PIX/PXB) - GDR would be eligible")
    if any("GPU Direct RDMA Disabled" in w or "peermem" in w.lower() for w in log.get("warnings", [])):
        ev.append("NCCL warning mentions GPU Direct RDMA disabled / peer memory")
    reg = _bw_regression(b)
    if reg is not None and reg > 5:
        ev.append(f"busbw {reg}% below baseline")
    if len(ev) < 2:
        return None
    return make(b, "GPU-NET-006", "gpudirect_rdma_disabled", "gpudirect_rdma_disabled", Severity.MEDIUM,
                "Inter-node traffic not using GPUDirect RDMA", "GPUDirect RDMA unavailable (peer-memory module "
                "or NCCL_NET_GDR_LEVEL)", ev, ["GPU and NIC on different root complexes (GDR intentionally off)"],
                "network")


@rule("gpu_nic_numa_mismatch")
def numa_mismatch(b: EvidenceBundle) -> Finding | None:
    gpus = b.inventory.get("gpus", [])
    bad = [g for g in gpus if g.get("nearest_nic_connection") in ("SYS",)]
    if not bad:
        return None
    ev = [f"GPU{g['index']} nearest NIC {g.get('nearest_nic')} connects via SYS (crosses CPU sockets)" for g in bad[:4]]
    ev = ["; ".join(ev)]
    numas = {g.get("numa_node") for g in gpus if g.get("numa_node") is not None}
    if len(numas) > 1:
        ev.append(f"GPUs span {len(numas)} NUMA nodes; affected GPUs: {', '.join('GPU'+str(g['index']) for g in bad)}")
    exp = _expected_busbw(b)
    if exp and b.nccl and b.nccl["large_msg_busbw_gbs"] < exp * 0.8:
        ev.append(f"busbw {b.nccl['large_msg_busbw_gbs']} GB/s < 80% of expected {exp} GB/s")
    return make(b, "GPU-TOPO-001", "gpu_nic_numa_mismatch", "gpu_nic_numa_mismatch", Severity.MEDIUM,
                "GPU traffic crosses the inter-socket link to reach its NIC",
                "Remote GPU-to-NIC placement (NUMA/PCIe affinity)", ev,
                ["Intentional design with fewer NICs than GPUs", "Topology detection mis-reported (check NCCL_TOPO_FILE)"],
                "topology")


@rule("pcie_link_degraded")
def pcie_degraded(b: EvidenceBundle) -> Finding | None:
    ev = []
    for d in b.inventory.get("pcie_degraded", []):
        ev.append(f"{d['bdf']} ({d.get('kind') or 'device'}): {', '.join(d['reasons'])} (lspci LnkSta vs LnkCap)")
    for g in b.inventory.get("gpus", []):
        if g.get("pcie_width") and g.get("pcie_width_max") and g["pcie_width"] < g["pcie_width_max"]:
            ev.append(f"GPU{g['index']} nvidia-smi link width x{g['pcie_width']} < max x{g['pcie_width_max']}")
    if not ev:
        return None
    if b.dcgm:
        low = [k for k, v in b.dcgm["gpus"].items() if (v.get("pcie_tx_avg_bps") or 1e18) < 1e9]
        if low:
            ev.append(f"low PCIe TX throughput on {', '.join(low[:3])}")
    return make(b, "GPU-PCIE-001", "pcie_link_degraded", "pcie_link_degraded", Severity.HIGH,
                "PCIe throughput degradation", "PCIe link trained below capability (width/generation)", ev,
                ["Idle power-saving downshift of PCIe generation (re-check under load)", "BIOS forced PCIe speed"],
                "pcie")


@rule("roce_congestion")
def roce_congestion(b: EvidenceBundle) -> Finding | None:
    f = b.fabric
    if not f or not (f.get("pfc_storm_suspected") or f.get("ecn_cnp_events", 0) > 10000):
        return None
    ev = [f"PFC pause rate {f['pause_rate_per_s']}/s over {f['interval_s']}s "
          f"(top: {', '.join(k for k, _ in f['top_pause_counters'])})"]
    if f.get("ecn_cnp_events"):
        ev.append(f"{f['ecn_cnp_events']} ECN/CNP events in interval")
    if f.get("drops"):
        ev.append(f"{f['drops']} drops/discards despite PFC (lossless violation)")
    if f.get("retransmits"):
        ev.append(f"{f['retransmits']} RDMA retransmission/out-of-sequence events")
    lat = _latency_increase(b)
    if lat and lat > 50:
        ev.append(f"small-message collective latency +{lat}% vs baseline")
    sev = Severity.HIGH if f.get("lossless_violation") or f.get("retransmits") else Severity.MEDIUM
    return make(b, "GPU-NET-004", "roce_congestion", "roce_congestion", sev, "High PFC pause counters",
                "RoCE congestion / flow-control misconfiguration", ev,
                ["Single slow receiver (host-side back-pressure) rather than fabric congestion",
                 "Incast from collective algorithm choice"], "network")


@rule("ib_link_degraded")
def ib_link(b: EvidenceBundle) -> Finding | None:
    ev = []
    expected = b.expected.get("nic_rate_gbps")
    for p in b.inventory.get("rdma_ports", []):
        if not p.get("healthy"):
            ev.append(f"{p['device']} port {p['port']} state={p.get('state')} phys={p.get('physical_state')}")
        elif expected and isinstance(p.get("rate_gbps"), int) and p["rate_gbps"] < expected:
            ev.append(f"{p['device']} port {p['port']} rate {p['rate_gbps']} Gb/s < expected {expected} Gb/s")
    for port, errs in b.ib_errors.items():
        if errs:
            ev.append(f"{port}: " + ", ".join(f"{k}={v}" for k, v in errs.items()))
    if not ev:
        return None
    reg = _bw_regression(b)
    if reg is not None and reg > 5:
        ev.append(f"busbw {reg}% below baseline")
    return make(b, "GPU-NET-005", "ib_link_degraded", "ib_link_degraded", Severity.HIGH,
                "Degraded InfiniBand link", "InfiniBand link down, down-trained or accumulating errors", ev,
                ["Port intentionally disabled", "Counters not cleared since an old incident (compare deltas)"],
                "network")


def _latency_increase(b: EvidenceBundle) -> float | None:
    if b.nccl and b.nccl_baseline and b.nccl_baseline.get("small_msg_latency_us") and b.nccl.get("small_msg_latency_us"):
        base = b.nccl_baseline["small_msg_latency_us"]
        return round((b.nccl["small_msg_latency_us"] - base) / base * 100, 1)
    return None


@rule("collective_latency")
def collective_latency(b: EvidenceBundle) -> Finding | None:
    inc = _latency_increase(b)
    if inc is None or inc < 50:
        return None
    ev = [f"small-message all_reduce latency {b.nccl['small_msg_latency_us']} us vs baseline "  # type: ignore[index]
          f"{b.nccl_baseline['small_msg_latency_us']} us (+{inc}%)"]  # type: ignore[index]
    if b.fabric and b.fabric.get("pause_frames"):
        ev.append(f"{b.fabric['pause_frames']} pause frames in interval")
    if b.nccl_log and b.nccl_log.get("socket_fallback"):
        ev.append("socket transport in NCCL log")
    return make(b, "GPU-NET-003", "collective_latency", "collective_latency", Severity.MEDIUM,
                "High collective latency", "Congestion, placement or transport issue on the latency path", ev,
                ["Different NCCL version/algorithm between runs", "Noisy neighbour job on shared links"], "network")


@rule("busbw_shortfall")
def busbw_shortfall(b: EvidenceBundle) -> Finding | None:
    if not b.nccl or not b.nccl.get("valid"):
        return None
    ev = []
    exp = _expected_busbw(b)
    frac = b.expected.get("min_busbw_fraction", 0.8)
    got = b.nccl["large_msg_busbw_gbs"]
    if exp and got < exp * frac:
        ev.append(f"large-message busbw {got} GB/s is {round(got / exp * 100, 1)}% of expected {exp} GB/s")
    reg = _bw_regression(b)
    if reg is not None and reg > 10:
        ev.append(f"busbw regression {reg}% vs baseline")
    if not ev:
        return None
    return make(b, "GPU-NET-002", "busbw_shortfall", "fabric_bandwidth_shortfall", Severity.MEDIUM,
                "Low NCCL bus bandwidth", "Network or topology bottleneck (see correlated findings)", ev,
                ["Expected value set too high for this topology", "Benchmark contention with other jobs"], "network")


# --- GPU utilization / health --------------------------------------------------------------

@rule("data_pipeline_bottleneck")
def data_pipeline(b: EvidenceBundle) -> Finding | None:
    t = b.training or {}
    wait = t.get("dataloader_wait_fraction")
    util = b.dcgm["cluster"].get("util_mean_pct") if b.dcgm else None
    idle = None
    if b.dcgm:
        idles = [g["idle_fraction"] for g in b.dcgm["gpus"].values() if g.get("idle_fraction") is not None]
        idle = round(sum(idles) / len(idles), 3) if idles else None
    if not ((wait is not None and wait > 0.2) and ((util is not None and util < 60) or (idle or 0) > 0.25)):
        return None
    ev = [f"DataLoader wait {round(wait * 100, 1)}% of step time"]
    if util is not None:
        ev.append(f"mean GPU utilization {util}%")
    if idle:
        ev.append(f"GPUs idle (<10% util) in {round(idle * 100, 1)}% of samples")
    if t.get("host_cpu_util_pct", 0) > 85:
        ev.append(f"host CPU utilization {t['host_cpu_util_pct']}%")
    if b.nccl_log and not b.nccl_log.get("socket_fallback"):
        ev.append("NCCL transport healthy - communication not the limiter")
    return make(b, "GPU-UTIL-001", "data_pipeline_bottleneck", "data_pipeline_bottleneck", Severity.MEDIUM,
                "High GPU idle time", "Input pipeline (data loading / CPU) bottleneck", ev,
                ["Synchronous checkpointing stalls", "Exposed communication (check comm fraction)"], "workload")


@rule("straggler")
def straggler(b: EvidenceBundle) -> Finding | None:
    ev = []
    slow_gpu = None
    if b.dcgm:
        utils = {k: v["util_avg_pct"] for k, v in b.dcgm["gpus"].items() if v.get("util_avg_pct") is not None}
        if len(utils) > 1 and (max(utils.values()) - min(utils.values())) > 20:
            # In synchronous training a slow GPU often shows *higher* util (busy) while others wait;
            # use SM clock to find the impaired device instead of util alone.
            clocks = {k: v["sm_clock_avg_mhz"] for k, v in b.dcgm["gpus"].items() if v.get("sm_clock_avg_mhz")}
            if clocks:
                slow_gpu = min(clocks, key=clocks.get)  # type: ignore[arg-type]
                ev.append(f"utilization spread {round(max(utils.values()) - min(utils.values()), 1)} pts; "
                          f"lowest SM clock on {slow_gpu} ({clocks[slow_gpu]} MHz vs max {max(clocks.values())})")
            else:
                ev.append(f"utilization spread {round(max(utils.values()) - min(utils.values()), 1)} pts")
    t = b.training or {}
    if t.get("straggler_ratio") and t["straggler_ratio"] > 1.15:
        ranks = t.get("per_rank_step_median_s") or []
        worst = ranks.index(max(ranks)) if ranks else None
        ev.append(f"slowest rank step time {t['straggler_ratio']}x fastest (rank {worst})")
    if slow_gpu and b.dcgm and b.dcgm["gpus"][slow_gpu].get("throttle_reasons"):
        ev.append(f"{slow_gpu} clocks-event reasons: {', '.join(b.dcgm['gpus'][slow_gpu]['throttle_reasons'])}")
    if not ev or (len(ev) == 1 and not t.get("straggler_ratio")):
        return None
    return make(b, "GPU-UTIL-002", "straggler", "straggler", Severity.MEDIUM, "Uneven GPU utilization",
                "Straggler GPU/node or workload imbalance", ev,
                ["Uneven sequence lengths across ranks", "Pipeline-parallel bubble"], "workload")


@rule("thermal_throttling")
def thermal(b: EvidenceBundle) -> Finding | None:
    if not b.dcgm:
        return None
    limit = b.expected.get("max_gpu_temp_c", 85)
    hot = {k: v for k, v in b.dcgm["gpus"].items()
           if (v.get("temp_max_c") or 0) >= limit or any("thermal" in r for r in v.get("throttle_reasons", []))}
    if not hot:
        return None
    ev = []
    for k, v in list(hot.items())[:4]:
        ev.append(f"{k}: max {v.get('temp_max_c')} C, reasons={','.join(v.get('throttle_reasons') or ['none'])}")
    ev = ["; ".join(ev)]
    clocks = [v["sm_clock_avg_mhz"] for v in b.dcgm["gpus"].values() if v.get("sm_clock_avg_mhz")]
    hot_clocks = [v["sm_clock_avg_mhz"] for v in hot.values() if v.get("sm_clock_avg_mhz")]
    if clocks and hot_clocks and min(hot_clocks) < 0.9 * max(clocks):
        ev.append(f"SM clock on hot GPUs {min(hot_clocks)} MHz vs {max(clocks)} MHz on others")
    if any("hw_thermal_slowdown" in v.get("throttle_reasons", []) or "sw_thermal_slowdown" in
           v.get("throttle_reasons", []) for v in hot.values()):
        ev.append("clocks-event mask reports thermal slowdown")
    return make(b, "GPU-THERM-001", "thermal_throttling", "thermal_throttling", Severity.HIGH,
                "High temperature and reduced clocks", "Thermal throttling", ev,
                ["Power capping (check sw_power_cap)", "Sensor fault on a single GPU"], "gpu")


@rule("xid_errors")
def xid(b: EvidenceBundle) -> Finding | None:
    if not b.dcgm:
        return None
    events = {k: v["xid_events"] for k, v in b.dcgm["gpus"].items() if v.get("xid_events")}
    if not events:
        return None
    codes = sorted({c for cs in events.values() for c in cs})
    hw = [c for c in codes if c in HARDWARE_XIDS]
    ev = [f"XID {c} on {', '.join(k for k, cs in events.items() if c in cs)}: {XID_GUIDE.get(c, 'see NVIDIA XID catalog')}"
          for c in codes]
    if any((v.get("ecc_dbe_new") or 0) > 0 for v in b.dcgm["gpus"].values()):
        ev.append("new uncorrectable ECC errors in the same window")
    cause = "gpu_hardware_fault" if hw else "application_fault"
    return make(b, "GPU-HW-001", "xid_errors", cause, Severity.CRITICAL if hw else Severity.MEDIUM, "XID errors",
                "GPU / driver hardware fault" if hw else "Application-level GPU fault", ev,
                ["Driver bug (check driver release notes)", "Application memory error surfacing as XID"], "gpu")


@rule("ecc_uncorrectable")
def ecc(b: EvidenceBundle) -> Finding | None:
    if not b.dcgm:
        return None
    bad = {k: v for k, v in b.dcgm["gpus"].items()
           if (v.get("ecc_dbe_new") or 0) > 0 or (v.get("row_remap_failure") or 0) > 0}
    if not bad:
        return None
    ev = [f"{k}: +{v.get('ecc_dbe_new') or 0} uncorrectable ECC during run, row_remap_failure={v.get('row_remap_failure')}"
          for k, v in bad.items()]
    return make(b, "GPU-HW-002", "ecc_uncorrectable", "gpu_hardware_fault", Severity.CRITICAL,
                "Uncorrectable ECC errors", "GPU memory hardware fault", ev,
                ["Counter includes pre-existing errors (compare to pre-run snapshot)"], "gpu")


@rule("nvlink_degraded")
def nvlink(b: EvidenceBundle) -> Finding | None:
    gpus = b.inventory.get("gpus", [])
    stats = [(g["index"], g.get("nvlink") or {}) for g in gpus if g.get("nvlink")]
    if not stats:
        return None
    max_active = max(s.get("active", 0) for _, s in stats)
    bad = [(i, s) for i, s in stats if s.get("active", 0) < max_active]
    if not bad or max_active == 0:
        return None
    ev = [", ".join(f"GPU{i}: {s.get('active')}/{max_active} links active" for i, s in bad)]
    if b.nccl_log and b.nccl_log["transport_counts"].get("SHM"):
        ev.append("NCCL used SHM paths between local GPUs (expected P2P over NVLink)")
    if b.nccl and not b.nccl.get("inter_node"):
        exp = _expected_busbw(b)
        if exp and b.nccl["large_msg_busbw_gbs"] < exp * 0.8:
            ev.append(f"intra-node busbw {b.nccl['large_msg_busbw_gbs']} GB/s < 80% of expected {exp}")
    return make(b, "GPU-NVL-001", "nvlink_degraded", "nvlink_degraded", Severity.HIGH, "NVLink links inactive",
                "NVLink / NVSwitch fabric degradation", ev,
                ["Fabric Manager not running", "Links disabled by MIG/partitioning"], "gpu")


@rule("memory_pressure")
def memory(b: EvidenceBundle) -> Finding | None:
    oom = int(b.events.get("oom_count", 0))
    inf = b.inference or {}
    kv = inf.get("kv_cache_util_max")
    ev = []
    if oom:
        ev.append(f"{oom} CUDA out-of-memory event(s) during run")
    if kv is not None and kv >= 0.95:
        ev.append(f"KV-cache utilization peaked at {round(kv * 100, 1)}%")
    if inf.get("preemptions"):
        ev.append(f"{inf['preemptions']} request preemptions (KV cache recompute/swap)")
    if b.dcgm:
        full = [k for k, v in b.dcgm["gpus"].items()
                if v.get("fb_used_mib") and v.get("fb_total_mib") and v["fb_used_mib"] / v["fb_total_mib"] > 0.97]
        if full:
            ev.append(f"framebuffer >97% used on {', '.join(full[:4])}")
    if not ev or (not oom and kv is None):
        return None
    return make(b, "GPU-MEM-001", "memory_pressure", "memory_pressure", Severity.HIGH if oom else Severity.MEDIUM,
                "Frequent GPU OOM / memory saturation", "Batch size, memory allocation or KV-cache sizing", ev,
                ["Memory leak across iterations", "Another process sharing the GPU"], "workload")


@rule("slow_checkpoint")
def checkpoint(b: EvidenceBundle) -> Finding | None:
    st = b.storage or {}
    ck = st.get("checkpoint") or {}
    min_bw = b.expected.get("min_checkpoint_write_mib_s")
    ev = []
    if ck.get("write_mib_s") and min_bw and ck["write_mib_s"] < min_bw:
        ev.append(f"checkpoint write {ck['write_mib_s']} MiB/s < required {min_bw} MiB/s")
    t = b.training or {}
    if t.get("checkpoint_fraction_of_step_time", 0) > 0.1:
        ev.append(f"checkpointing consumes {round(t['checkpoint_fraction_of_step_time'] * 100, 1)}% of training time")
    for j in (st.get("fio") or {}).get("jobs", []):
        r = j.get("read")
        if r and min_bw and r["bw_mib_s"] < min_bw:
            ev.append(f"fio direct read {r['bw_mib_s']} MiB/s, p99 clat {r['clat_p99_us']} us")
    if ck.get("integrity_pct") is not None and ck["integrity_pct"] < 100:
        ev.append(f"checkpoint integrity {ck['integrity_pct']}%")
    if not ev:
        return None
    return make(b, "GPU-STOR-001", "slow_checkpoint", "storage_bottleneck", Severity.MEDIUM, "Slow checkpoints",
                "Storage or serialization bottleneck", ev,
                ["Single-writer (rank 0) serialization rather than storage bandwidth"], "storage")


@rule("inference_saturation")
def inference(b: EvidenceBundle) -> Finding | None:
    cur, base = b.inference or {}, b.inference_baseline or {}
    if not cur or not base or not base.get("e2e_p95_ms"):
        return None
    reg = round((cur["e2e_p95_ms"] - base["e2e_p95_ms"]) / base["e2e_p95_ms"] * 100, 1)
    if reg <= 10:
        return None
    ev = [f"P95 end-to-end latency {cur['e2e_p95_ms']} ms vs baseline {base['e2e_p95_ms']} ms (+{reg}%)"]
    if cur.get("ttft_p95_ms") and base.get("ttft_p95_ms") and cur["ttft_p95_ms"] > 1.5 * base["ttft_p95_ms"]:
        ev.append(f"TTFT P95 {cur['ttft_p95_ms']} ms vs {base['ttft_p95_ms']} ms (queueing/prefill pressure)")
    if cur.get("kv_cache_util_max", 0) > 0.9:
        ev.append(f"KV-cache utilization {round(cur['kv_cache_util_max'] * 100, 1)}%")
    if cur.get("concurrency") and base.get("concurrency") and cur["concurrency"] > base["concurrency"]:
        ev.append(f"concurrency {cur['concurrency']} vs baseline {base['concurrency']}")
    return make(b, "GPU-INF-001", "inference_saturation", "inference_saturation", Severity.MEDIUM,
                "Inference P95 latency regression", "Serving engine saturated beyond the latency knee", ev,
                ["Model/engine version change", "GPU clock reduction (check thermal findings)"], "inference")
