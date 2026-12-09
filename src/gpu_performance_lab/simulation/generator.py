"""Deterministic synthetic fixture generator.

Produces *raw tool output* (nvidia-smi, nccl-tests, NCCL INFO logs, DCGM
exporter scrapes, ethtool, perfquery, ibstat, lspci...) for a fictional
2-node x 8-GPU cluster, then applies scenario mutations. Every artifact is
labelled ``synthetic_fixture``. Numbers are plausible planning values chosen
to exercise the parsers and rules - they are NOT measurements of any GPU.

Same seed -> byte-identical output (tests assert this).
"""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..benchmarks.nccl import busbw_factor

SYNTHETIC_BANNER = "SYNTHETIC FIXTURE - not a hardware measurement"


@dataclass
class ClusterParams:
    hosts: list[str] = field(default_factory=lambda: ["sim-node01", "sim-node02"])
    gpus_per_node: int = 8
    gpu_model: str = "NVIDIA H100 80GB HBM3"
    memory_mib: int = 81559
    nics: int = 8
    nic_rate: int = 400
    link_layer: str = "InfiniBand"
    nic_on_sys: set[int] = field(default_factory=set)         # GPU indices whose nearest NIC is across sockets
    pcie_degraded_gpu: dict[int, int] = field(default_factory=dict)  # gpu -> trained width
    nvlinks_per_gpu: int = 18
    nvlink_inactive: dict[int, int] = field(default_factory=dict)    # gpu -> inactive link count
    ib_port_state: dict[int, tuple[str, str, int]] = field(default_factory=dict)  # nic -> (state, phys, rate)
    # NCCL
    single_node: bool = False
    busbw_peak: float = 362.0
    latency_us: float = 32.0
    transport: str = "IB_GDRDMA"          # IB_GDRDMA | IB | SOCKET
    nccl_env: dict[str, str] = field(default_factory=dict)
    nccl_wrong: int = 0
    nccl_warnings: list[str] = field(default_factory=list)
    intra_transport: str = "P2P/CUMEM"    # or SHM/direct/direct
    # DCGM
    util: list[float] = field(default_factory=lambda: [93.0] * 8)
    temp: list[float] = field(default_factory=lambda: [64.0] * 8)
    sm_clock: list[float] = field(default_factory=lambda: [1980.0] * 8)
    throttle: dict[int, int] = field(default_factory=dict)
    xid: dict[int, int] = field(default_factory=dict)
    ecc_dbe_growth: dict[int, int] = field(default_factory=dict)
    fb_used_frac: float = 0.72
    idle_samples: dict[int, int] = field(default_factory=dict)  # gpu -> number of scrapes at ~0% util
    # Fabric counters (delta over the interval)
    pause_delta: int = 120
    ecn_delta: int = 40
    drops_delta: int = 0
    retx_delta: int = 0
    ib_errors: dict[str, dict[str, int]] = field(default_factory=dict)
    # Workload results
    training: dict[str, Any] = field(default_factory=dict)
    training_baseline: dict[str, Any] = field(default_factory=dict)
    inference: dict[str, Any] = field(default_factory=dict)
    inference_baseline: dict[str, Any] = field(default_factory=dict)
    checkpoint: dict[str, Any] | None = None
    fio_read_mib_s: float | None = None
    events: dict[str, Any] = field(default_factory=dict)
    expected_extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------
# Inventory generators

def uuid_for(host: str, i: int, rng: random.Random) -> str:
    h = f"{rng.getrandbits(32):08x}-{rng.getrandbits(16):04x}-{rng.getrandbits(16):04x}-{rng.getrandbits(16):04x}-" \
        f"{rng.getrandbits(48):012x}"
    return f"GPU-{h}"


BUS_IDS = ["18", "2A", "3A", "5D", "9A", "AB", "BA", "DB"]


def gen_smi_list(p: ClusterParams, uuids: list[str]) -> str:
    return "\n".join(f"GPU {i}: {p.gpu_model} (UUID: {u})" for i, u in enumerate(uuids)) + "\n"


def gen_smi_query(p: ClusterParams, uuids: list[str]) -> str:
    rows = []
    for i, u in enumerate(uuids):
        used = int(p.memory_mib * p.fb_used_frac)
        rows.append(f"{i}, {u}, {p.gpu_model}, {p.memory_mib}, {used}, {int(p.util[i])}, {int(p.temp[i])}, "
                    f"{560.12 if p.util[i] > 50 else 120.4:.2f}, 700.00, 00000000:{BUS_IDS[i]}:00.0, 550.90.07, "
                    f"{int(p.sm_clock[i])}, 1980")
    return "\n".join(rows) + "\n"


def gen_smi_q(p: ClusterParams, uuids: list[str]) -> str:
    out = ["", "==============NVSMI LOG==============", "",
           "Timestamp                                 : Mon Dec  7 10:00:00 2026",
           "Driver Version                            : 550.90.07",
           "CUDA Version                              : 12.4", "",
           f"Attached GPUs                             : {len(uuids)}"]
    for i, u in enumerate(uuids):
        width = p.pcie_degraded_gpu.get(i, 16)
        out += [
            f"GPU 00000000:{BUS_IDS[i]}:00.0",
            f"    Product Name                          : {p.gpu_model}",
            f"    GPU UUID                              : {u}",
            "    MIG Mode",
            "        Current                           : Disabled",
            "        Pending                           : Disabled",
            "    PCI",
            f"        Bus                               : 0x{BUS_IDS[i]}",
            "        GPU Link Info",
            "            PCIe Generation",
            "                Max                       : 5",
            "                Current                   : 5",
            "            Link Width",
            "                Max                       : 16x",
            f"                Current                   : {width}x",
            "    Clocks Event Reasons",
            "        Idle                              : Not Active",
            "        SW Power Cap                      : " + ("Active" if p.throttle.get(i, 0) & 0x4 else "Not Active"),
            "        HW Slowdown                       : Not Active",
            "        SW Thermal Slowdown               : " + ("Active" if p.throttle.get(i, 0) & 0x20 else "Not Active"),
            "        HW Thermal Slowdown               : " + ("Active" if p.throttle.get(i, 0) & 0x40 else "Not Active"),
            "    ECC Errors",
            "        Volatile",
            "            SRAM Correctable              : 0",
            "            SRAM Uncorrectable            : 0",
            "            DRAM Correctable              : 0",
            f"            DRAM Uncorrectable            : {p.ecc_dbe_growth.get(i, 0)}",
            "        Aggregate",
            "            SRAM Correctable              : 0",
            "            SRAM Uncorrectable            : 0",
            "            DRAM Correctable              : 2",
            f"            DRAM Uncorrectable            : {p.ecc_dbe_growth.get(i, 0)}",
        ]
    return "\n".join(out) + "\n"


def gen_topo(p: ClusterParams) -> str:
    n, m = p.gpus_per_node, p.nics
    devs = [f"GPU{i}" for i in range(n)] + [f"NIC{j}" for j in range(m)]
    half = n // 2
    cpu_aff = ["0-55,112-167", "56-111,168-223"]

    def numa(i: int) -> int:
        return 0 if i < half else 1

    def nic_numa(j: int) -> int:
        # With fewer NICs than GPUs (mismatch scenario) all NICs sit on socket 0.
        return 0 if (m < n or j < m // 2) else 1

    def cell(a: str, b: str) -> str:
        if a == b:
            return "X"
        ga, gb = a.startswith("GPU"), b.startswith("GPU")
        ia, ib = int(a[3:]), int(b[3:])
        if ga and gb:
            return f"NV{p.nvlinks_per_gpu - max(p.nvlink_inactive.get(ia, 0), p.nvlink_inactive.get(ib, 0))}"
        if not ga and not gb:
            return "PIX" if ia // 2 == ib // 2 and ia != ib else ("NODE" if nic_numa(ia) == nic_numa(ib) else "SYS")
        g, nic = (ia, ib) if ga else (ib, ia)
        if g in p.nic_on_sys:
            return "SYS"
        if m >= n and nic == g:
            return "PIX"
        if m >= n and nic // 2 == g // 2:
            return "PXB"
        return "NODE" if numa(g) == nic_numa(nic) else "SYS"

    header = "\t" + "\t".join(devs) + "\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID"
    lines = [header]
    for a in devs:
        row = [a] + [cell(a, b) for b in devs]
        if a.startswith("GPU"):
            i = int(a[3:])
            row += [cpu_aff[numa(i)], str(numa(i)), "N/A"]
        lines.append("\t".join(row))
    lines += ["", "Legend:", "", "  X    = Self",
              "  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)",
              "  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node",
              "  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)",
              "  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)",
              "  PIX  = Connection traversing at most a single PCIe bridge",
              "  NV#  = Connection traversing a bonded set of # NVLinks", "", "NIC Legend:", ""]
    lines += [f"  NIC{j}: mlx5_{j}" for j in range(m)]
    return "\n".join(lines) + "\n"


def gen_nvlink(p: ClusterParams, uuids: list[str]) -> str:
    out = []
    for i, u in enumerate(uuids):
        out.append(f"GPU {i}: {p.gpu_model} (UUID: {u})")
        inactive = p.nvlink_inactive.get(i, 0)
        for link in range(p.nvlinks_per_gpu):
            out.append(f"\t Link {link}: <inactive>" if link >= p.nvlinks_per_gpu - inactive else f"\t Link {link}: 26.562 GB/s")
    return "\n".join(out) + "\n"


def gen_lscpu() -> str:
    return ("Architecture:                       x86_64\nCPU op-mode(s):                     32-bit, 64-bit\n"
            "CPU(s):                             224\nThread(s) per core:                2\n"
            "Core(s) per socket:                 56\nSocket(s):                          2\n"
            "Model name:                         Intel(R) Xeon(R) Platinum 8480C\nNUMA node(s):                       2\n"
            "NUMA node0 CPU(s):                  0-55,112-167\nNUMA node1 CPU(s):                  56-111,168-223\n")


def gen_numactl() -> str:
    c0 = " ".join(map(str, list(range(0, 56)) + list(range(112, 168))))
    c1 = " ".join(map(str, list(range(56, 112)) + list(range(168, 224))))
    return (f"available: 2 nodes (0-1)\nnode 0 cpus: {c0}\nnode 0 size: 1031891 MB\nnode 0 free: 998213 MB\n"
            f"node 1 cpus: {c1}\nnode 1 size: 1032149 MB\nnode 1 free: 1001772 MB\nnode distances:\n"
            "node   0   1 \n  0:  10  21 \n  1:  21  10 \n")


def gen_lspci(p: ClusterParams) -> str:
    out = []
    for i in range(p.gpus_per_node):
        w = p.pcie_degraded_gpu.get(i, 16)
        out += [f"{BUS_IDS[i].lower()}:00.0 3D controller: NVIDIA Corporation GH100 [H100 SXM5 80GB] (rev a1)",
                "\tLnkCap:\tPort #0, Speed 32GT/s, Width x16, ASPM not supported",
                f"\tLnkSta:\tSpeed 32GT/s, Width x{w}{' (downgraded)' if w < 16 else ''}", ""]
    for j in range(p.nics):
        out += [f"{int(BUS_IDS[j % 8], 16) - 1:02x}:00.0 Infiniband controller: Mellanox Technologies MT2910 Family "
                "[ConnectX-7]",
                "\tLnkCap:\tPort #0, Speed 32GT/s, Width x16, ASPM not supported",
                "\tLnkSta:\tSpeed 32GT/s, Width x16", ""]
    return "\n".join(out)


def gen_ibstat(p: ClusterParams) -> str:
    out = []
    for j in range(p.nics):
        state, phys, rate = p.ib_port_state.get(j, ("Active", "LinkUp", p.nic_rate))
        out += [f"CA 'mlx5_{j}'", "\tCA type: MT4129", "\tNumber of ports: 1", "\tFirmware version: 28.39.1002",
                "\tHardware version: 0", f"\tNode GUID: 0xa088c20300{j:06x}", "\tPort 1:", f"\t\tState: {state}",
                f"\t\tPhysical state: {phys}", f"\t\tRate: {rate}", f"\t\tBase lid: {j + 1}", "\t\tLMC: 0",
                "\t\tSM lid: 1", f"\t\tLink layer: {p.link_layer}"]
    return "\n".join(out) + "\n"


def gen_ibv_devinfo(p: ClusterParams) -> str:
    out = []
    for j in range(p.nics):
        state = p.ib_port_state.get(j, ("Active", "LinkUp", p.nic_rate))[0]
        out += [f"hca_id:\tmlx5_{j}", "\ttransport:\t\t\tInfiniBand (0)", "\tfw_ver:\t\t\t\t28.39.1002",
                "\tvendor_id:\t\t\t0x02c9", "\tphys_port_cnt:\t\t\t1", "\t\tport:\t1",
                f"\t\t\tstate:\t\t\t{'PORT_ACTIVE (4)' if state == 'Active' else 'PORT_DOWN (1)'}",
                "\t\t\tactive_mtu:\t\t4096 (5)", f"\t\t\tlink_layer:\t\t{p.link_layer}", ""]
    return "\n".join(out)


def gen_rdma_link(p: ClusterParams) -> str:
    out = []
    for j in range(p.nics):
        state = p.ib_port_state.get(j, ("Active", "LinkUp", p.nic_rate))[0]
        st = "ACTIVE" if state == "Active" else "DOWN"
        ps = "LINK_UP" if state == "Active" else "DISABLED"
        nd = f" netdev ens{j}np0" if p.link_layer == "Ethernet" else ""
        out.append(f"link mlx5_{j}/1 state {st} physical_state {ps}{nd}")
    return "\n".join(out) + "\n"


def gen_lsblk() -> str:
    devs = [{"name": f"nvme{i}n1", "type": "disk", "size": "3840755982336", "rota": False, "tran": "nvme",
             "model": "SAMSUNG MZQL23T8HCLS-00A07", "mountpoint": "/raid" if i == 0 else None, "fstype": "xfs"}
            for i in range(4)]
    return json.dumps({"blockdevices": devs}, indent=2)


# ---------------------------------------------------------------------------------------------
# NCCL generators

def gen_nccl_output(p: ClusterParams, rng: random.Random, collective: str = "all_reduce",
                    busbw_peak: float | None = None, latency_us: float | None = None, wrong: int = 0) -> str:
    hosts = p.hosts[:1] if p.single_node else p.hosts
    nranks = len(hosts) * p.gpus_per_node
    factor = busbw_factor(collective, nranks)
    peak = busbw_peak if busbw_peak is not None else p.busbw_peak
    lat = latency_us if latency_us is not None else p.latency_us
    algbw_peak = peak / factor  # GB/s
    lines = [
        f"# {SYNTHETIC_BANNER}",
        "# nThread 1 nGpus 1 minBytes 8 maxBytes 8589934592 step: 2(factor) warmup iters: 5 iters: 20 "
        "agg iters: 1 validation: 1 graph: 0",
        "#", "# Using devices",
    ]
    r = 0
    for h in hosts:
        for d in range(p.gpus_per_node):
            lines.append(f"#  Rank {r:2d} Group  0 Pid {40000 + r:6d} on {h:>10} device  {d} [0x{BUS_IDS[d].lower()}] "
                         f"{p.gpu_model}")
            r += 1
    lines += ["#",
              "#                                                              out-of-place                       in-place          ",
              "#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong",
              "#        (B)    (elements)                               (us)  (GB/s)  (GB/s)            (us)  (GB/s)  (GB/s)       "]
    size = 8
    busbws = []
    while size <= 8589934592:
        count = size // 4
        t = lat + size / (algbw_peak * 1e3)  # us
        rows = []
        for _ in range(2):
            tj = t * (1 + rng.uniform(-0.01, 0.01))
            alg = size / tj / 1e3
            rows.append((tj, alg, alg * factor))
        busbws.append(rows[0][2])
        w = wrong if size == 8589934592 else 0
        redop = "sum" if collective in ("all_reduce", "reduce_scatter") else "none"
        root = "0" if collective == "broadcast" else "-1"
        lines.append(f"{size:>12} {count:>13} {'float':>9} {redop:>7} {root:>7} "
                     f"{rows[0][0]:8.2f} {rows[0][1]:7.2f} {rows[0][2]:7.2f} {w:6d} "
                     f"{rows[1][0]:8.2f} {rows[1][1]:7.2f} {rows[1][2]:7.2f} {w:6d}")
        size *= 2
    lines += ["# Out of bounds values : 0 OK", f"# Avg bus bandwidth    : {sum(busbws) / len(busbws):.4f} ", "#"]
    return "\n".join(lines) + "\n"


def gen_nccl_debug_log(p: ClusterParams) -> str:
    h = p.hosts[0]
    pre = f"{h}:40000:40100 [0] NCCL INFO"
    lines = [f"# {SYNTHETIC_BANNER}", f"{h}:40000:40000 [0] NCCL INFO NCCL version 2.21.5+cuda12.4"]
    for k, v in p.nccl_env.items():
        lines.append(f"{pre} {k} set by environment to {v}.")
    if p.transport == "SOCKET":
        lines += [f"{pre} NET/IB : No device found." if p.nccl_env.get("NCCL_IB_DISABLE") != "1" else
                  f"{pre} NET/IB : Disabled by NCCL_IB_DISABLE",
                  f"{pre} NET/Socket : Using [0]eth0:10.10.0.11<0>", f"{pre} Using network Socket"]
    else:
        nics = " ".join(f"[{j}]mlx5_{j}:1/IB" for j in range(p.nics))
        lines += [f"{pre} NET/IB : Using {nics} ; OOB eth0:10.10.0.11<0>", f"{pre} Using network IB"]
    for w in p.nccl_warnings:
        lines.append(f"{h}:40000:40100 [0] NCCL WARN {w}")
    for c in range(4):
        for g in range(p.gpus_per_node - 1):
            lines.append(f"{pre} Channel {c:02d}/0 : {g}[{g}] -> {g + 1}[{g + 1}] via {p.intra_transport}")
    if not p.single_node:
        via = {"IB_GDRDMA": "NET/IB/0/GDRDMA", "IB": "NET/IB/0", "SOCKET": "NET/Socket/0"}[p.transport]
        for c in range(4):
            lines.append(f"{pre} Channel {c:02d}/0 : 7[7] -> 8[0] [send] via {via}")
            lines.append(f"{pre} Channel {c:02d}/0 : 15[7] -> 0[0] [receive] via {via}")
    lines.append(f"{pre} Connected all rings")
    lines.append(f"{pre} comm 0x5581 rank 0 nranks {len(p.hosts) * p.gpus_per_node} cudaDev 0 busId 18000 - Init COMPLETE")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# DCGM and fabric counters

def gen_dcgm_scrape(p: ClusterParams, uuids: list[str], k: int, rng: random.Random, scrapes: int) -> str:
    host = p.hosts[0]
    lines = [f"# {SYNTHETIC_BANNER}",
             "# HELP DCGM_FI_DEV_GPU_UTIL GPU utilization (in %).", "# TYPE DCGM_FI_DEV_GPU_UTIL gauge"]

    def lab(i: int) -> str:
        return (f'gpu="{i}",UUID="{uuids[i]}",pci_bus_id="00000000:{BUS_IDS[i]}:00.0",device="nvidia{i}",'
                f'modelName="{p.gpu_model}",Hostname="{host}"')

    for i in range(p.gpus_per_node):
        util = p.util[i] + rng.uniform(-2, 2)
        if k < p.idle_samples.get(i, 0):
            util = rng.uniform(0, 4)
        util = max(0.0, min(100.0, util))
        used = int(p.memory_mib * p.fb_used_frac)
        dbe = p.ecc_dbe_growth.get(i, 0) * k // max(scrapes - 1, 1)
        xid = p.xid.get(i, 0) if k >= scrapes // 2 else 0
        vals = {
            "DCGM_FI_DEV_GPU_UTIL": round(util),
            "DCGM_FI_DEV_GPU_TEMP": round(p.temp[i] + rng.uniform(-1, 1)),
            "DCGM_FI_DEV_POWER_USAGE": round(120 + 5.4 * util, 3),
            "DCGM_FI_DEV_FB_USED": used,
            "DCGM_FI_DEV_FB_FREE": p.memory_mib - used,
            "DCGM_FI_DEV_SM_CLOCK": round(p.sm_clock[i] + rng.uniform(-10, 10)),
            "DCGM_FI_DEV_XID_ERRORS": xid,
            "DCGM_FI_DEV_ECC_DBE_VOL_TOTAL": dbe,
            "DCGM_FI_DEV_ECC_SBE_VOL_TOTAL": 0,
            "DCGM_FI_PROF_SM_ACTIVE": round(util / 100 * 0.92, 4),
            "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE": round(util / 100 * 0.55, 4),
            "DCGM_FI_PROF_PCIE_TX_BYTES": int(2.1e9 if i not in p.pcie_degraded_gpu else 4.0e8),
            "DCGM_FI_PROF_NVLINK_TX_BYTES": int(1.2e11 * (1 - p.nvlink_inactive.get(i, 0) / p.nvlinks_per_gpu)),
            "DCGM_FI_DEV_CLOCKS_EVENT_REASONS": p.throttle.get(i, 0),
            "DCGM_FI_DEV_ROW_REMAP_FAILURE": 0,
        }
        for name, v in vals.items():
            lines.append(f"{name}{{{lab(i)}}} {v}")
    return "\n".join(lines) + "\n"


def gen_ethtool(p: ClusterParams, after: bool) -> str:
    base = {"rx_packets_phy": 912_331_002, "tx_packets_phy": 911_822_110, "rx_prio3_pause": 1_200,
            "tx_prio3_pause": 980, "rx_pause_ctrl_phy": 1_200, "np_ecn_marked_roce_packets": 300,
            "np_cnp_sent": 280, "rp_cnp_handled": 270, "rx_discards_phy": 0, "rx_out_of_buffer": 0,
            "out_of_sequence": 0, "packet_seq_err": 0}
    if after:
        base["rx_prio3_pause"] += p.pause_delta
        base["tx_prio3_pause"] += p.pause_delta // 4
        base["np_ecn_marked_roce_packets"] += p.ecn_delta
        base["np_cnp_sent"] += p.ecn_delta
        base["rx_discards_phy"] += p.drops_delta
        base["out_of_sequence"] += p.retx_delta
        base["rx_packets_phy"] += 60_000_000
    return "NIC statistics:\n" + "\n".join(f"     {k}: {v}" for k, v in base.items()) + "\n"


def gen_perfquery(errors: dict[str, int]) -> str:
    names = ["SymbolErrorCounter", "LinkErrorRecoveryCounter", "LinkDownedCounter", "PortRcvErrors",
             "PortRcvRemotePhysicalErrors", "PortXmitDiscards", "PortXmitData", "PortRcvData"]
    out = ["# Port counters: Lid 1 port 1 (CapMask: 0x5A00)"]
    for n in names:
        v = errors.get(n, 0 if "Data" not in n else 81_239_123_771)
        out.append(f"{n}:{'.' * max(1, 32 - len(n))}{v}")
    return "\n".join(out) + "\n"


def gen_fio(read_mib_s: float) -> str:
    bw_kib = int(read_mib_s * 1024)
    return json.dumps({
        "fio version": "fio-3.36",
        "jobs": [{"jobname": "checkpoint-read", "read": {
            "io_bytes": bw_kib * 1024 * 30, "bw": bw_kib, "iops": read_mib_s, "lat_ns": {"mean": 31_000_000},
            "clat_ns": {"percentile": {"99.000000": 89_000_000}}}, "write": {"io_bytes": 0}}],
    }, indent=2)


# ---------------------------------------------------------------------------------------------
# Scenario catalogue

def _healthy() -> ClusterParams:
    return ClusterParams(
        training={"samples_per_s": 1840.0, "tokens_per_s": 7.54e6, "step_time_median_s": 0.278,
                  "dataloader_wait_fraction": 0.03, "straggler_ratio": 1.02, "world_size": 16,
                  "checkpoint_fraction_of_step_time": 0.02},
        training_baseline={"samples_per_s": 1852.0, "tokens_per_s": 7.58e6, "step_time_median_s": 0.276},
        inference={"e2e_p95_ms": 2310.0, "ttft_p95_ms": 182.0, "output_tokens_per_s": 11250.0,
                   "kv_cache_util_max": 0.71, "concurrency": 32},
        inference_baseline={"e2e_p95_ms": 2290.0, "ttft_p95_ms": 178.0, "output_tokens_per_s": 11300.0,
                            "concurrency": 32},
        checkpoint={"write_mib_s": 5200.0, "read_mib_s": 7400.0, "integrity_pct": 100.0, "shards": 16},
        fio_read_mib_s=6900.0,
        events={"oom_count": 0},
    )


def _mut(fn: Callable[[ClusterParams], None]) -> Callable[[], ClusterParams]:
    def build() -> ClusterParams:
        p = _healthy()
        fn(p)
        return p
    return build


def _rdma_fallback(p: ClusterParams) -> None:
    p.transport = "SOCKET"
    p.nccl_env = {"NCCL_IB_DISABLE": "1"}
    p.busbw_peak = 21.4
    p.latency_us = 88.0
    p.util = [41.0] * 8
    p.training = {**p.training, "samples_per_s": 690.0}


def _gdr_disabled(p: ClusterParams) -> None:
    p.transport = "IB"
    p.busbw_peak = 268.0
    p.nccl_warnings = ["NET/IB : GPU Direct RDMA Disabled for HCA 0 'mlx5_0' (no module or not supported by GPU)"]


def _numa(p: ClusterParams) -> None:
    p.nics = 4
    p.nic_on_sys = {4, 5, 6, 7}
    p.busbw_peak = 151.0


def _pcie(p: ClusterParams) -> None:
    p.pcie_degraded_gpu = {3: 8}
    p.busbw_peak = 305.0


def _pfc(p: ClusterParams) -> None:
    p.link_layer = "Ethernet"
    p.transport = "IB_GDRDMA"
    p.pause_delta = 2_400_000
    p.ecn_delta = 95_000
    p.drops_delta = 1_310
    p.retx_delta = 2_250
    p.latency_us = 61.0
    p.busbw_peak = 240.0


def _ib_link(p: ClusterParams) -> None:
    p.ib_port_state = {3: ("Active", "LinkUp", 200), 6: ("Down", "Polling", 10)}
    p.ib_errors = {"node01-mlx5_3": {"SymbolErrorCounter": 5821, "LinkErrorRecoveryCounter": 12,
                                     "PortRcvErrors": 340}}
    p.busbw_peak = 262.0


def _dataloader(p: ClusterParams) -> None:
    p.util = [38.0, 35.0, 37.0, 36.0, 39.0, 34.0, 36.0, 37.0]
    p.idle_samples = {i: 4 for i in range(8)}
    p.training = {**p.training, "samples_per_s": 760.0, "dataloader_wait_fraction": 0.47, "host_cpu_util_pct": 97}


def _straggler(p: ClusterParams) -> None:
    p.util = [64.0, 63.0, 65.0, 62.0, 64.0, 99.0, 63.0, 64.0]
    p.sm_clock = [1980.0] * 5 + [1185.0] + [1980.0] * 2
    p.throttle = {5: 0x4}
    p.training = {**p.training, "samples_per_s": 1290.0, "straggler_ratio": 1.41,
                  "per_rank_step_median_s": [0.28] * 5 + [0.395] + [0.28] * 10}


def _thermal(p: ClusterParams) -> None:
    p.temp = [66.0, 67.0, 92.0, 93.0, 66.0, 65.0, 67.0, 66.0]
    p.sm_clock = [1980.0, 1980.0, 1350.0, 1290.0, 1980.0, 1980.0, 1980.0, 1980.0]
    p.throttle = {2: 0x40 | 0x20, 3: 0x40}


def _xid(p: ClusterParams) -> None:
    p.xid = {6: 79}
    p.util = [93.0] * 6 + [0.0] + [93.0]


def _ecc(p: ClusterParams) -> None:
    p.ecc_dbe_growth = {1: 4}
    p.xid = {1: 48}


def _nvlink(p: ClusterParams) -> None:
    p.single_node = True
    p.nvlink_inactive = {1: 6}
    p.intra_transport = "SHM/direct/direct"
    p.busbw_peak = 248.0


def _kv(p: ClusterParams) -> None:
    p.inference = {"e2e_p95_ms": 4105.0, "ttft_p95_ms": 1420.0, "output_tokens_per_s": 11900.0,
                   "kv_cache_util_max": 0.985, "preemptions": 212, "concurrency": 128}


def _oom(p: ClusterParams) -> None:
    p.events = {"oom_count": 3}
    p.fb_used_frac = 0.99


def _ckpt(p: ClusterParams) -> None:
    p.checkpoint = {"write_mib_s": 182.0, "read_mib_s": 240.0, "integrity_pct": 100.0, "shards": 16}
    p.fio_read_mib_s = 230.0
    p.training = {**p.training, "checkpoint_fraction_of_step_time": 0.31}


SCENARIOS: dict[str, dict[str, Any]] = {
    "healthy-baseline": {"build": _healthy, "expect": [], "title": "Healthy 2x8 GPU reference"},
    "rdma-fallback": {"build": _mut(_rdma_fallback), "expect": ["GPU-NET-001"],
                      "title": "NCCL falls back to TCP sockets (NCCL_IB_DISABLE=1 left in image)"},
    "gdr-disabled": {"build": _mut(_gdr_disabled), "expect": ["GPU-NET-006"],
                     "title": "IB used without GPUDirect RDMA (peer-memory module missing)"},
    "gpu-nic-numa-mismatch": {"build": _mut(_numa), "expect": ["GPU-TOPO-001"],
                              "title": "Half the GPUs reach their NIC across the CPU interconnect"},
    "pcie-downtrained": {"build": _mut(_pcie), "expect": ["GPU-PCIE-001"],
                         "title": "GPU3 PCIe link trained at x8"},
    "roce-pfc-storm": {"build": _mut(_pfc), "expect": ["GPU-NET-004"],
                       "title": "RoCE v2 PFC pause storm with drops"},
    "ib-link-degraded": {"build": _mut(_ib_link), "expect": ["GPU-NET-005"],
                         "title": "InfiniBand port down and another down-trained to 200G"},
    "dataloader-bottleneck": {"build": _mut(_dataloader), "expect": ["GPU-UTIL-001"],
                              "title": "GPUs starved by CPU-bound input pipeline"},
    "straggler-gpu": {"build": _mut(_straggler), "expect": ["GPU-UTIL-002"],
                      "title": "One power-capped GPU slows synchronous training"},
    "thermal-throttle": {"build": _mut(_thermal), "expect": ["GPU-THERM-001"],
                         "title": "Two GPUs in thermal slowdown"},
    "xid-errors": {"build": _mut(_xid), "expect": ["GPU-HW-001"], "title": "XID 79: GPU fell off the bus"},
    "ecc-uncorrectable": {"build": _mut(_ecc), "expect": ["GPU-HW-002", "GPU-HW-001"],
                          "title": "New uncorrectable ECC errors with XID 48"},
    "nvlink-down": {"build": _mut(_nvlink), "expect": ["GPU-NVL-001"],
                    "title": "Six NVLinks inactive on GPU1 (single node)"},
    "inference-kv-saturation": {"build": _mut(_kv), "expect": ["GPU-INF-001", "GPU-MEM-001"],
                                "title": "Serving beyond the latency knee; KV cache saturated"},
    "training-oom": {"build": _mut(_oom), "expect": ["GPU-MEM-001"], "title": "Repeated CUDA OOM during training"},
    "slow-checkpoint": {"build": _mut(_ckpt), "expect": ["GPU-STOR-001"],
                        "title": "Checkpoint writes to slow shared storage"},
}

EXPECTED_DEFAULTS = {
    "expected_intra_node_busbw_gbs": 360.0,
    "expected_inter_node_busbw_gbs": 340.0,
    "min_busbw_fraction": 0.8,
    "nic_rate_gbps": 400,
    "max_gpu_temp_c": 85,
    "min_checkpoint_write_mib_s": 2000,
}


def generate_scenario(name: str, out_dir: Path, seed: int = 20261208, scrapes: int = 6) -> Path:
    spec = SCENARIOS[name]
    p: ClusterParams = spec["build"]()
    rng = random.Random(f"{seed}:{name}")
    d = out_dir / name
    inv = d / "inventory"
    inv.mkdir(parents=True, exist_ok=True)
    uuids = [uuid_for(p.hosts[0], i, rng) for i in range(p.gpus_per_node)]
    files = {
        inv / "nvidia-smi-L.txt": gen_smi_list(p, uuids),
        inv / "nvidia-smi-query.csv": gen_smi_query(p, uuids),
        inv / "nvidia-smi-q.txt": gen_smi_q(p, uuids),
        inv / "nvidia-smi-topo-m.txt": gen_topo(p),
        inv / "nvidia-smi-nvlink-s.txt": gen_nvlink(p, uuids),
        inv / "lscpu.txt": gen_lscpu(),
        inv / "numactl-hardware.txt": gen_numactl(),
        inv / "lspci-vv.txt": gen_lspci(p),
        inv / "ibstat.txt": gen_ibstat(p),
        inv / "ibv_devinfo.txt": gen_ibv_devinfo(p),
        inv / "rdma-link.txt": gen_rdma_link(p),
        inv / "lsblk.json": gen_lsblk(),
        inv / "versions.json": json.dumps({"nccl": "2.21.5", "kernel": "5.15.0-122-generic",
                                           "container_runtime": "containerd 1.7.22", "synthetic": True}, indent=2),
        inv / "meta.json": json.dumps({"hostname": p.hosts[0], "evidence_tier": "synthetic_fixture"}, indent=2),
        d / "nccl-allreduce.txt": gen_nccl_output(p, rng, wrong=p.nccl_wrong),
        d / "nccl-allreduce-baseline.txt": gen_nccl_output(_healthy() if not p.single_node else
                                                          _single(_healthy()), random.Random(f"{seed}:baseline")),
        d / "nccl-debug.log": gen_nccl_debug_log(p),
        d / "ethtool-S-before.txt": gen_ethtool(p, after=False),
        d / "ethtool-S-after.txt": gen_ethtool(p, after=True),
    }
    for k in range(scrapes):
        files[d / f"dcgm-scrape-{k:02d}.prom"] = gen_dcgm_scrape(p, uuids, k, rng, scrapes)
    for port, errs in p.ib_errors.items():
        files[d / f"perfquery-{port}.txt"] = gen_perfquery(errs)
    if p.training:
        files[d / "training.json"] = json.dumps(p.training, indent=2)
    if p.training_baseline:
        files[d / "training-baseline.json"] = json.dumps(p.training_baseline, indent=2)
    if p.inference:
        files[d / "inference.json"] = json.dumps(p.inference, indent=2)
    if p.inference_baseline:
        files[d / "inference-baseline.json"] = json.dumps(p.inference_baseline, indent=2)
    if p.checkpoint:
        files[d / "checkpoint.json"] = json.dumps(p.checkpoint, indent=2)
    if p.fio_read_mib_s:
        files[d / "fio-checkpoint-read.json"] = gen_fio(p.fio_read_mib_s)
    meta = {
        "scenario": name, "title": spec["title"], "evidence_tier": "synthetic_fixture",
        "notice": SYNTHETIC_BANNER, "seed": seed, "expected_findings": spec["expect"],
        "expected": {**EXPECTED_DEFAULTS, **p.expected_extra}, "events": p.events, "counter_interval_s": 60,
        "hosts": p.hosts[:1] if p.single_node else p.hosts, "gpus_per_node": p.gpus_per_node,
    }
    files[d / "meta.json"] = json.dumps(meta, indent=2)
    for path, text in files.items():
        path.write_text(text, encoding="utf-8", newline="\n")
    return d


def _single(p: ClusterParams) -> ClusterParams:
    q = copy.deepcopy(p)
    q.single_node = True
    return q


def generate_all(out_dir: Path, seed: int = 20261208) -> list[Path]:
    return [generate_scenario(n, out_dir, seed) for n in SCENARIOS]
