import json

import pytest

from gpu_performance_lab.inventory import cpu, discover, network, numa, pcie, storage
from tests.conftest import SCEN, read

INV = "incident-scenarios/healthy-baseline/inventory/"


def test_lscpu_topology():
    c = cpu.parse_lscpu(read(INV + "lscpu.txt"))
    assert c["architecture"] == "x86_64"
    assert (c["sockets"], c["cores_per_socket"], c["threads_per_core"]) == (2, 56, 2)
    assert c["physical_cores"] == 112 and c["cpus"] == 224


def test_lscpu_numa_cpus():
    c = cpu.parse_lscpu(read(INV + "lscpu.txt"))
    assert c["numa_nodes"] == 2
    assert c["numa_cpus"]["node1"] == "56-111,168-223"


def test_lscpu_missing_fields():
    c = cpu.parse_lscpu("Architecture: aarch64\n")
    assert c["architecture"] == "aarch64" and c["sockets"] is None and c["physical_cores"] is None


@pytest.mark.parametrize("spec,expected", [("0-3", [0, 1, 2, 3]), ("0,2,4", [0, 2, 4]), ("0-1,8-9", [0, 1, 8, 9]),
                                           ("N/A", []), ("", []), ("5", [5])])
def test_expand_cpulist(spec, expected):
    assert cpu.expand_cpulist(spec) == expected


def test_numactl_nodes_and_sizes():
    n = numa.parse_numactl_hardware(read(INV + "numactl-hardware.txt"))
    assert n["available_nodes"] == 2
    assert n["nodes"][0]["size_mb"] == 1031891
    assert len(n["nodes"][1]["cpus"]) == 112


def test_numactl_distances():
    n = numa.parse_numactl_hardware(read(INV + "numactl-hardware.txt"))
    assert n["distances"][0][1] == 21 and n["distances"][1][1] == 10


def test_numa_mismatch_detection_with_sys():
    from gpu_performance_lab.inventory.gpu import parse_topo_matrix

    t = parse_topo_matrix((SCEN / "gpu-nic-numa-mismatch/inventory/nvidia-smi-topo-m.txt").read_text())
    mm = numa.gpu_nic_numa_mismatches(t, {}, {})
    assert {m["gpu"] for m in mm} == {"GPU4", "GPU5", "GPU6", "GPU7"}


def test_numa_mismatch_by_node_ids():
    from gpu_performance_lab.inventory.gpu import parse_topo_matrix

    t = parse_topo_matrix(read(INV + "nvidia-smi-topo-m.txt"))
    mm = numa.gpu_nic_numa_mismatches(t, {"GPU0": 0}, {"mlx5_0": 1})
    assert [m["gpu"] for m in mm] == ["GPU0"]


def test_lspci_link_capability_and_status():
    devs = pcie.parse_lspci_vv(read(INV + "lspci-vv.txt"))
    gpu0 = devs[0]
    assert gpu0["cap_gen"] == 5 and gpu0["sta_width"] == 16
    assert pcie.is_gpu_or_nic(gpu0) == "gpu"
    assert pcie.is_gpu_or_nic(devs[-1]) == "nic"


def test_lspci_healthy_has_no_degraded_links():
    assert pcie.degraded_links(pcie.parse_lspci_vv(read(INV + "lspci-vv.txt"))) == []


def test_lspci_detects_width_degradation():
    devs = pcie.parse_lspci_vv((SCEN / "pcie-downtrained/inventory/lspci-vv.txt").read_text())
    bad = pcie.degraded_links(devs)
    assert len(bad) == 1 and bad[0]["kind"] == "gpu"
    assert "x8 < capable x16" in bad[0]["reasons"][0]


def test_lspci_detects_generation_degradation():
    text = "01:00.0 3D controller: NVIDIA Corporation X\n\tLnkCap:\tPort #0, Speed 32GT/s, Width x16\n" \
           "\tLnkSta:\tSpeed 16GT/s, Width x16\n"
    bad = pcie.degraded_links(pcie.parse_lspci_vv(text))
    assert bad[0]["reasons"] == ["Gen4 < capable Gen5"]


@pytest.mark.parametrize("gen,width,gbs", [(5, 16, 63.01), (4, 16, 31.5), (3, 8, 7.88), (None, 16, None)])
def test_pcie_bandwidth(gen, width, gbs):
    assert pcie.pcie_bandwidth_gbs(gen, width) == gbs


def test_ibstat_ports():
    s = network.parse_ibstat(read(INV + "ibstat.txt"))
    assert len(s) == 8
    p = s["mlx5_0"]["ports"][1]
    assert p["state"] == "Active" and p["rate"] == 400 and p["link_layer"] == "InfiniBand"
    assert s["mlx5_0"]["firmware_version"] == "28.39.1002"


def test_ibstat_summary_health_flags():
    s = network.summarize_rdma(network.parse_ibstat((SCEN / "ib-link-degraded/inventory/ibstat.txt").read_text()))
    bad = [p for p in s if not p["healthy"]]
    assert [p["device"] for p in bad] == ["mlx5_6"]
    assert next(p for p in s if p["device"] == "mlx5_3")["rate_gbps"] == 200


def test_ibv_devinfo():
    d = network.parse_ibv_devinfo(read(INV + "ibv_devinfo.txt"))
    assert d["mlx5_0"]["fw_ver"] == "28.39.1002"
    assert d["mlx5_0"]["ports"][1]["state"] == "PORT_ACTIVE"
    assert d["mlx5_0"]["ports"][1]["active_mtu"] == "4096"


def test_rdma_link_show():
    links = network.parse_rdma_link((SCEN / "roce-pfc-storm/inventory/rdma-link.txt").read_text())
    assert links[0]["device"] == "mlx5_0" and links[0]["state"] == "ACTIVE"
    assert links[0]["netdev"] == "ens0np0"


def test_ethtool_stats_and_info():
    st = network.parse_ethtool_stats(read("rdma-counters/ethtool-S-roce-after.txt"))
    assert st["rx_prio3_pause"] > 2_000_000
    info = network.parse_ethtool_info("Settings for eth0:\n\tSpeed: 400000Mb/s\n\tDuplex: Full\n\tLink detected: yes\n")
    assert info == {"speed_mbps": 400000, "duplex": "Full", "link_detected": True}


def test_ethtool_driver():
    d = network.parse_ethtool_driver("driver: mlx5_core\nversion: 24.04\nfirmware-version: 28.39.1002 (MT_0000000838)\n")
    assert d["driver"] == "mlx5_core" and d["firmware-version"].startswith("28.39")


def test_lsblk_json_nvme():
    devs = storage.parse_lsblk_json(read(INV + "lsblk.json"))
    assert len(devs) == 4 and all(d["nvme"] for d in devs)
    assert devs[0]["mountpoint"] == "/raid" and devs[0]["size_bytes"] == 3840755982336


def test_lsblk_children():
    text = json.dumps({"blockdevices": [{"name": "sda", "type": "disk", "size": "100", "rota": "1",
                                         "children": [{"name": "sda1", "type": "part", "size": "50"}]}]})
    devs = storage.parse_lsblk_json(text)
    assert devs[1]["parent"] == "sda" and devs[0]["rotational"] is True


def test_discover_from_dir_normalizes(healthy_inventory):
    inv = healthy_inventory
    assert inv["gpu_count"] == 8 and inv["evidence_tier"] == "synthetic_fixture"
    g = inv["gpus"][0]
    assert g["nearest_nic"] == "mlx5_0" and g["nearest_nic_connection"] == "PIX" and g["numa_node"] == 0
    assert inv["software"]["driver_version"] == "550.90.07"
    assert all(v == "collected" for v in inv["sources"].values())


def test_discover_from_dir_marks_missing_sources(tmp_path):
    (tmp_path / "nvidia-smi-L.txt").write_text("GPU 0: Test GPU (UUID: GPU-1)\n")
    inv = discover.discover_from_dir(tmp_path)
    assert inv["gpu_count"] == 1
    assert inv["sources"]["ibstat"] == "not_captured"


def test_discover_records_parse_errors(tmp_path):
    (tmp_path / "lsblk.json").write_text("{not json")
    inv = discover.discover_from_dir(tmp_path)
    assert inv["sources"]["storage"].startswith("parse_error")


def test_discover_live_without_tools_is_explicit():
    inv = discover.discover_live(timeout=5)
    # On a host without NVIDIA tools every GPU source must be explicitly unavailable, never fabricated.
    if inv["gpu_count"] == 0:
        assert inv["sources"]["gpu_list"] in ("not_available",) or inv["sources"]["gpu_list"].startswith("error")
        assert inv["evidence_tier"] == "cpu_measurement"


def test_topology_graph(healthy_inventory):
    g = discover.topology_graph(healthy_inventory)
    kinds = {n["kind"] for n in g["nodes"]}
    assert kinds == {"gpu", "nic", "numa"}
    types = {e["type"] for e in g["edges"]}
    assert {"NV", "PIX", "AFFINITY"} <= types
    assert not any(e["source"].startswith("NIC") and e["target"].startswith("NIC") for e in g["edges"])
