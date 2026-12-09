import pytest

from gpu_performance_lab.inventory import gpu
from tests.conftest import SCEN, read

INV = "incident-scenarios/healthy-baseline/inventory/"


def test_parse_list_counts_gpus():
    gpus = gpu.parse_list(read(INV + "nvidia-smi-L.txt"))
    assert len(gpus) == 8
    assert gpus[0]["index"] == 0 and gpus[7]["index"] == 7


def test_parse_list_extracts_uuid_and_name():
    g = gpu.parse_list(read(INV + "nvidia-smi-L.txt"))[3]
    assert g["uuid"].startswith("GPU-")
    assert g["name"] == "NVIDIA H100 80GB HBM3"


def test_parse_list_attaches_mig_devices_to_parent():
    gpus = gpu.parse_list(read("topology/nvidia-smi-L-mig.txt"))
    assert len(gpus) == 2
    assert [m["device"] for m in gpus[0]["mig"]] == [0, 1]
    assert gpus[0]["mig"][0]["profile"] == "1g.10gb"
    assert gpus[1]["mig"] == []


def test_parse_list_ignores_garbage():
    assert gpu.parse_list("No devices were found\n") == []


def test_query_csv_parses_numbers_and_strings():
    rows = gpu.parse_query_csv(read(INV + "nvidia-smi-query.csv"))
    assert len(rows) == 8
    r = rows[0]
    assert r["memory.total"] == 81559
    assert isinstance(r["power.draw"], float)
    assert r["driver_version"] == "550.90.07"
    assert r["pci.bus_id"] == "00000000:18:00.0"


@pytest.mark.parametrize("raw,expected", [("[N/A]", None), ("[Not Supported]", None), ("", None), ("42", 42),
                                          ("3.5", 3.5), ("abc", None)])
def test_num_handles_nvidia_smi_placeholders(raw, expected):
    assert gpu._num(raw) == expected


def test_query_csv_skips_rows_with_wrong_field_count():
    assert gpu.parse_query_csv("0, GPU-x, name\n") == []


def test_parse_indented_nested_sections():
    tree = gpu.parse_indented("Driver Version : 1\nGPU 0000:01:00.0\n    PCI\n        Bus : 0x01\n    Name : X\n")
    assert tree["Driver Version"] == "1"
    assert tree["GPU 0000:01:00.0"]["PCI"]["Bus"] == "0x01"
    assert tree["GPU 0000:01:00.0"]["Name"] == "X"


def test_query_full_driver_and_cuda():
    d = gpu.parse_query_full(read(INV + "nvidia-smi-q.txt"))
    assert d["driver_version"] == "550.90.07"
    assert d["cuda_version"] == "12.4"
    assert len(d["gpus"]) == 8


def test_query_full_pcie_link_fields():
    g = gpu.parse_query_full(read(INV + "nvidia-smi-q.txt"))["gpus"][0]
    assert (g["pcie_gen_current"], g["pcie_gen_max"]) == (5, 5)
    assert (g["pcie_width_current"], g["pcie_width_max"]) == (16, 16)


def test_query_full_detects_downtrained_width():
    text = (SCEN / "pcie-downtrained/inventory/nvidia-smi-q.txt").read_text()
    g3 = gpu.parse_query_full(text)["gpus"][3]
    assert g3["pcie_width_current"] == 8 and g3["pcie_width_max"] == 16


def test_query_full_ecc_and_clock_events():
    text = (SCEN / "ecc-uncorrectable/inventory/nvidia-smi-q.txt").read_text()
    gpus = gpu.parse_query_full(text)["gpus"]
    assert gpus[1]["ecc_volatile_uncorrectable"] == 4
    assert gpus[0]["ecc_volatile_uncorrectable"] == 0
    thermal = gpu.parse_query_full((SCEN / "thermal-throttle/inventory/nvidia-smi-q.txt").read_text())["gpus"]
    assert "HW Thermal Slowdown" in thermal[2]["active_clock_event_reasons"]
    assert thermal[0]["active_clock_event_reasons"] == []


def test_query_full_mig_mode():
    g = gpu.parse_query_full(read(INV + "nvidia-smi-q.txt"))["gpus"][0]
    assert g["mig_mode"] == "Disabled"


def test_topo_matrix_devices_and_legend():
    t = gpu.parse_topo_matrix(read(INV + "nvidia-smi-topo-m.txt"))
    assert t["devices"][:2] == ["GPU0", "GPU1"]
    assert len([d for d in t["devices"] if d.startswith("NIC")]) == 8
    assert t["nic_legend"]["NIC3"] == "mlx5_3"


def test_topo_matrix_nvlink_cells():
    t = gpu.parse_topo_matrix(read(INV + "nvidia-smi-topo-m.txt"))
    assert t["matrix"]["GPU0"]["GPU1"] == "NV18"
    assert t["matrix"]["GPU0"]["GPU0"] == "X"


def test_topo_matrix_affinity_columns():
    t = gpu.parse_topo_matrix(read(INV + "nvidia-smi-topo-m.txt"))
    assert t["affinity"]["GPU0"]["numa_affinity"] == "0"
    assert t["affinity"]["GPU7"]["numa_affinity"] == "1"
    assert t["affinity"]["GPU0"]["cpu_affinity"] == "0-55,112-167"


def test_topo_matrix_workstation_layout():
    t = gpu.parse_topo_matrix(read("topology/pcie-4gpu-workstation/nvidia-smi-topo-m.txt"))
    assert t["matrix"]["GPU0"]["GPU2"] == "SYS"
    assert t["matrix"]["GPU2"]["NIC0"] == "SYS"
    assert t["nic_legend"] == {"NIC0": "mlx5_0"}


def test_topo_matrix_empty_input():
    assert gpu.parse_topo_matrix("")["devices"] == []


@pytest.mark.parametrize("cell,cls", [("NV18", "NV"), ("NV4", "NV"), ("PIX", "PIX"), ("SYS", "SYS"), (" X ", "X")])
def test_topo_class(cell, cls):
    assert gpu.topo_class(cell) == cls


def test_nearest_nic_prefers_pix():
    t = gpu.parse_topo_matrix(read(INV + "nvidia-smi-topo-m.txt"))
    assert gpu.nearest_nic(t, "GPU5") == ("NIC5", "PIX")


def test_nearest_nic_reports_sys_for_remote_gpu():
    t = gpu.parse_topo_matrix((SCEN / "gpu-nic-numa-mismatch/inventory/nvidia-smi-topo-m.txt").read_text())
    assert gpu.nearest_nic(t, "GPU6")[1] == "SYS"
    assert gpu.nearest_nic(t, "GPU1")[1] == "NODE"


def test_nearest_nic_none_without_nics():
    t = gpu.parse_topo_matrix("\tGPU0\tGPU1\nGPU0\t X \tNV12\nGPU1\tNV12\t X \n")
    assert gpu.nearest_nic(t, "GPU0") == (None, None)


def test_nvlink_status_active_counts():
    s = gpu.parse_nvlink_status(read(INV + "nvidia-smi-nvlink-s.txt"))
    assert s[0]["active"] == 18 and s[0]["inactive"] == 0
    assert s[0]["links"][0] == pytest.approx(26.562)


def test_nvlink_status_inactive_links():
    s = gpu.parse_nvlink_status((SCEN / "nvlink-down/inventory/nvidia-smi-nvlink-s.txt").read_text())
    assert s[1]["active"] == 12 and s[1]["inactive"] == 6
    assert s[1]["links"][17] is None
