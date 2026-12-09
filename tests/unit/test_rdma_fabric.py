import httpx
import pytest

from gpu_performance_lab.benchmarks import rdma
from gpu_performance_lab.inventory import network
from gpu_performance_lab.telemetry import fabric
from tests.conftest import read


def test_perftest_bw_gbits():
    r = rdma.parse_perftest(read("rdma-counters/ib_write_bw.txt"))
    assert r["kind"] == "bandwidth"
    assert r["bw_avg_gbps"] == 391.87 and r["bw_peak_gbps"] == 392.14
    assert r["msg_bytes"] == 65536 and r["link_type"] == "IB"


def test_perftest_bw_mbytes_converted():
    r = rdma.parse_perftest(read("rdma-counters/ib_write_bw_mbytes.txt"))
    assert r["bw_avg_gbps"] == pytest.approx(184.089, rel=1e-3)
    assert r["link_type"] == "Ethernet"


def test_perftest_latency():
    r = rdma.parse_perftest(read("rdma-counters/ib_write_lat.txt"))
    assert r["kind"] == "latency"
    assert r["lat_typical_us"] == 1.02 and r["lat_p99_us"] == 1.21


def test_perftest_meta():
    r = rdma.parse_perftest(read("rdma-counters/ib_write_bw.txt"))
    assert r["meta"]["Device"] == "mlx5_0"


def test_perftest_empty():
    assert rdma.parse_perftest("")["kind"] == "unknown"


def test_build_perftest_server_and_client():
    srv = rdma.build_perftest("ib_write_bw", "mlx5_0")
    cli = rdma.build_perftest("ib_write_bw", "mlx5_0", server="10.0.0.1", gid_index=3, use_cuda=0)
    assert srv[-1] != "10.0.0.1" and cli[-1] == "10.0.0.1"
    assert "--report_gbits" in cli and cli[cli.index("-x") + 1] == "3" and "--use_cuda=0" in cli


def test_build_perftest_latency_has_no_gbits():
    assert "--report_gbits" not in rdma.build_perftest("ib_write_lat", "mlx5_0")


def test_build_perftest_rejects_unknown():
    with pytest.raises(ValueError):
        rdma.build_perftest("rm", "mlx5_0")


def test_line_rate_efficiency():
    assert rdma.line_rate_efficiency(391.87, 400) == pytest.approx(0.9797, rel=1e-3)
    assert rdma.line_rate_efficiency(1, 0) == 0.0


def test_ab_experiment_significant():
    r = rdma.ab_experiment("rdma_vs_tcp", "rdma", 360.0, "tcp", 22.0, a_samples=[358, 360, 362], b_samples=[21, 22, 23])
    assert r["significant"] and r["better"] == "rdma" and r["delta_pct"] < -90
    assert r["ranges_overlap"] is False


def test_ab_experiment_overlap_not_significant():
    r = rdma.ab_experiment("x", "a", 100, "b", 110, a_samples=[90, 100, 115], b_samples=[105, 110, 112])
    assert r["ranges_overlap"] and not r["significant"] and r["better"] is None


def test_ab_experiment_small_effect():
    r = rdma.ab_experiment("x", "a", 100, "b", 102)
    assert not r["significant"]


def test_ab_experiment_lower_is_better():
    r = rdma.ab_experiment("latency", "local", 30, "remote", 45, higher_is_better=False)
    assert r["better"] == "local"


def test_rdma_vs_tcp_plan_and_verification():
    arms = rdma.rdma_vs_tcp_plan()
    assert arms[1]["env"]["NCCL_IB_DISABLE"] == "1"
    assert rdma.verify_arm_transport(arms[0], {"inter_node_transport": "IB_GDRDMA"})["verified"]
    # A "TCP" arm that still used IB is caught instead of assumed.
    assert not rdma.verify_arm_transport(arms[1], {"inter_node_transport": "IB"})["verified"]


def test_classify_counters():
    g = fabric.classify_counters({"rx_prio3_pause": 5, "tx_pause_ctrl_phy": 1, "np_ecn_marked_roce_packets": 3,
                                  "rx_discards_phy": 2, "out_of_sequence": 7, "rx_bytes": 99})
    assert set(g["pause"]) == {"rx_prio3_pause", "tx_pause_ctrl_phy"}
    assert g["ecn"] == {"np_ecn_marked_roce_packets": 3}
    assert g["drops"] == {"rx_discards_phy": 2} and g["retransmit"] == {"out_of_sequence": 7}


def test_counter_deltas_handles_reset():
    assert fabric.counter_deltas({"a": 10, "b": 50}, {"a": 15, "b": 3, "c": 1}) == {"a": 5, "b": 3, "c": 1}


def test_congestion_assessment_pfc_storm():
    before = network.parse_ethtool_stats(read("rdma-counters/ethtool-S-roce-before.txt"))
    after = network.parse_ethtool_stats(read("rdma-counters/ethtool-S-roce-after.txt"))
    a = fabric.congestion_assessment(fabric.counter_deltas(before, after), 60)
    assert a["pfc_storm_suspected"] and a["lossless_violation"]
    assert a["drops"] == 1310 and a["retransmits"] == 2250
    assert a["top_pause_counters"][0][0] == "rx_prio3_pause"


def test_congestion_assessment_quiet():
    a = fabric.congestion_assessment({"rx_prio3_pause": 60}, 60)
    assert a["pause_rate_per_s"] == 1.0 and not a["pfc_storm_suspected"] and not a["lossless_violation"]


def test_gid_table_and_recommendation():
    gids = fabric.parse_gid_table(read("rdma-counters/show_gids.txt"))
    assert len(gids) == 4
    assert gids[3]["ipv4"] == "10.10.11.12" and gids[3]["roce_version"] == "v2"
    assert fabric.recommended_roce_gid(gids, "mlx5_2") == 3
    assert fabric.recommended_roce_gid(gids, "mlx5_9") is None


def test_perfquery_errors():
    c = fabric.parse_ib_port_counters(read("rdma-counters/perfquery-errors.txt"))
    assert c["PortXmitData"] > 0
    errs = fabric.ib_port_errors(c)
    assert errs == {"SymbolErrorCounter": 5821, "LinkErrorRecoveryCounter": 12, "PortRcvErrors": 340}


def test_ufm_adapter_read_only():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.method)
        if req.url.path.endswith("/ports"):
            return httpx.Response(200, json=[{"name": "p1", "logical_state": "Active", "physical_state": "LinkUp"},
                                             {"name": "p2", "logical_state": "Down", "physical_state": "Polling"}])
        return httpx.Response(200, json=[])

    u = fabric.UFMAdapter("https://ufm.example", transport=httpx.MockTransport(handler))
    assert [p["name"] for p in u.unhealthy_ports()] == ["p2"]
    assert u.alarms() == [] and set(seen) == {"GET"}
    assert fabric.UFMAdapter.verified is False


def test_spectrum_x_adapter_classifies():
    out = fabric.SpectrumXTelemetry.from_counters({"swp1": {"rx_prio3_pause": 3}})
    assert out["swp1"]["groups"]["pause"] == {"rx_prio3_pause": 3}
    assert fabric.SpectrumXTelemetry.verified is False
