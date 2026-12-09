import pytest

from gpu_performance_lab.benchmarks import nccl
from gpu_performance_lab.models import EvidenceTier, Status
from tests.conftest import SCEN, read


@pytest.fixture(scope="module")
def healthy():
    return nccl.parse_output(read("nccl-logs/all_reduce_2node_16rank.txt"))


def test_parse_header_meta(healthy):
    assert healthy["meta"]["min_bytes"] == 8 and healthy["meta"]["max_bytes"] == 8589934592


def test_parse_ranks_and_hosts(healthy):
    assert healthy["nranks"] == 16
    assert healthy["hosts"] == ["sim-node01", "sim-node02"]
    assert healthy["ranks"][0]["name"] == "NVIDIA H100 80GB HBM3"


def test_parse_rows_count(healthy):
    assert len(healthy["rows"]) == 31  # 8 B .. 8 GiB, factor 2
    assert healthy["rows"][0]["size_bytes"] == 8 and healthy["rows"][-1]["size_bytes"] == 8589934592


def test_parse_row_columns(healthy):
    r = healthy["rows"][-1]
    assert r["type"] == "float" and r["redop"] == "sum" and r["root"] == -1
    assert r["oop_wrong"] == 0 and r["ip_wrong"] == 0


def test_parse_avg_and_oob(healthy):
    assert healthy["avg_busbw_gbs"] > 0
    assert healthy["out_of_bounds"] == 0 and healthy["out_of_bounds_ok"] is True


def test_busbw_consistent_with_algbw_factor(healthy):
    r = healthy["rows"][-1]
    assert r["oop_busbw_gbs"] == pytest.approx(r["oop_algbw_gbs"] * nccl.busbw_factor("all_reduce", 16), rel=0.01)


def test_summary_large_message(healthy):
    s = nccl.summarize(healthy)
    assert s["valid"] and s["inter_node"]
    assert 340 < s["large_msg_busbw_gbs"] < 370
    assert s["correctness_errors"] == 0 and s["correctness_checked"]


def test_summary_small_message_latency(healthy):
    s = nccl.summarize(healthy)
    assert 30 < s["small_msg_latency_us"] < 34


def test_legacy_format_without_redop_columns():
    p = nccl.parse_output(read("nccl-logs/all_gather_legacy_format.txt"))
    assert len(p["rows"]) == 6
    assert p["rows"][0]["redop"] is None and p["rows"][0]["root"] is None
    s = nccl.summarize(p)
    assert s["large_msg_busbw_gbs"] == 3.66 and s["small_msg_latency_us"] == 18.10
    assert p["hosts"] == ["workstation"] and p["nranks"] == 4


def test_validation_off_marks_unchecked():
    s = nccl.summarize(nccl.parse_output(read("nccl-logs/sendrecv_validation_off.txt")))
    assert s["correctness_checked"] is False
    assert s["correctness_errors"] == 0


def test_correctness_errors_counted():
    s = nccl.summarize(nccl.parse_output(read("nccl-logs/all_reduce_with_errors.txt")))
    assert s["correctness_errors"] == 21


def test_summary_without_rows():
    assert nccl.summarize(nccl.parse_output("# nothing\n")) == {"valid": False, "reason": "no data rows"}


@pytest.mark.parametrize("coll,n,factor", [("all_reduce", 8, 1.75), ("all_reduce", 2, 1.0), ("all_gather", 8, 0.875),
                                           ("reduce_scatter", 4, 0.75), ("alltoall", 16, 0.9375),
                                           ("broadcast", 8, 1.0), ("sendrecv", 2, 1.0), ("all_reduce", 1, 0.0)])
def test_busbw_factor(coll, n, factor):
    assert nccl.busbw_factor(coll, n) == pytest.approx(factor)


def test_build_command_single_node():
    argv = nccl.build_command("all_reduce", gpus_per_process=8)
    assert argv[0] == "./build/all_reduce_perf"
    assert argv[argv.index("-g") + 1] == "8" and argv[argv.index("-c") + 1] == "1"
    assert argv[argv.index("-e") + 1] == "128M"


def test_build_command_mpi():
    argv = nccl.build_command("all_gather", mpi=True, nprocs=16, hostfile="hosts", procs_per_node=8)
    assert argv[:3] == ["mpirun", "-np", "16"]
    assert "ppr:8:node" in argv and "./build/all_gather_perf_mpi" in argv
    assert argv[-1] == "1" and argv[-2] == "-g"
    assert "NCCL_IB_DISABLE" in argv  # forwarded so A/B arms apply to remote ranks


def test_build_command_rejects_unknown_collective():
    with pytest.raises(ValueError):
        nccl.build_command("allreduce_typo")


def test_build_command_mpi_requires_nprocs():
    with pytest.raises(ValueError):
        nccl.build_command("all_reduce", mpi=True)


@pytest.mark.parametrize("via,t", [("NET/IB/0/GDRDMA", "IB_GDRDMA"), ("NET/IB/1", "IB"), ("NET/Socket/0", "SOCKET"),
                                   ("P2P/CUMEM", "P2P"), ("P2P/IPC/read", "P2P"), ("SHM/direct/direct", "SHM"),
                                   ("NET/AWS Libfabric/0", "NET_PLUGIN"), ("NVLS", "NVLS"), ("weird", "UNKNOWN")])
def test_classify_transport(via, t):
    assert nccl.classify_transport(via) == t


def test_debug_log_socket_fallback():
    a = nccl.analyze_debug_log(read("nccl-logs/debug-socket-fallback.log"))
    assert a["socket_fallback"] and a["inter_node_transport"] == "SOCKET"
    assert a["ib_disabled_by_env"] and a["env"]["NCCL_IB_DISABLE"] == "1"
    assert a["network"] == "Socket"


def test_debug_log_gdrdma():
    a = nccl.analyze_debug_log(read("nccl-logs/debug-ib-gdrdma.log"))
    assert a["inter_node_transport"] == "IB_GDRDMA" and a["gpudirect_rdma"]
    assert a["nccl_version"] == "2.21.5" and a["cuda_version"] == "12.4"
    assert a["transport_counts"]["P2P"] > 0


def test_debug_log_ib_without_gdr_and_warning():
    a = nccl.analyze_debug_log(read("nccl-logs/debug-ib-no-gdr.log"))
    assert a["inter_node_transport"] == "IB" and not a["gpudirect_rdma"]
    assert any("GPU Direct RDMA Disabled" in w for w in a["warnings"])


def test_debug_log_single_node_has_no_inter_node_channels():
    a = nccl.analyze_debug_log((SCEN / "nvlink-down/nccl-debug.log").read_text())
    assert a["transport_counts"].get("IB", 0) == 0
    assert a["transport_counts"]["SHM"] > 0


def test_compare_regression():
    out = nccl.compare({"large_msg_busbw_gbs": 360, "small_msg_latency_us": 30},
                       {"large_msg_busbw_gbs": 324, "small_msg_latency_us": 45})
    assert out == {"busbw_regression_pct": 10.0, "latency_increase_pct": 50.0}


def test_scaling_efficiency_and_variation():
    assert nccl.scaling_efficiency(360, 340) == pytest.approx(0.9444, rel=1e-3)
    assert nccl.scaling_efficiency(0, 5) == 0.0
    v = nccl.node_variation({"n1": 100.0, "n2": 100.0, "n3": 70.0})
    assert v["slowest_node"] == "n3" and v["slowest_vs_mean_pct"] < -15


def test_result_from_text_pass_and_fail():
    ok = nccl.result_from_text(read("nccl-logs/all_reduce_2node_16rank.txt"), "all_reduce", EvidenceTier.SYNTHETIC,
                               debug_log=read("nccl-logs/debug-ib-gdrdma.log"))
    assert ok.status == Status.PASS and ok.metrics["transport"]["gpudirect_rdma"]
    bad = nccl.result_from_text(read("nccl-logs/all_reduce_with_errors.txt"), "all_reduce", EvidenceTier.SYNTHETIC)
    assert bad.status == Status.FAIL and "correctness" in bad.reason


def test_run_suite_skips_without_gpu():
    res = nccl.run_suite(["all_reduce", "alltoall"], gpus=0)
    assert [r.status for r in res] == [Status.SKIPPED, Status.SKIPPED]
    assert "no NVIDIA GPU" in res[0].reason and res[0].commands[0].argv


def test_run_suite_skips_without_binary(tmp_path):
    res = nccl.run_suite(["all_reduce"], build_dir=str(tmp_path), gpus=8)
    assert res[0].status == Status.SKIPPED and "not built" in res[0].reason
