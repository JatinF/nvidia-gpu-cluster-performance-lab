import httpx
import pytest

from gpu_performance_lab.telemetry import dcgm, nsight, prometheus
from tests.conftest import SCEN, read


def test_prometheus_parse_basic():
    s = prometheus.parse_text('# HELP x\nfoo{a="1",b="two"} 3.5\nbar 7 1700000000\n')
    assert s[0] == {"name": "foo", "labels": {"a": "1", "b": "two"}, "value": 3.5, "ts": None}
    assert s[1]["ts"] == 1700000000


def test_prometheus_parse_escaped_label():
    s = prometheus.parse_text('m{path="C:\\\\x",q="say \\"hi\\""} 1\n')
    assert s[0]["labels"]["q"] == 'say "hi"'


def test_prometheus_parse_skips_invalid_value():
    assert prometheus.parse_text("m{} NaNx\n") == []


def test_prometheus_special_values():
    s = prometheus.parse_text("m 1e3\nn +Inf\n")
    assert s[0]["value"] == 1000.0 and s[1]["value"] == float("inf")


def test_prometheus_select():
    s = prometheus.parse_text(read("dcgm-metrics/healthy-8gpu.prom"))
    sel = prometheus.select(s, "DCGM_FI_DEV_GPU_UTIL", gpu="3")
    assert len(sel) == 1 and sel[0]["labels"]["Hostname"] == "sim-node01"


def test_prometheus_client_query():
    def handler(req):
        assert req.url.params["query"] == "up"
        return httpx.Response(200, json={"status": "success", "data": {"result": [
            {"metric": {"job": "dcgm"}, "value": [1, "1"]}]}})

    c = prometheus.PrometheusClient("http://prom", transport=httpx.MockTransport(handler))
    assert c.query("up") == [{"labels": {"job": "dcgm"}, "value": 1.0}]


def test_prometheus_client_error():
    c = prometheus.PrometheusClient("http://prom", transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"status": "error", "error": "bad"})))
    with pytest.raises(RuntimeError):
        c.query("x")


@pytest.mark.parametrize("mask,reasons", [(0, []), (0x1, ["gpu_idle"]), (0x4, ["sw_power_cap"]),
                                          (0x60, ["sw_thermal_slowdown", "hw_thermal_slowdown"]),
                                          (0x88, ["hw_slowdown", "hw_power_brake_slowdown"])])
def test_decode_throttle(mask, reasons):
    assert dcgm.decode_throttle(mask) == reasons


def _summary(name):
    files = sorted((SCEN / name).glob("dcgm-scrape-*.prom"))
    return dcgm.summarize(dcgm.load_scrapes([f.read_text() for f in files]))


def test_dcgm_summary_healthy():
    s = _summary("healthy-baseline")
    assert s["cluster"]["gpus"] == 8 and s["cluster"]["scrapes"] == 6
    assert 90 <= s["cluster"]["util_mean_pct"] <= 96
    g = s["gpus"]["sim-node01/0"]
    assert g["xid_events"] == [] and g["ecc_dbe_new"] == 0 and g["throttle_reasons"] == []
    assert g["fb_total_mib"] == 81559


def test_dcgm_summary_thermal():
    s = _summary("thermal-throttle")
    g = s["gpus"]["sim-node01/2"]
    assert g["temp_max_c"] >= 90 and "hw_thermal_slowdown" in g["throttle_reasons"]


def test_dcgm_summary_xid_and_ecc():
    s = _summary("ecc-uncorrectable")
    assert s["gpus"]["sim-node01/1"]["xid_events"] == [48]
    assert s["gpus"]["sim-node01/1"]["ecc_dbe_new"] == 4


def test_dcgm_idle_fraction():
    s = _summary("dataloader-bottleneck")
    assert s["gpus"]["sim-node01/0"]["idle_fraction"] == pytest.approx(4 / 6, rel=1e-3)


def test_dcgm_util_spread_straggler():
    s = _summary("straggler-gpu")
    assert s["cluster"]["util_spread_pct"] > 30


def test_dcgm_ignores_unknown_metrics():
    s = dcgm.summarize(dcgm.load_scrapes(['OTHER_METRIC{gpu="0"} 1\n']))
    assert s["gpus"] == {} and s["cluster"]["util_mean_pct"] is None


def test_dcgm_legacy_throttle_field():
    s = dcgm.summarize(dcgm.load_scrapes(['DCGM_FI_DEV_CLOCK_THROTTLE_REASONS{gpu="0"} 64\n']))
    assert s["gpus"]["0"]["throttle_reasons"] == ["hw_thermal_slowdown"]


def test_xid_catalog():
    assert 79 in dcgm.HARDWARE_XIDS and 13 not in dcgm.HARDWARE_XIDS
    assert "fallen off the bus" in dcgm.XID_GUIDE[79]


def test_nsys_profile_command():
    argv = nsight.profile_command("out/training", ["python", "train.py"], duration_s=60, cuda_memory_usage=True)
    assert argv[:2] == ["nsys", "profile"] and "--trace=cuda,nvtx,osrt" in argv
    assert argv[-2:] == ["python", "train.py"] and "--duration=60" in argv


def test_nsys_stats_command():
    assert nsight.stats_command("cuda_gpu_kern_sum", "a.nsys-rep") == [
        "nsys", "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv", "--force-export=true", "a.nsys-rep"]


KERN = '''Generating SQLite file a.sqlite from a.nsys-rep
Processing [a.sqlite] with [cuda_gpu_kern_sum.py]...
"Time (%)","Total Time (ns)","Instances","Avg (ns)","Med (ns)","Min (ns)","Max (ns)","StdDev (ns)","Name"
"45.0","4500000","100","45000.0","45000.0","40000","50000","100.0","sm90_xmma_gemm_bf16bf16_bf16f32_f32_tn_n"
"35.0","3500000","200","17500.0","17000.0","15000","22000","50.0","ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevComm *)"
"20.0","2000000","400","5000.0","5000.0","4000","6000","10.0","elementwise_kernel"
'''


def test_nsys_kernel_summary_parse():
    rows = nsight.parse_kernel_summary(KERN)
    assert len(rows) == 3 and rows[1]["instances"] == 200


def test_nsys_kernel_breakdown():
    b = nsight.kernel_breakdown(nsight.parse_kernel_summary(KERN))
    assert b["nccl_fraction"] == 0.35 and b["gemm_fraction"] == 0.45
    assert b["top_kernels"][0]["name"].startswith("sm90_xmma")


def test_nsys_kernel_summary_no_header():
    assert nsight.parse_kernel_summary("nothing here") == []


def test_nsight_available_is_bool():
    assert isinstance(nsight.available(), bool)
