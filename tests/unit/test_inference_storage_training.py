import asyncio
import json

import httpx
import pytest

from gpu_performance_lab.benchmarks import inference, storage, training
from gpu_performance_lab.models import EvidenceTier, Status
from tests.conftest import read


@pytest.mark.parametrize("vals,p,exp", [([1, 2, 3, 4], 50, 2.5), ([1, 2, 3, 4], 100, 4), ([5], 99, 5), ([], 50, None),
                                        ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95, 9.55)])
def test_percentile(vals, p, exp):
    assert inference.percentile(vals, p) == (pytest.approx(exp) if exp is not None else None)


def test_request_tpot():
    r = inference.RequestRecord(ok=True, ttft_s=0.1, e2e_s=1.1, output_tokens=11)
    assert r.tpot_s == pytest.approx(0.1)
    assert inference.RequestRecord(ok=True, ttft_s=0.1, e2e_s=0.1, output_tokens=1).tpot_s is None


def test_aggregate_metrics_and_cost():
    recs = [inference.RequestRecord(ok=True, ttft_s=0.1, e2e_s=1.0, output_tokens=100) for _ in range(9)]
    recs.append(inference.RequestRecord(ok=False, error="timeout"))
    m = inference.aggregate(recs, wall_s=3.0, gpus=1, cost_per_gpu_hour=3.6)
    assert m["successful"] == 9 and m["timeouts"] == 1 and m["error_rate"] == 0.1
    assert m["output_tokens_per_s"] == 300.0 and m["ttft_p50_ms"] == 100.0
    assert m["tokens_per_gpu_hour"] == 1_080_000.0
    assert m["cost_per_million_tokens_usd"] == pytest.approx(3.3333, rel=1e-3)


def test_simulated_engine_deterministic():
    a = inference.sweep_simulated([1, 8, 64])
    b = inference.sweep_simulated([1, 8, 64])
    assert a == b


def test_simulated_latency_grows_with_concurrency():
    pts = inference.sweep_simulated([1, 16, 128])
    assert pts[0]["ttft_p95_ms"] < pts[2]["ttft_p95_ms"]
    assert pts[0]["output_tokens_per_s"] < pts[1]["output_tokens_per_s"]


def test_simulated_errors():
    eng = inference.SimulatedEngine(error_rate=1.0)
    recs, _ = inference.simulate_load(eng, 5, 100, 10, 4)
    assert all(not r.ok for r in recs)


def test_result_from_sweep_tier_and_status():
    r = inference.result_from_sweep("simulated", inference.sweep_simulated([1]), EvidenceTier.SYNTHETIC, {})
    assert r.status == Status.PASS and r.tier == EvidenceTier.SYNTHETIC


def _sse_handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    assert body["stream"] is True
    chunks = "".join(f'data: {{"choices":[{{"text":"t{i}"}}]}}\n\n' for i in range(5)) + "data: [DONE]\n\n"
    return httpx.Response(200, text=chunks, headers={"content-type": "text/event-stream"})


def test_openai_adapter_streams_and_measures():
    eng = inference.OpenAICompatibleAdapter("http://vllm", "m", transport=httpx.MockTransport(_sse_handler))
    recs, wall = asyncio.run(inference.run_load(eng, ["p1", "p2", "p3"], 5, 2))
    assert all(r.ok and r.output_tokens == 5 and r.ttft_s is not None for r in recs)
    m = inference.aggregate(recs, wall)
    assert m["successful"] == 3 and m["output_tokens"] == 15


def test_openai_adapter_http_error_recorded():
    eng = inference.OpenAICompatibleAdapter("http://x", "m", transport=httpx.MockTransport(
        lambda r: httpx.Response(503)))
    recs, _ = asyncio.run(inference.run_load(eng, ["p"], 5, 1))
    assert not recs[0].ok and recs[0].error == "http 503"


def test_triton_adapter():
    def h(req):
        assert req.url.path == "/v2/models/llm/generate_stream"
        return httpx.Response(200, text='data: {"text_output":"a"}\n\ndata: {"text_output":"b"}\n\n')

    eng = inference.TritonAdapter("http://t", "llm", transport=httpx.MockTransport(h))
    recs, _ = asyncio.run(inference.run_load(eng, ["p"], 5, 1))
    assert recs[0].output_tokens == 2


def test_engine_presets_and_unreachable():
    assert set(inference.ENGINE_PRESETS) >= {"vllm", "tensorrt-llm", "nim", "triton"}
    assert inference.endpoint_reachable("http://127.0.0.1:1", timeout=0.2) is False


def test_fio_command_read_only():
    argv = storage.fio_command("/benchmark-data/testfile")
    assert "--readonly" in argv and "--direct=1" in argv and "--output-format=json" in argv


def test_fio_command_write_refused():
    with pytest.raises(PermissionError):
        storage.fio_command("/data/x", rw="randwrite")
    assert "--readonly" not in storage.fio_command("/data/x", rw="write", allow_write=True)


def test_parse_fio_json():
    r = storage.parse_fio_json(read("storage/fio-read-slow.json"))
    j = r["jobs"][0]
    assert j["read"]["bw_mib_s"] == 230.0 and j["read"]["clat_p99_us"] == 89000.0
    assert "write" not in j and r["fio_version"] == "fio-3.36"


def test_parse_fio_json_with_preamble():
    r = storage.parse_fio_json("fio: warning\n" + read("storage/fio-read-slow.json"))
    assert r["jobs"][0]["name"] == "checkpoint-read"


def test_gdsio_parse_and_speedup():
    rows = storage.parse_gdsio(read("storage/gdsio.txt"))
    assert rows[0]["xfer_type"] == "GPUD" and rows[0]["throughput_gib_s"] == pytest.approx(24.812345)
    assert storage.gds_speedup(rows) == pytest.approx(2.252, rel=1e-3)
    assert storage.gds_speedup(rows[:1]) is None


def test_gdsio_command_defaults_to_read():
    argv = storage.gdsio_command("/mnt/gds")
    assert argv[argv.index("-I") + 1] == "0"


def test_checkpoint_benchmark_real(tmp_path):
    m = storage.checkpoint_benchmark(size_mib=8, shards=2, directory=str(tmp_path))
    assert m["integrity_pct"] == 100.0 and m["bytes"] == 8 * 2**20 and m["write_mib_s"] > 0


def test_dataloader_benchmark():
    pytest.importorskip("torch")
    m = storage.dataloader_benchmark(num_samples=64, sample_kib=4, batch_size=16)
    assert m["samples"] == 64 and m["samples_per_s"] > 0


def test_training_parse_metrics():
    out = "noise\nGPULAB_METRICS {\"samples_per_s\": 10}\n"
    assert training.parse_metrics(out) == {"samples_per_s": 10}
    assert training.parse_metrics("nothing") is None


def test_training_build_command_modes():
    single = training.build_command("single", steps=3)
    assert single[1].endswith("train_single_gpu.py") and "--steps" in single
    ddp = training.build_command("ddp", nproc=2)
    assert "--spawn" in ddp
    multi = training.build_command("fsdp", nproc=8, nnodes=2, rdzv_endpoint="head:29500")
    assert multi[0] == "torchrun" and "--nnodes=2" in multi and "--rdzv-endpoint=head:29500" in multi
    with pytest.raises(ValueError):
        training.build_command("pipeline")


def test_training_scaling_and_regression():
    s = training.scaling_efficiency({"samples_per_s": 100}, {"samples_per_s": 760, "world_size": 8})
    assert s["scaling_efficiency"] == 0.95 and s["speedup"] == 7.6
    assert training.scaling_efficiency({}, {})["scaling_efficiency"] is None
    assert training.throughput_regression_pct({"samples_per_s": 100}, {"samples_per_s": 93}) == 7.0
