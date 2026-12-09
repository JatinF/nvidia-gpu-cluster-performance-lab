import csv
import io
import json

import pytest
from fastapi.testclient import TestClient

from gpu_performance_lab.api.app import app
from gpu_performance_lab.pipeline import run_bundle
from gpu_performance_lab.reporting import generator
from tests.conftest import SCEN


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("GPULAB_DB", str(tmp_path / "api.sqlite3"))
    monkeypatch.delenv("GPULAB_API_TOKEN", raising=False)
    return TestClient(app)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_profiles(client):
    names = {p["name"] for p in client.get("/api/profiles").json()}
    assert {"cpu-simulation", "h100-reference"} <= names


def test_scenarios_listed(client):
    data = client.get("/api/scenarios").json()
    assert len(data) == 16 and all(d["evidence_tier"] == "synthetic_fixture" for d in data)


def test_scenario_diagnosis(client):
    d = client.get("/api/scenarios/rdma-fallback/diagnosis").json()
    assert d["primary"] == "GPU-NET-001"


def test_unknown_scenario_404(client):
    assert client.get("/api/scenarios/nope/diagnosis").status_code == 404


def test_scenario_inventory_graph(client):
    d = client.get("/api/scenarios/healthy-baseline/inventory").json()
    assert d["gpu_count"] == 8 and d["topology_graph"]["edges"]


def test_scenario_nccl_series(client):
    d = client.get("/api/scenarios/rdma-fallback/nccl").json()
    assert d["transport"]["socket_fallback"]
    assert len(d["candidate"]["series"]) == 31 and d["baseline"]["summary"]["valid"]


def test_scenario_telemetry(client):
    d = client.get("/api/scenarios/thermal-throttle/telemetry").json()
    assert d["dcgm"]["cluster"]["gpus"] == 8


def test_scenario_qualification_hardware_profile(client):
    d = client.get("/api/scenarios/healthy-baseline/qualification?profile=h100-reference").json()
    assert d["decision"] == "INCOMPLETE"


def test_scenario_qualification_unknown_profile(client):
    assert client.get("/api/scenarios/healthy-baseline/qualification?profile=zzz").status_code == 404


def test_scenario_report_html_and_md(client):
    html = client.get("/api/scenarios/rdma-fallback/report").text
    assert "<html" in html and "GPU-NET-001" in html and "synthetic fixtures" in html
    md = client.get("/api/scenarios/rdma-fallback/report?fmt=md").text
    assert md.startswith("# GPU Cluster")


def test_simulated_sweep(client):
    d = client.get("/api/inference/simulated-sweep").json()
    assert d["evidence_tier"] == "synthetic_fixture" and len(d["baseline"]) == 8


def test_privileged_disabled_without_token(client):
    r = client.post("/api/benchmarks/run", json={"suite": "storage"})
    assert r.status_code == 403


def test_privileged_requires_bearer(client, monkeypatch):
    monkeypatch.setenv("GPULAB_API_TOKEN", "s3cret")
    assert client.post("/api/benchmarks/run", json={"suite": "storage"}).status_code == 401
    assert client.post("/api/benchmarks/run", json={"suite": "storage"},
                       headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_privileged_runs_with_token_and_validates(client, monkeypatch):
    monkeypatch.setenv("GPULAB_API_TOKEN", "s3cret")
    h = {"Authorization": "Bearer s3cret"}
    assert client.post("/api/benchmarks/run", json={"suite": "rm -rf"}, headers=h).status_code == 422
    r = client.post("/api/benchmarks/run", json={"suite": "inference-simulated"}, headers=h)
    assert r.status_code == 200 and r.json()["result"]["tier"] == "synthetic_fixture"
    recs = client.get("/api/records").json()
    assert recs and client.get(f"/api/records/{recs[0]['id']}").json()["kind"] == "benchmark"
    assert client.get("/api/records/99999").status_code == 404


@pytest.fixture(scope="module")
def ctx():
    return run_bundle(SCEN / "rdma-fallback", "cpu-simulation")[2]


def test_report_context_limitations(ctx):
    assert "synthetic fixtures" in ctx.limitations[0]
    assert any("nccl_bandwidth_regression" in lim for lim in ctx.limitations)


def test_report_recommendations_from_primary(ctx):
    assert ctx.recommendations and ctx.recommendations[0].startswith("[GPU-NET-001]")


def test_report_markdown_sections(ctx):
    md = generator.render_markdown(ctx)
    for i, title in enumerate(["Executive summary", "Tested configuration", "GPU and fabric topology", "Methodology",
                               "Baseline vs candidate", "Bottleneck analysis", "Recommended infrastructure changes",
                               "Cost-performance", "Qualification decision", "Known limitations"], start=1):
        assert f"## {i}. {title}" in md


def test_report_html_escapes():
    c = generator.ReportContext(title="<script>alert(1)</script>").finalize()
    assert "<script>alert" not in generator.render_html(c)


def test_report_json_and_csv(ctx):
    d = json.loads(generator.render_json(ctx))
    assert d["evidence_tier"] == "synthetic_fixture"
    rows = list(csv.DictReader(io.StringIO(generator.render_csv(ctx))))
    assert rows and all(r["evidence_tier"] == "synthetic_fixture" for r in rows)


def test_report_write_all(ctx, tmp_path):
    paths = generator.write(ctx, tmp_path, ["md", "html", "json", "csv"], stem="r")
    assert sorted(p.suffix for p in paths) == [".csv", ".html", ".json", ".md"]


def test_cpu_tier_limitation_notice():
    c = generator.ReportContext(title="t", evidence_tier="cpu_measurement").finalize()
    assert "CPU only" in c.limitations[0]


def test_pipeline_cost_section_present_for_inference():
    _d, _q, c = run_bundle(SCEN / "inference-kv-saturation", "h100-reference")
    assert "cost per million output tokens (USD)" in c.cost
