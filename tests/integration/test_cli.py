import json

import pytest

from gpu_performance_lab.cli import main

pytestmark = pytest.mark.integration


def run(capsys, *argv):
    rc = main(list(argv))
    out = capsys.readouterr().out
    return rc, out


def test_profiles_command(capsys):
    rc, out = run(capsys, "profiles")
    assert rc == 0 and any(p["profile"] == "h100-reference" and not p["verified"] for p in json.loads(out))


def test_discover_from_fixture(capsys, tmp_path):
    out_file = tmp_path / "inv.json"
    rc, _ = run(capsys, "discover", "--from-dir", "fixtures/incident-scenarios/healthy-baseline/inventory",
                "-o", str(out_file))
    inv = json.loads(out_file.read_text())
    assert rc == 0 and inv["gpu_count"] == 8 and inv["topology_graph"]["nodes"]


def test_simulate_all_matches(capsys, tmp_path):
    rc, out = run(capsys, "simulate", "--all", "--out-dir", str(tmp_path))
    rows = json.loads(out)
    assert rc == 0 and len(rows) == 16 and all(r["match"] for r in rows)


def test_simulate_single_detail(capsys, tmp_path):
    rc, out = run(capsys, "simulate", "--scenario", "roce-pfc-storm", "--out-dir", str(tmp_path))
    d = json.loads(out)
    assert d["primary"] == "GPU-NET-004" and d["detail"]["evidence_tier"] == "synthetic_fixture"


def test_diagnose_component_nccl(capsys):
    rc, out = run(capsys, "diagnose", "--scenario", "rdma-fallback", "--component", "nccl")
    d = json.loads(out)
    assert all(f["component"] == "network" for f in d["findings"]) and d["primary"] == "GPU-NET-001"


def test_qualify_exit_codes(capsys):
    assert run(capsys, "qualify", "--scenario", "healthy-baseline")[0] == 0
    assert run(capsys, "qualify", "--scenario", "rdma-fallback")[0] == 1
    rc, out = run(capsys, "qualify", "--scenario", "healthy-baseline", "--profile", "h100-reference")
    assert rc == 2 and json.loads(out)["decision"] == "INCOMPLETE"


def test_report_all_formats(capsys, tmp_path):
    rc, out = run(capsys, "report", "--scenario", "thermal-throttle", "--format", "all", "--out-dir", str(tmp_path))
    assert rc == 0 and len(out.strip().splitlines()) == 4
    assert "GPU-THERM-001" in (tmp_path / "thermal-throttle-cpu-simulation.md").read_text()


def test_compare_files(capsys, tmp_path):
    b, c = tmp_path / "b.json", tmp_path / "c.json"
    b.write_text(json.dumps({"metrics": {"samples_per_s": 100}}))
    c.write_text(json.dumps({"metrics": {"samples_per_s": 80}}))
    rc, out = run(capsys, "compare", "--baseline", str(b), "--candidate", str(c))
    assert rc == 1 and json.loads(out)["regressions"][0]["regression_pct"] == 20.0


@pytest.mark.parametrize("target,needle", [("k8s-job", "nvidia.com/gpu"), ("k8s-pytorchjob", "PyTorchJob"),
                                           ("slurm", "#SBATCH --gres=gpu:8"), ("nccl-cmd", "mpirun -np 16")])
def test_render(capsys, target, needle):
    rc, out = run(capsys, "render", target)
    assert rc == 0 and needle in out


def test_benchmark_nccl_skips_on_cpu_host(capsys, tmp_path):
    rc, out = run(capsys, "benchmark", "--suite", "nccl", "--collective", "all_reduce", "--db", str(tmp_path / "d.db"))
    d = json.loads(out)
    from tests.conftest import has_nvidia_gpu

    if not has_nvidia_gpu():
        assert d["status"] == "SKIPPED" and rc == 0


def test_benchmark_storage_real(capsys, tmp_path):
    rc, out = run(capsys, "benchmark", "--suite", "storage", "--size-mib", "8", "--directory", str(tmp_path),
                  "--db", str(tmp_path / "d.db"))
    rows = json.loads(out)
    rows = rows if isinstance(rows, list) else [rows]
    ck = rows[0]
    assert ck["status"] == "PASS" and ck["tier"] == "cpu_measurement" and ck["metrics"]["integrity_pct"] == 100.0


def test_benchmark_inference_simulated(capsys, tmp_path):
    rc, out = run(capsys, "benchmark", "--suite", "inference", "--engine", "simulated", "--db", str(tmp_path / "d.db"))
    d = json.loads(out)
    assert d["tier"] == "synthetic_fixture" and len(d["metrics"]["sweep"]) == 7


def test_benchmark_inference_unreachable_engine_skips(capsys, tmp_path):
    rc, out = run(capsys, "benchmark", "--suite", "inference", "--engine", "vllm", "--endpoint", "http://127.0.0.1:1",
                  "--db", str(tmp_path / "d.db"))
    assert json.loads(out)["status"] == "SKIPPED"


def test_preflight_simulation(capsys):
    rc, out = run(capsys, "preflight", "--profile", "cpu-simulation")
    assert json.loads(out)["profile"] == "cpu-simulation"
