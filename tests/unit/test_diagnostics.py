import pytest

from gpu_performance_lab.diagnostics import remediation, rules
from gpu_performance_lab.diagnostics.correlator import EvidenceBundle, load_bundle
from gpu_performance_lab.diagnostics.root_cause import analyze, explain_with_llm
from gpu_performance_lab.models import Confidence, EvidenceTier
from gpu_performance_lab.simulation.generator import SCENARIOS
from tests.conftest import SCEN


@pytest.fixture(scope="module")
def results():
    return {n: analyze(load_bundle(SCEN / n)) for n in SCENARIOS}


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_scenario_expected_findings_present(results, name):
    ids = {f["incident_id"] for f in results[name]["findings"]}
    assert set(SCENARIOS[name]["expect"]) <= ids


@pytest.mark.parametrize("name", [n for n in SCENARIOS if SCENARIOS[n]["expect"]])
def test_scenario_primary_is_expected(results, name):
    assert results[name]["primary"] in SCENARIOS[name]["expect"]


def test_healthy_has_no_findings(results):
    assert results["healthy-baseline"]["findings"] == []
    assert results["healthy-baseline"]["primary"] is None


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_every_finding_is_complete(results, name):
    for f in results[name]["findings"]:
        assert f["evidence"], f
        assert f["recommended_validation"] and f["remediation"]
        assert f["alternative_explanations"]
        assert f["automatic_remediation"] is False
        assert f["evidence_type"] == "synthetic_fixture"


def test_no_rule_errors(results):
    assert all(not r["rule_errors"] for r in results.values())


def test_rdma_fallback_evidence(results):
    f = next(f for f in results["rdma-fallback"]["findings"] if f["incident_id"] == "GPU-NET-001")
    joined = " ".join(f["evidence"])
    assert "NET/Socket" in joined and "NCCL_IB_DISABLE=1" in joined and "below baseline" in joined
    assert f["confidence"] == "high" and f["severity"] == "high"


def test_symptoms_marked_explained(results):
    f = next(f for f in results["rdma-fallback"]["findings"] if f["incident_id"] == "GPU-NET-002")
    assert "GPU-NET-001" in f["explained_by"]


def test_straggler_explained_by_hardware_fault(results):
    f = next(f for f in results["xid-errors"]["findings"] if f["incident_id"] == "GPU-UTIL-002")
    assert f["explained_by"] == ["GPU-HW-001"]


def test_xid_79_is_critical_hardware(results):
    f = next(f for f in results["xid-errors"]["findings"] if f["incident_id"] == "GPU-HW-001")
    assert f["severity"] == "critical" and "fallen off the bus" in f["evidence"][0]


def test_straggler_identifies_slow_gpu(results):
    f = next(f for f in results["straggler-gpu"]["findings"] if f["incident_id"] == "GPU-UTIL-002")
    assert "sim-node01/5" in " ".join(f["evidence"]) and "sw_power_cap" in " ".join(f["evidence"])


def test_numa_finding_names_remote_gpus(results):
    f = next(f for f in results["gpu-nic-numa-mismatch"]["findings"] if f["incident_id"] == "GPU-TOPO-001")
    assert "GPU4" in f["evidence"][0] and "SYS" in f["evidence"][0]


def test_roce_finding_counts(results):
    f = next(f for f in results["roce-pfc-storm"]["findings"] if f["incident_id"] == "GPU-NET-004")
    assert f["severity"] == "high" and any("lossless" in e for e in f["evidence"])


def test_nvlink_single_node_has_no_gdr_false_positive(results):
    assert "GPU-NET-006" not in {f["incident_id"] for f in results["nvlink-down"]["findings"]}


def test_component_filter():
    r = analyze(load_bundle(SCEN / "rdma-fallback"), only_component="gpu")
    assert all(f["component"] == "gpu" for f in r["findings"])


def test_findings_sorted_by_score(results):
    for r in results.values():
        scores = [f["score"] for f in r["findings"]]
        assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("signals,conf", [(1, Confidence.LOW), (2, Confidence.MEDIUM), (3, Confidence.HIGH),
                                          (6, Confidence.HIGH)])
def test_confidence_from_signals(signals, conf):
    assert rules.confidence_from(signals) == conf


def test_empty_bundle_no_findings():
    assert analyze(EvidenceBundle())["findings"] == []


def test_rule_exception_is_isolated(monkeypatch):
    def boom(b):
        raise RuntimeError("bad rule")

    monkeypatch.setattr(rules, "RULES", [("boom", boom), *rules.RULES])
    r = analyze(load_bundle(SCEN / "rdma-fallback"))
    assert "boom" in r["rule_errors"] and r["primary"] == "GPU-NET-001"


def test_rule_requires_observed_evidence_not_config():
    # Config says IB disabled but there is no NCCL log: rule must not fire.
    b = EvidenceBundle(tier=EvidenceTier.SYNTHETIC, events={"NCCL_IB_DISABLE": "1"})
    assert rules.rdma_fallback(b) is None


def test_memory_rule_oom_only():
    f = rules.memory(EvidenceBundle(events={"oom_count": 2}))
    assert f and f.severity.value == "high" and f.confidence == Confidence.LOW


def test_thermal_rule_threshold_override():
    b = load_bundle(SCEN / "healthy-baseline")
    b.expected["max_gpu_temp_c"] = 60
    assert rules.thermal(b) is not None


def test_inference_rule_needs_baseline():
    assert rules.inference(EvidenceBundle(inference={"e2e_p95_ms": 9000})) is None


def test_remediation_catalog_covers_all_rules(results):
    for r in results.values():
        for f in r["findings"]:
            assert f["recommended_validation"]
    assert remediation.for_cause("nonexistent") == ([], [])


def test_llm_explainer_optional_and_non_authoritative(results):
    r = results["rdma-fallback"]
    assert explain_with_llm(r) is None
    captured = {}

    def fake(prompt):
        captured["p"] = prompt
        return "narrative"

    assert explain_with_llm(r, fake) == "narrative"
    assert "GPU-NET-001" in captured["p"] and "Do not add new causes" in captured["p"]
    assert r["decision_basis"].startswith("deterministic")


def test_bundle_sources_recorded():
    b = load_bundle(SCEN / "ib-link-degraded")
    assert "nccl-debug.log" in b.sources and any(s.startswith("perfquery") for s in b.sources)
    assert b.ib_errors["node01-mlx5_3"]["SymbolErrorCounter"] == 5821
