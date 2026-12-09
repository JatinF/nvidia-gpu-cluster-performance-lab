import pytest

from gpu_performance_lab.config import Profile, load_profile
from gpu_performance_lab.models import EvidenceTier, Status
from gpu_performance_lab.qualification import baseline, quality_gates, regression
from gpu_performance_lab.qualification.quality_gates import Evidence, evaluate

FULL_META = {k: True for k in quality_gates.MANDATORY_METADATA}
NCCL = {"large_msg_busbw_gbs": 350.0, "correctness_errors": 0, "correctness_checked": True, "inter_node": True}
NCCL_BASE = {"large_msg_busbw_gbs": 360.0}


def full_evidence(tier=EvidenceTier.SYNTHETIC, **kw) -> Evidence:
    e = Evidence(tier=tier, nccl=NCCL, nccl_baseline=NCCL_BASE, inference={"e2e_p95_ms": 100},
                 inference_baseline={"e2e_p95_ms": 98}, training={"samples_per_s": 99},
                 training_baseline={"samples_per_s": 100}, allocation={"requested": 8, "visible": 8}, oom_events=0,
                 ecc_new_uncorrectable=0, checkpoint_integrity_pct=100.0, metadata=dict(FULL_META))
    for k, v in kw.items():
        setattr(e, k, v)
    return e


def sim() -> Profile:
    return load_profile("cpu-simulation")


def gate(rep, name):
    return next(g for g in rep.gates if g.gate == name)


def test_all_pass_simulation_profile():
    rep = evaluate(full_evidence(), sim())
    assert rep.overall == Status.PASS and rep.decision == "QUALIFIED (SOFTWARE SIMULATION ONLY)"


def test_hardware_profile_never_passes_on_synthetic():
    rep = evaluate(full_evidence(), load_profile("h100-reference"))
    assert rep.overall == Status.SKIPPED and rep.decision == "INCOMPLETE"
    assert gate(rep, "nccl_correctness").status == Status.SKIPPED
    assert "cannot qualify" in gate(rep, "nccl_correctness").reason
    assert any("UNVERIFIED" in n for n in rep.notes)


def test_hardware_profile_never_passes_on_cpu():
    rep = evaluate(full_evidence(tier=EvidenceTier.CPU), load_profile("multi-gpu"))
    assert rep.decision != "QUALIFIED" and gate(rep, "nccl_correctness").status == Status.SKIPPED


def test_multi_node_evidence_can_qualify_multi_gpu():
    rep = evaluate(full_evidence(tier=EvidenceTier.MULTI_NODE_RDMA), load_profile("multi-gpu"))
    assert rep.overall == Status.PASS and rep.decision == "QUALIFIED"


def test_single_gpu_cannot_qualify_multi_node():
    rep = evaluate(full_evidence(tier=EvidenceTier.SINGLE_GPU), load_profile("multi-node-rdma"))
    assert rep.overall == Status.SKIPPED


def test_missing_evidence_is_not_run():
    rep = evaluate(Evidence(tier=EvidenceTier.SYNTHETIC, metadata=dict(FULL_META)), sim())
    assert gate(rep, "nccl_correctness").status == Status.NOT_RUN
    assert rep.overall == Status.NOT_RUN and rep.decision == "INCOMPLETE"


def test_fail_dominates():
    rep = evaluate(full_evidence(oom_events=1), sim())
    assert rep.overall == Status.FAIL and rep.decision == "NOT QUALIFIED"


@pytest.mark.parametrize("cand,status", [(324.0, Status.PASS), (323.0, Status.FAIL), (400.0, Status.PASS)])
def test_nccl_regression_threshold_boundary(cand, status):
    e = full_evidence(nccl={**NCCL, "large_msg_busbw_gbs": cand})
    assert gate(evaluate(e, sim()), "nccl_bandwidth_regression").status == status


def test_nccl_correctness_errors_fail():
    e = full_evidence(nccl={**NCCL, "correctness_errors": 3})
    assert gate(evaluate(e, sim()), "nccl_correctness").status == Status.FAIL


def test_nccl_unchecked_fails_correctness():
    e = full_evidence(nccl={**NCCL, "correctness_checked": False})
    g = gate(evaluate(e, sim()), "nccl_correctness")
    assert g.status == Status.FAIL and "validation disabled" in g.reason


def test_nccl_no_baseline_not_run():
    e = full_evidence(nccl_baseline=None)
    assert gate(evaluate(e, sim()), "nccl_bandwidth_regression").status == Status.NOT_RUN


@pytest.mark.parametrize("p95,status", [(107.8, Status.PASS), (108.0, Status.FAIL)])
def test_inference_p95_gate(p95, status):
    e = full_evidence(inference={"e2e_p95_ms": p95})
    assert gate(evaluate(e, sim()), "inference_p95_regression").status == status


@pytest.mark.parametrize("sps,status", [(95.0, Status.PASS), (94.9, Status.FAIL)])
def test_training_gate_5pct(sps, status):
    e = full_evidence(training={"samples_per_s": sps})
    assert gate(evaluate(e, sim()), "training_throughput_regression").status == status


def test_allocation_mismatch_fails():
    e = full_evidence(allocation={"requested": 8, "visible": 7})
    assert gate(evaluate(e, sim()), "gpu_allocation").status == Status.FAIL


def test_ecc_gate():
    assert gate(evaluate(full_evidence(ecc_new_uncorrectable=1), sim()), "uncorrectable_ecc").status == Status.FAIL
    assert gate(evaluate(full_evidence(ecc_new_uncorrectable=None), sim()),
                "uncorrectable_ecc").status == Status.NOT_RUN


def test_checkpoint_integrity_gate():
    assert gate(evaluate(full_evidence(checkpoint_integrity_pct=93.75), sim()),
                "checkpoint_integrity").status == Status.FAIL


def test_evidence_completeness_lists_missing():
    e = full_evidence(metadata={"execution_mode": "x"})
    g = gate(evaluate(e, sim()), "evidence_completeness")
    assert g.status == Status.FAIL and "git_commit" in g.reason


def test_evidence_completeness_tier_independent():
    rep = evaluate(full_evidence(), load_profile("h100-reference"))
    assert gate(rep, "evidence_completeness").status == Status.PASS


def test_expected_bandwidth_advisory():
    rep = evaluate(full_evidence(tier=EvidenceTier.MULTI_NODE_RDMA, nccl={**NCCL, "large_msg_busbw_gbs": 200}),
                   load_profile("h100-reference"))
    g = gate(rep, "nccl_expected_bandwidth")
    assert g.status == Status.FAIL and not g.mandatory


def test_expected_bandwidth_not_run_when_unknown():
    rep = evaluate(full_evidence(tier=EvidenceTier.MULTI_NODE_RDMA), load_profile("blackwell-reference"))
    assert gate(rep, "nccl_expected_bandwidth").status == Status.NOT_RUN


def test_per_gate_tier_override():
    e = full_evidence(tier=EvidenceTier.MULTI_NODE_RDMA)
    e.tiers["inference_p95_regression"] = EvidenceTier.SYNTHETIC
    rep = evaluate(e, load_profile("h100-reference"))
    assert gate(rep, "inference_p95_regression").status == Status.SKIPPED
    assert rep.decision == "INCOMPLETE"


@pytest.mark.parametrize("have,need,ok", [
    (EvidenceTier.SYNTHETIC, EvidenceTier.SYNTHETIC, True), (EvidenceTier.CPU, EvidenceTier.SYNTHETIC, False),
    (EvidenceTier.SYNTHETIC, EvidenceTier.SINGLE_GPU, False), (EvidenceTier.CPU, EvidenceTier.SINGLE_GPU, False),
    (EvidenceTier.MULTI_GPU, EvidenceTier.SINGLE_GPU, True), (EvidenceTier.SINGLE_GPU, EvidenceTier.MULTI_GPU, False),
    (EvidenceTier.MULTI_NODE_RDMA, EvidenceTier.MULTI_NODE_RDMA, True), (EvidenceTier.MULTI_GPU, EvidenceTier.CPU, False)])
def test_tier_satisfies(have, need, ok):
    assert have.satisfies(need) is ok


@pytest.mark.parametrize("metric,b,c,reg", [("large_msg_busbw_gbs", 100, 90, 10.0), ("e2e_p95_ms", 100, 120, 20.0),
                                            ("samples_per_s", 100, 110, -10.0), ("small_msg_latency_us", 0, 5, 0.0)])
def test_regression_pct_direction(metric, b, c, reg):
    assert regression.regression_pct(metric, b, c) == reg


def test_compare_metrics():
    r = regression.compare_metrics({"samples_per_s": 100, "e2e_p95_ms": 100, "other": 1},
                                   {"samples_per_s": 80, "e2e_p95_ms": 101}, thresholds={"e2e_p95_ms": 0.5})
    assert r["compared"] == 2 and {x["metric"] for x in r["regressions"]} == {"samples_per_s", "e2e_p95_ms"}


def test_baseline_roundtrip(tmp_path):
    p = baseline.save_baseline(tmp_path, "b1", EvidenceTier.MULTI_GPU, {"x": 1})
    d = baseline.load_baseline(p)
    assert d["tier"] == EvidenceTier.MULTI_GPU and d["metrics"] == {"x": 1}
    assert baseline.comparable(EvidenceTier.CPU, EvidenceTier.CPU)
    assert not baseline.comparable(EvidenceTier.SYNTHETIC, EvidenceTier.MULTI_GPU)
