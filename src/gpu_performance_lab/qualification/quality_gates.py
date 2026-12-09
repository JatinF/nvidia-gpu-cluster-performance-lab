"""Qualification gates (Module 11).

Statuses: PASS, FAIL, SKIPPED, NOT RUN.

* A gate is NOT RUN when its evidence does not exist.
* A gate is SKIPPED when evidence exists but is from a weaker tier than the
  profile requires (for example synthetic fixtures for an H100 profile), or when
  a prerequisite capability is missing.
* Only evidence at the required tier can PASS or FAIL a gate.

Overall decision: QUALIFIED only if every mandatory gate PASSes. Any FAIL ->
NOT QUALIFIED. Otherwise INCOMPLETE. A skipped hardware test never counts as a
passed qualification.

Thresholds are project acceptance criteria, not NVIDIA certification standards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..config import Profile
from ..models import EvidenceTier, GateResult, QualificationReport, Status


@dataclass
class Evidence:
    """Inputs to the gates. ``None`` means the measurement does not exist."""

    tier: EvidenceTier
    nccl: dict[str, Any] | None = None
    nccl_baseline: dict[str, Any] | None = None
    inference: dict[str, Any] | None = None
    inference_baseline: dict[str, Any] | None = None
    training: dict[str, Any] | None = None
    training_baseline: dict[str, Any] | None = None
    allocation: dict[str, Any] | None = None  # {"requested": n, "visible": m}
    oom_events: int | None = None
    ecc_new_uncorrectable: int | None = None
    checkpoint_integrity_pct: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    tiers: dict[str, EvidenceTier] = field(default_factory=dict)  # per-gate override

    def tier_for(self, gate: str) -> EvidenceTier:
        return self.tiers.get(gate, self.tier)


MANDATORY_METADATA = ("execution_mode", "hardware_inventory", "software_versions", "command", "timestamp",
                      "git_commit", "repetitions", "units")

GateFn = Callable[[Evidence, Profile], tuple[Status, Any, Any, str]]
GATES: list[tuple[str, bool, GateFn]] = []


def gate(name: str, mandatory: bool = True) -> Callable[[GateFn], GateFn]:
    def deco(fn: GateFn) -> GateFn:
        GATES.append((name, mandatory, fn))
        return fn
    return deco


def _nr(reason: str) -> tuple[Status, Any, Any, str]:
    return Status.NOT_RUN, None, None, reason


@gate("nccl_correctness")
def g_nccl_correct(e: Evidence, p: Profile):
    if not e.nccl:
        return _nr("no NCCL results")
    if not e.nccl.get("correctness_checked", True):
        return Status.FAIL, "unchecked", 0, "NCCL run had validation disabled (-c 0); correctness not established"
    errs = e.nccl.get("correctness_errors", 0)
    thr = p.thresholds.nccl_max_correctness_errors
    return (Status.PASS if errs <= thr else Status.FAIL), errs, thr, f"{errs} wrong values reported by nccl-tests"


@gate("nccl_bandwidth_regression")
def g_nccl_reg(e: Evidence, p: Profile):
    if not e.nccl:
        return _nr("no NCCL results")
    if not e.nccl_baseline:
        return _nr("no NCCL baseline to compare against")
    b, c = e.nccl_baseline["large_msg_busbw_gbs"], e.nccl["large_msg_busbw_gbs"]
    reg = round((b - c) / b * 100, 2) if b else 0.0
    thr = p.thresholds.nccl_bw_regression_pct
    return (Status.PASS if reg <= thr else Status.FAIL), reg, thr, f"busbw {c} vs baseline {b} GB/s"


@gate("nccl_expected_bandwidth", mandatory=False)
def g_nccl_expected(e: Evidence, p: Profile):
    if not e.nccl:
        return _nr("no NCCL results")
    exp = p.hardware.expected_inter_node_busbw_gbs if e.nccl.get("inter_node") else \
        p.hardware.expected_intra_node_busbw_gbs
    if not exp:
        return _nr("profile defines no expected bus bandwidth")
    frac = round(e.nccl["large_msg_busbw_gbs"] / exp, 3)
    thr = p.thresholds.min_busbw_fraction_of_expected
    return (Status.PASS if frac >= thr else Status.FAIL), frac, thr, f"fraction of expected {exp} GB/s"


@gate("inference_p95_regression")
def g_inf(e: Evidence, p: Profile):
    if not e.inference:
        return _nr("no inference results")
    if not e.inference_baseline:
        return _nr("no inference baseline")
    b, c = e.inference_baseline["e2e_p95_ms"], e.inference["e2e_p95_ms"]
    reg = round((c - b) / b * 100, 2) if b else 0.0
    thr = p.thresholds.inference_p95_regression_pct
    return (Status.PASS if reg <= thr else Status.FAIL), reg, thr, f"P95 {c} ms vs baseline {b} ms"


@gate("training_throughput_regression")
def g_train(e: Evidence, p: Profile):
    if not e.training:
        return _nr("no training results")
    if not e.training_baseline:
        return _nr("no training baseline")
    b, c = e.training_baseline["samples_per_s"], e.training["samples_per_s"]
    reg = round((b - c) / b * 100, 2) if b else 0.0
    thr = p.thresholds.training_throughput_regression_pct
    return (Status.PASS if reg <= thr else Status.FAIL), reg, thr, f"{c} vs baseline {b} samples/s"


@gate("gpu_allocation")
def g_alloc(e: Evidence, p: Profile):
    if not e.allocation:
        return _nr("no allocation record")
    req, vis = e.allocation.get("requested"), e.allocation.get("visible")
    return (Status.PASS if req == vis else Status.FAIL), vis, req, "visible GPUs vs requested"


@gate("unexpected_oom")
def g_oom(e: Evidence, p: Profile):
    if e.oom_events is None:
        return _nr("OOM events not monitored")
    thr = p.thresholds.max_unexpected_oom
    return (Status.PASS if e.oom_events <= thr else Status.FAIL), e.oom_events, thr, "OOM events during run"


@gate("uncorrectable_ecc")
def g_ecc(e: Evidence, p: Profile):
    if e.ecc_new_uncorrectable is None:
        return _nr("ECC counters not collected (needs DCGM or nvidia-smi -q before/after)")
    thr = p.thresholds.max_new_uncorrectable_ecc
    return (Status.PASS if e.ecc_new_uncorrectable <= thr else Status.FAIL), e.ecc_new_uncorrectable, thr, \
        "new uncorrectable ECC errors"


@gate("checkpoint_integrity")
def g_ckpt(e: Evidence, p: Profile):
    if e.checkpoint_integrity_pct is None:
        return _nr("no checkpoint validation")
    thr = p.thresholds.checkpoint_integrity_pct
    return (Status.PASS if e.checkpoint_integrity_pct >= thr else Status.FAIL), e.checkpoint_integrity_pct, thr, \
        "checkpoint shards verified by sha256"


@gate("evidence_completeness")
def g_meta(e: Evidence, p: Profile):
    missing = [k for k in MANDATORY_METADATA if not e.metadata.get(k)]
    return (Status.PASS if not missing else Status.FAIL), len(MANDATORY_METADATA) - len(missing), \
        len(MANDATORY_METADATA), ("missing: " + ", ".join(missing)) if missing else "all mandatory metadata present"


# Gates whose input is software-only and therefore valid at any tier.
TIER_INDEPENDENT = {"evidence_completeness"}


def evaluate(evidence: Evidence, profile: Profile) -> QualificationReport:
    results: list[GateResult] = []
    required = profile.required_tier
    for name, mandatory, fn in GATES:
        status, observed, threshold, reason = fn(evidence, profile)
        tier = evidence.tier_for(name)
        if status in (Status.PASS, Status.FAIL) and name not in TIER_INDEPENDENT and not tier.satisfies(required):
            reason = (f"evidence tier '{tier.value}' cannot qualify a '{required.value}' profile "
                      f"(logic outcome on this evidence would be {status.value}); {reason}")
            status = Status.SKIPPED
        results.append(GateResult(gate=name, status=status, mandatory=mandatory, observed=observed,
                                  threshold=threshold, reason=reason, evidence_tier=tier))
    mand = [r for r in results if r.mandatory]
    if any(r.status == Status.FAIL for r in mand):
        overall, decision = Status.FAIL, "NOT QUALIFIED"
    elif all(r.status == Status.PASS for r in mand):
        overall, decision = Status.PASS, "QUALIFIED"
    elif any(r.status == Status.SKIPPED for r in mand):
        overall, decision = Status.SKIPPED, "INCOMPLETE"
    else:
        overall, decision = Status.NOT_RUN, "INCOMPLETE"
    if decision == "QUALIFIED" and required in (EvidenceTier.SYNTHETIC, EvidenceTier.CPU):
        decision = "QUALIFIED (SOFTWARE SIMULATION ONLY)"
    notes = ["Thresholds are project acceptance criteria, not NVIDIA certification standards."]
    if not profile.hardware.verified and required not in (EvidenceTier.SYNTHETIC, EvidenceTier.CPU):
        notes.append(f"Hardware profile '{profile.name}' is UNVERIFIED: it has not been executed on the named equipment.")
    if overall != Status.PASS:
        notes.append("Skipped or not-run gates do not count as passed.")
    return QualificationReport(profile=profile.name, required_tier=required, overall=overall, decision=decision,
                               gates=results, notes=notes)
