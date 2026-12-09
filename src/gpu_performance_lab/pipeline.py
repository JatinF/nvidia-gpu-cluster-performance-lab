"""End-to-end pipeline: evidence bundle -> diagnosis -> qualification -> report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import Profile, load_profile
from .diagnostics.correlator import EvidenceBundle, load_bundle
from .diagnostics.root_cause import analyze
from .models import QualificationReport
from .provenance import collect as collect_provenance
from .qualification import quality_gates
from .qualification.regression import regression_pct
from .reporting.generator import ReportContext


def evidence_from_bundle(b: EvidenceBundle) -> quality_gates.Evidence:
    ecc_new = None
    if b.dcgm:
        ecc_new = int(sum((g.get("ecc_dbe_new") or 0) for g in b.dcgm["gpus"].values()))
    ck = (b.storage or {}).get("checkpoint") or {}
    gpus = b.inventory.get("gpu_count")
    meta = {
        "execution_mode": b.tier.value,
        "hardware_inventory": bool(b.inventory.get("gpus")),
        "software_versions": bool(b.inventory.get("software")),
        "command": bool(b.nccl),
        "timestamp": True,
        "git_commit": collect_provenance().git_commit,
        "repetitions": bool(b.nccl and b.nccl.get("sizes")),
        "units": True,
    }
    return quality_gates.Evidence(
        tier=b.tier, nccl=b.nccl, nccl_baseline=b.nccl_baseline, inference=b.inference,
        inference_baseline=b.inference_baseline, training=b.training, training_baseline=b.training_baseline,
        allocation={"requested": gpus, "visible": gpus} if gpus else None,
        oom_events=b.events.get("oom_count") if "oom_count" in b.events else None,
        ecc_new_uncorrectable=ecc_new, checkpoint_integrity_pct=ck.get("integrity_pct"), metadata=meta,
    )


def _measurements(b: EvidenceBundle) -> list[dict[str, Any]]:
    rows = []

    def add(suite: str, metric: str, base: Any, cand: Any, unit: str) -> None:
        if cand is None:
            return
        change = None
        if isinstance(base, (int, float)) and isinstance(cand, (int, float)) and base:
            change = -regression_pct(metric, base, cand)
        rows.append({"suite": suite, "metric": metric, "baseline": base, "candidate": cand, "unit": unit,
                     "change_pct": change, "tier": b.tier.value})

    if b.nccl:
        nb = b.nccl_baseline or {}
        add("nccl all_reduce", "large_msg_busbw_gbs", nb.get("large_msg_busbw_gbs"), b.nccl["large_msg_busbw_gbs"],
            "GB/s")
        add("nccl all_reduce", "peak_busbw_gbs", nb.get("peak_busbw_gbs"), b.nccl["peak_busbw_gbs"], "GB/s")
        add("nccl all_reduce", "small_msg_latency_us", nb.get("small_msg_latency_us"), b.nccl["small_msg_latency_us"],
            "us")
    if b.training:
        tb = b.training_baseline or {}
        add("training", "samples_per_s", tb.get("samples_per_s"), b.training.get("samples_per_s"), "samples/s")
    if b.inference:
        ib = b.inference_baseline or {}
        add("inference", "e2e_p95_ms", ib.get("e2e_p95_ms"), b.inference.get("e2e_p95_ms"), "ms")
        add("inference", "ttft_p95_ms", ib.get("ttft_p95_ms"), b.inference.get("ttft_p95_ms"), "ms")
        add("inference", "output_tokens_per_s", ib.get("output_tokens_per_s"), b.inference.get("output_tokens_per_s"),
            "tokens/s")
    ck = (b.storage or {}).get("checkpoint") or {}
    if ck:
        add("storage", "write_mib_s", None, ck.get("write_mib_s"), "MiB/s")
    return rows


def run_bundle(path: Path | str, profile: Profile | str = "cpu-simulation", title: str | None = None
               ) -> tuple[dict[str, Any], QualificationReport, ReportContext]:
    prof = load_profile(profile) if isinstance(profile, str) else profile
    b = load_bundle(path)
    diag = analyze(b)
    qual = quality_gates.evaluate(evidence_from_bundle(b), prof)
    inv = b.inventory
    gpus = inv.get("gpus", [])
    summary = [
        f"Scenario '{b.name}' evaluated against profile '{prof.name}' (requires {prof.required_tier.value}).",
        f"Diagnostic engine produced {diag['finding_count']} finding(s); primary: {diag['primary'] or 'none'}.",
        f"Qualification decision: {qual.decision} ({qual.overall.value}).",
    ]
    primary = next((f for f in diag["findings"] if f["incident_id"] == diag["primary"]), None)
    if primary:
        summary.insert(1, f"Most likely root cause: {primary['candidate_root_cause']} "
                          f"({primary['severity']} severity, {primary['confidence']} confidence).")
    cost = {}
    if prof.cost_per_gpu_hour_usd and b.inference and b.inference.get("output_tokens_per_s"):
        tps = b.inference["output_tokens_per_s"]
        n = max(inv.get("gpu_count") or 1, 1)
        cost = {
            "assumed cost per GPU-hour (USD)": prof.cost_per_gpu_hour_usd,
            "output tokens/s (node)": tps,
            "tokens per GPU-hour": round(tps * 3600 / n),
            "cost per million output tokens (USD)": round(prof.cost_per_gpu_hour_usd * n / (tps * 3600) * 1e6, 4),
            "basis": f"evidence tier {b.tier.value}; illustrative unless tier is hardware",
        }
    ctx = ReportContext(
        title=title or f"GPU Cluster Performance & Qualification Report: {b.name}",
        profile=prof.name,
        evidence_tier=b.tier.value,
        executive_summary=summary,
        configuration={
            "Hosts": inv.get("host"),
            "GPUs per node": inv.get("gpu_count"),
            "GPU model": gpus[0]["name"] if gpus else "n/a",
            "Driver / CUDA": f"{inv.get('software', {}).get('driver_version')} / {inv.get('software', {}).get('cuda_version')}",
            "NCCL": (b.nccl_log or {}).get("nccl_version") or inv.get("software", {}).get("nccl"),
            "RDMA ports": len(inv.get("rdma_ports", [])),
            "NCCL ranks / hosts": f"{(b.nccl or {}).get('nranks')} / {len((b.nccl or {}).get('hosts') or [])}",
            "Inter-node transport (from NCCL log)": (b.nccl_log or {}).get("inter_node_transport"),
            "Evidence sources": ", ".join(b.sources),
        },
        topology={"gpus": gpus, "rdma_ports": inv.get("rdma_ports", [])},
        methodology=[
            "Inventory parsed from nvidia-smi (-L, -q, topo -m, nvlink -s), lscpu, numactl, lspci -vv, ibstat, "
            "ibv_devinfo, rdma link, lsblk.",
            "NCCL all_reduce measured with nccl-tests (8 B to 8 GiB, factor 2, 20 iterations, 5 warmup, validation on); "
            "bus bandwidth taken at the largest message size.",
            "Transport determined from NCCL_DEBUG=INFO channel lines, never from configuration.",
            "DCGM exporter scraped repeatedly during the run; deltas used for ECC/XID.",
            "Fabric congestion from ethtool -S counter deltas over a fixed interval.",
            "Diagnosis by deterministic rules; confidence = number of independent corroborating signals.",
        ],
        measurements=_measurements(b),
        findings=diag["findings"],
        cost=cost,
        qualification=qual.model_dump(mode="json"),
        provenance=collect_provenance().model_dump(),
    ).finalize()
    return diag, qual, ctx
