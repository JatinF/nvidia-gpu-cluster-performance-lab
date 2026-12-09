"""Root-cause analysis: run rules, correlate, rank.

Correlation: a generic *symptom* finding (low busbw, high latency) that is
explained by a more specific finding in the same component is kept but
annotated with ``explained_by`` and ranked below its cause.

An optional LLM explainer may paraphrase the output for readers; it is not
consulted for any decision (see ``explain_with_llm``).
"""

from __future__ import annotations

from typing import Any, Callable

from ..models import Finding
from . import rules
from .correlator import EvidenceBundle

# symptom rule -> components whose specific findings can explain it
SYMPTOM_RULES: dict[str, tuple[str, ...]] = {
    "busbw_shortfall": ("network", "topology", "pcie", "gpu"),
    "collective_latency": ("network", "topology"),
    "straggler": ("gpu", "pcie"),
}


def analyze(bundle: EvidenceBundle, only_component: str | None = None) -> dict[str, Any]:
    findings: list[Finding] = []
    errors: dict[str, str] = {}
    for name, fn in rules.RULES:
        try:
            f = fn(bundle)
        except Exception as exc:  # noqa: BLE001 - a broken rule must not hide others
            errors[name] = f"{type(exc).__name__}: {exc}"
            continue
        if f and (only_component is None or f.component == only_component):
            findings.append(f)
    specific = [f for f in findings if f.rule not in SYMPTOM_RULES]
    explained: dict[str, list[str]] = {}
    for f in findings:
        if f.rule in SYMPTOM_RULES:
            causes = [s.incident_id for s in specific if s.component in SYMPTOM_RULES[f.rule]]
            if causes:
                explained[f.incident_id] = causes
                f.score -= 15
    findings.sort(key=lambda f: -f.score)
    out = [f.model_dump(mode="json") for f in findings]
    for d in out:
        if d["incident_id"] in explained:
            d["explained_by"] = explained[d["incident_id"]]
    primary = next((d for d in out if "explained_by" not in d), out[0] if out else None)
    return {
        "scenario": bundle.name,
        "evidence_tier": bundle.tier.value,
        "sources": bundle.sources,
        "finding_count": len(out),
        "primary": primary["incident_id"] if primary else None,
        "findings": out,
        "rule_errors": errors,
        "decision_basis": "deterministic rules over parsed evidence; no LLM involvement",
    }


def explain_with_llm(result: dict[str, Any], llm: Callable[[str], str] | None = None) -> str | None:
    """Optional narrative. Returns None when no LLM callable is configured.

    The callable receives only the deterministic findings; its text is presented
    as commentary and never changes statuses, severities or gate outcomes.
    """
    if llm is None:
        return None
    lines = [f"{f['incident_id']} [{f['severity']}/{f['confidence']}] {f['candidate_root_cause']}: "
             + "; ".join(f["evidence"]) for f in result.get("findings", [])]
    prompt = ("Explain these GPU cluster diagnostic findings for an infrastructure engineer. Do not add new "
              "causes or change severities.\n" + "\n".join(lines))
    return llm(prompt)
