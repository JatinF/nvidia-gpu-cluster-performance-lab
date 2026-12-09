"""Core evidence models shared by every module.

The two enums here are the integrity backbone of the project:

* ``Status`` - the only four outcomes a check may have. A check that did not run
  is never PASS.
* ``EvidenceTier`` - where a number came from. Synthetic fixtures and CPU
  measurements are never presented as GPU or fabric measurements.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Status(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    SKIPPED = "SKIPPED"
    NOT_RUN = "NOT RUN"


class EvidenceTier(str, Enum):
    """Ordered from weakest to strongest evidence."""

    SYNTHETIC = "synthetic_fixture"
    CPU = "cpu_measurement"
    SINGLE_GPU = "single_gpu"
    MULTI_GPU = "multi_gpu"
    MULTI_NODE_RDMA = "multi_node_rdma"

    @property
    def rank(self) -> int:
        return list(EvidenceTier).index(self)

    def satisfies(self, required: "EvidenceTier") -> bool:
        """Synthetic evidence only satisfies a synthetic requirement; CPU only CPU.

        Hardware tiers satisfy themselves and any weaker *hardware* tier. A
        multi-node run is real multi-GPU evidence, but a CPU run is never GPU
        evidence and a fixture is never a measurement.
        """
        if required in (EvidenceTier.SYNTHETIC, EvidenceTier.CPU):
            return self == required
        if self in (EvidenceTier.SYNTHETIC, EvidenceTier.CPU):
            return False
        return self.rank >= required.rank


class Severity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Confidence(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Provenance(BaseModel):
    timestamp: str = Field(default_factory=utcnow)
    hostname: str = ""
    git_commit: str = "unknown"
    git_dirty: bool = False
    tool_versions: dict[str, str] = Field(default_factory=dict)
    python_version: str = ""
    platform: str = ""


class CommandRecord(BaseModel):
    argv: list[str]
    returncode: int | None = None
    duration_s: float | None = None
    stdout_path: str | None = None
    timed_out: bool = False
    env_overrides: dict[str, str] = Field(default_factory=dict)


class BenchmarkResult(BaseModel):
    """A single benchmark execution, measured or not."""

    run_id: str
    suite: str
    name: str
    status: Status
    tier: EvidenceTier
    reason: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)
    units: dict[str, str] = Field(default_factory=dict)
    repetitions: int = 0
    config: dict[str, Any] = Field(default_factory=dict)
    commands: list[CommandRecord] = Field(default_factory=list)
    raw_log: str | None = None
    provenance: Provenance = Field(default_factory=Provenance)

    @property
    def measured(self) -> bool:
        return self.status in (Status.PASS, Status.FAIL)


class Finding(BaseModel):
    """A root-cause hypothesis grounded in deterministic evidence."""

    incident_id: str
    rule: str
    evidence_type: EvidenceTier
    severity: Severity
    symptom: str
    candidate_root_cause: str
    confidence: Confidence
    evidence: list[str]
    alternative_explanations: list[str] = Field(default_factory=list)
    recommended_validation: list[str] = Field(default_factory=list)
    remediation: list[str] = Field(default_factory=list)
    automatic_remediation: bool = False
    component: str = "general"
    score: float = 0.0


class GateResult(BaseModel):
    gate: str
    status: Status
    mandatory: bool = True
    observed: Any = None
    threshold: Any = None
    reason: str = ""
    evidence_tier: EvidenceTier | None = None


class QualificationReport(BaseModel):
    profile: str
    required_tier: EvidenceTier
    overall: Status
    decision: str
    gates: list[GateResult]
    generated: str = Field(default_factory=utcnow)
    notes: list[str] = Field(default_factory=list)
