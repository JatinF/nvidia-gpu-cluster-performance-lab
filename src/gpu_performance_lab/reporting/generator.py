"""Customer-facing performance reports (Module 12): HTML, Markdown, JSON, CSV.

A report is built from a ``ReportContext``. Every measurement table carries its
evidence tier, and the limitations section lists every gate that did not PASS.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from ..models import utcnow

TEMPLATES = Path(__file__).parent / "templates"


@dataclass
class ReportContext:
    title: str
    customer: str = "Reference evaluation"
    profile: str = ""
    evidence_tier: str = "synthetic_fixture"
    executive_summary: list[str] = field(default_factory=list)
    configuration: dict[str, Any] = field(default_factory=dict)
    topology: dict[str, Any] = field(default_factory=dict)
    methodology: list[str] = field(default_factory=list)
    measurements: list[dict[str, Any]] = field(default_factory=list)  # {suite, metric, baseline, candidate, unit, tier}
    findings: list[dict[str, Any]] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    cost: dict[str, Any] = field(default_factory=dict)
    qualification: dict[str, Any] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    generated: str = field(default_factory=utcnow)

    def finalize(self) -> "ReportContext":
        gates = self.qualification.get("gates", [])
        for g in gates:
            if g["status"] != "PASS":
                self.limitations.append(f"Gate '{g['gate']}' {g['status']}: {g['reason']}")
        if self.evidence_tier == "synthetic_fixture":
            self.limitations.insert(0, "All numbers in this report come from synthetic fixtures. They demonstrate "
                                       "the analysis workflow and are not GPU, NCCL or fabric measurements.")
        if self.evidence_tier == "cpu_measurement":
            self.limitations.insert(0, "Measurements were taken on CPU only; they validate software paths, not GPU "
                                       "performance.")
        seen: set[str] = set()
        recs = []
        for f in self.findings:
            if "explained_by" in f:
                continue
            for r in f.get("remediation", [])[:2]:
                if r not in seen:
                    seen.add(r)
                    recs.append(f"[{f['incident_id']}] {r}")
        self.recommendations = self.recommendations or recs
        return self


def _env() -> Environment:
    return Environment(loader=FileSystemLoader(str(TEMPLATES)), autoescape=select_autoescape(["html", "j2"]),
                       trim_blocks=True, lstrip_blocks=True)


def render_markdown(ctx: ReportContext) -> str:
    env = _env()
    env.autoescape = False
    return env.get_template("report.md.j2").render(r=ctx)


def render_html(ctx: ReportContext) -> str:
    return _env().get_template("report.html.j2").render(r=ctx)


def render_json(ctx: ReportContext) -> str:
    return json.dumps(asdict(ctx), indent=2, default=str)


def render_csv(ctx: ReportContext) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["suite", "metric", "baseline", "candidate", "unit", "change_pct", "evidence_tier"])
    for m in ctx.measurements:
        w.writerow([m.get("suite"), m.get("metric"), m.get("baseline"), m.get("candidate"), m.get("unit"),
                    m.get("change_pct"), m.get("tier", ctx.evidence_tier)])
    return buf.getvalue()


RENDERERS = {"md": render_markdown, "markdown": render_markdown, "html": render_html, "json": render_json,
             "csv": render_csv}


def write(ctx: ReportContext, out_dir: Path, formats: list[str], stem: str = "report") -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in formats:
        ext = "md" if f in ("md", "markdown") else f
        p = out_dir / f"{stem}.{ext}"
        p.write_text(RENDERERS[f](ctx), encoding="utf-8", newline="\n")
        paths.append(p)
    return paths
