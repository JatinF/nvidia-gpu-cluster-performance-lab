"""FastAPI service.

Read-only endpoints serve inventory, scenarios, diagnoses, qualification and
reports. Endpoints that *execute* benchmarks are privileged: they are disabled
unless ``GPULAB_API_TOKEN`` is set and the request presents it as a bearer
token. There is no unauthenticated path to command execution.
"""

from __future__ import annotations

import hmac
import os
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__
from ..config import list_profiles, load_profile
from ..diagnostics.correlator import load_bundle
from ..diagnostics.root_cause import analyze
from ..inventory import discover
from ..pipeline import run_bundle
from ..reporting.generator import render_html, render_markdown
from ..simulation.generator import SCENARIOS
from ..store import EvidenceStore

from ..paths import repo_root

REPO = repo_root()
SCENARIO_DIR = Path(os.environ.get("GPULAB_SCENARIO_DIR", REPO / "fixtures" / "incident-scenarios"))
DASHBOARD_DIST = REPO / "dashboard" / "dist"

app = FastAPI(title="GPU Cluster Performance Lab API", version=__version__,
              description="Independent project; not affiliated with NVIDIA.")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"])


def get_store() -> EvidenceStore:
    return EvidenceStore(os.environ.get("GPULAB_DB", str(REPO / "results" / "gpulab.sqlite3")))


def require_token(authorization: str | None = Header(default=None)) -> None:
    expected = os.environ.get("GPULAB_API_TOKEN")
    if not expected:
        raise HTTPException(status_code=403, detail="privileged endpoints disabled: GPULAB_API_TOKEN not configured")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="bearer token required")
    if not hmac.compare_digest(authorization[7:], expected):
        raise HTTPException(status_code=401, detail="invalid token")


def _scenario_path(name: str) -> Path:
    if name not in SCENARIOS:
        raise HTTPException(404, f"unknown scenario {name}")
    p = SCENARIO_DIR / name
    if not p.exists():
        raise HTTPException(404, "fixture not generated: run `gpulab fixtures generate`")
    return p


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "version": __version__}


@app.get("/api/profiles")
def profiles() -> list[dict[str, Any]]:
    out = []
    for n in list_profiles():
        p = load_profile(n)
        out.append({"name": n, "description": p.description, "required_tier": p.required_tier.value,
                    "verified": p.hardware.verified, "suites": p.suites})
    return out


@app.get("/api/scenarios")
def scenarios() -> list[dict[str, Any]]:
    return [{"name": n, "title": s["title"], "expected_findings": s["expect"], "evidence_tier": "synthetic_fixture",
             "generated": (SCENARIO_DIR / n).exists()} for n, s in SCENARIOS.items()]


@app.get("/api/scenarios/{name}/inventory")
def scenario_inventory(name: str) -> dict[str, Any]:
    inv = discover.discover_from_dir(_scenario_path(name) / "inventory")
    inv["topology_graph"] = discover.topology_graph(inv)
    return inv


@app.get("/api/scenarios/{name}/diagnosis")
def scenario_diagnosis(name: str, component: str | None = None) -> dict[str, Any]:
    return analyze(load_bundle(_scenario_path(name)), only_component=component)


@app.get("/api/scenarios/{name}/nccl")
def scenario_nccl(name: str) -> dict[str, Any]:
    from ..benchmarks import nccl

    base = _scenario_path(name)
    out: dict[str, Any] = {"evidence_tier": "synthetic_fixture"}
    for key, fname in (("candidate", "nccl-allreduce.txt"), ("baseline", "nccl-allreduce-baseline.txt")):
        f = base / fname
        if f.exists():
            parsed = nccl.parse_output(f.read_text(encoding="utf-8"))
            out[key] = {"summary": nccl.summarize(parsed),
                        "series": [{"size_bytes": r["size_bytes"], "busbw_gbs": r["oop_busbw_gbs"],
                                    "time_us": r["oop_time_us"]} for r in parsed["rows"]]}
    log = base / "nccl-debug.log"
    if log.exists():
        out["transport"] = nccl.analyze_debug_log(log.read_text(encoding="utf-8"))
    return out


@app.get("/api/scenarios/{name}/telemetry")
def scenario_telemetry(name: str) -> dict[str, Any]:
    b = load_bundle(_scenario_path(name))
    return {"evidence_tier": b.tier.value, "dcgm": b.dcgm, "fabric": b.fabric}


@app.get("/api/scenarios/{name}/qualification")
def scenario_qualification(name: str, profile: str = "cpu-simulation") -> dict[str, Any]:
    try:
        _d, q, _c = run_bundle(_scenario_path(name), profile)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return q.model_dump(mode="json")


@app.get("/api/scenarios/{name}/report", response_class=HTMLResponse)
def scenario_report(name: str, profile: str = "cpu-simulation", fmt: str = "html"):
    _d, _q, ctx = run_bundle(_scenario_path(name), profile)
    if fmt == "md":
        return PlainTextResponse(render_markdown(ctx), media_type="text/markdown")
    return HTMLResponse(render_html(ctx))


@app.get("/api/records")
def records(kind: str | None = None, limit: int = 100, store: EvidenceStore = Depends(get_store)):
    return store.list(kind, min(limit, 500))


@app.get("/api/records/{record_id}")
def record(record_id: int, store: EvidenceStore = Depends(get_store)):
    r = store.get(record_id)
    if not r:
        raise HTTPException(404, "not found")
    return r


class BenchmarkRequest(BaseModel):
    suite: str = Field(pattern="^(training|storage|inference-simulated)$")
    mode: str = Field(default="single", pattern="^(single|ddp|fsdp)$")
    nproc: int = Field(default=2, ge=1, le=8)
    steps: int = Field(default=5, ge=1, le=200)


@app.post("/api/benchmarks/run", dependencies=[Depends(require_token)])
def run_benchmark(req: BenchmarkRequest, store: EvidenceStore = Depends(get_store)) -> dict[str, Any]:
    """Privileged: executes an allowlisted, bounded benchmark."""
    if req.suite == "training":
        from ..benchmarks import training

        r = training.run(req.mode, nproc=req.nproc, steps=req.steps, timeout=900)
    elif req.suite == "storage":
        from ..benchmarks import storage
        from ..models import BenchmarkResult, EvidenceTier, Status
        from ..provenance import collect

        m = storage.checkpoint_benchmark(size_mib=128)
        r = BenchmarkResult(run_id=__import__("uuid").uuid4().hex[:12], suite="storage", name="checkpoint",
                            status=Status.PASS if m["integrity_pct"] == 100 else Status.FAIL, tier=EvidenceTier.CPU,
                            metrics=m, provenance=collect())
    else:
        from ..benchmarks import inference
        from ..models import EvidenceTier

        pts = inference.sweep_simulated([1, 4, 16, 64])
        r = inference.result_from_sweep("simulated", pts, EvidenceTier.SYNTHETIC, {"engine": "simulated"})
    rid = store.add_result(r)
    return {"record_id": rid, "result": r.model_dump(mode="json")}


@app.get("/api/inference/simulated-sweep")
def simulated_sweep() -> dict[str, Any]:
    from ..benchmarks import inference

    concs = [1, 2, 4, 8, 16, 32, 64, 128]
    baseline = inference.sweep_simulated(concs)
    optimized = inference.sweep_simulated(concs, profile={"max_batch": 64, "base_tpot_s": 0.009})
    return {"evidence_tier": "synthetic_fixture", "note": "latency model output, not GPU measurements",
            "baseline": baseline, "optimized": optimized}


if DASHBOARD_DIST.exists():
    app.mount("/", StaticFiles(directory=DASHBOARD_DIST, html=True), name="dashboard")
