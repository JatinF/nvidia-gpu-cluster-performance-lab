"""gpulab command-line interface.

Every command works without the dashboard. Hardware-dependent commands report
SKIPPED / NOT RUN with a reason when the hardware or tool is absent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .config import list_profiles, load_profile
from .models import EvidenceTier, Status

from .paths import repo_root

REPO = repo_root()
SCENARIO_DIR = REPO / "fixtures" / "incident-scenarios"


def _print(obj: Any, as_json: bool = True) -> None:
    if as_json:
        print(json.dumps(obj, indent=2, default=str))
    else:
        print(obj)


def _out(path: str | None, obj: Any) -> None:
    text = json.dumps(obj, indent=2, default=str)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")
        print(f"wrote {path}", file=sys.stderr)
    else:
        print(text)


# --- commands --------------------------------------------------------------------------------

def cmd_discover(a: argparse.Namespace) -> int:
    from .inventory import discover

    if a.from_dir:
        inv = discover.discover_from_dir(Path(a.from_dir))
    else:
        inv = discover.discover_live(capture_dir=Path(a.capture) if a.capture else None)
    inv["topology_graph"] = discover.topology_graph(inv)
    _out(a.output, inv)
    if not a.from_dir and inv["gpu_count"] == 0:
        print("note: no NVIDIA GPU discovered on this host; GPU sources are recorded as not_available",
              file=sys.stderr)
    return 0


def cmd_preflight(a: argparse.Namespace) -> int:
    from .schedulers.local import detect_capabilities, preflight

    prof = load_profile(a.profile)
    res = preflight(prof, detect_capabilities(nodes=a.nodes))
    _print(res)
    return 0 if res["ready"] else 3


def cmd_benchmark(a: argparse.Namespace) -> int:
    from .store import EvidenceStore

    results = []
    if a.suite == "nccl":
        from .benchmarks import nccl
        from .schedulers.local import detect_capabilities

        caps = detect_capabilities()
        results = nccl.run_suite(a.collective or None, build_dir=a.build_dir, gpus=caps["gpu_count"])
    elif a.suite == "training":
        from .benchmarks import training

        results = [training.run(a.mode, nproc=a.nproc, steps=a.steps, batch_size=a.batch_size,
                                precision=a.precision, checkpoint=True)]
    elif a.suite == "inference":
        from .benchmarks import inference

        if a.engine == "simulated":
            pts = inference.sweep_simulated([1, 2, 4, 8, 16, 32, 64], cost_per_gpu_hour=a.cost_per_gpu_hour)
            results = [inference.result_from_sweep("simulated", pts, EvidenceTier.SYNTHETIC,
                                                   {"engine": "simulated", "note": "latency model, not a GPU"})]
        else:
            url = str(a.endpoint or inference.ENGINE_PRESETS[a.engine].get("default_url") or "")
            from .models import BenchmarkResult
            from .provenance import collect

            if not inference.endpoint_reachable(url):
                results = [BenchmarkResult(run_id="na", suite="inference", name=a.engine, status=Status.SKIPPED,
                                           tier=EvidenceTier.CPU, reason=f"{a.engine} endpoint not reachable at {url}",
                                           provenance=collect())]
            else:
                results = [_run_live_inference(a, url)]
    elif a.suite == "storage":
        from .benchmarks import storage
        from .models import BenchmarkResult
        from .provenance import collect

        m = storage.checkpoint_benchmark(size_mib=a.size_mib, directory=a.directory)
        results = [BenchmarkResult(run_id=__import__("uuid").uuid4().hex[:12], suite="storage", name="checkpoint",
                                   status=Status.PASS if m["integrity_pct"] == 100 else Status.FAIL,
                                   tier=EvidenceTier.CPU, metrics=m, units={"bw": "MiB/s", "time": "s"},
                                   repetitions=1, provenance=collect())]
        if a.dataloader:
            dl = storage.dataloader_benchmark()
            results.append(BenchmarkResult(run_id=results[0].run_id, suite="storage", name="dataloader",
                                           status=Status.PASS, tier=EvidenceTier.CPU, metrics=dl, provenance=collect()))
        from .execution import tool_available

        if not tool_available("fio"):
            results.append(BenchmarkResult(run_id=results[0].run_id, suite="storage", name="fio", status=Status.SKIPPED,
                                           tier=EvidenceTier.CPU, reason="fio not installed", provenance=collect()))
        if not tool_available("gdsio"):
            results.append(BenchmarkResult(run_id=results[0].run_id, suite="storage", name="gds",
                                           status=Status.SKIPPED, tier=EvidenceTier.CPU,
                                           reason="GPUDirect Storage tools (gdsio) not installed", provenance=collect()))
    elif a.suite == "rdma":
        from .execution import tool_available
        from .models import BenchmarkResult
        from .provenance import collect

        reason = "perftest (ib_write_bw) not installed" if not tool_available("ib_write_bw") else \
            "pairwise RDMA tests need a peer host: use scripts/rdma_pairwise.sh on the cluster"
        results = [BenchmarkResult(run_id="na", suite="rdma", name="ib_write_bw", status=Status.SKIPPED,
                                   tier=EvidenceTier.CPU, reason=reason, provenance=collect())]
    store = EvidenceStore(a.db) if a.db else EvidenceStore()
    for r in results:
        store.add_result(r)
    payload = [r.model_dump(mode="json") for r in results]
    _out(a.output, payload if len(payload) > 1 else payload[0])
    return 1 if any(r.status == Status.FAIL for r in results) else 0


def _run_live_inference(a: argparse.Namespace, url: str):
    import asyncio

    from .benchmarks import inference

    eng = inference.OpenAICompatibleAdapter(url, a.model, name=a.engine) if \
        inference.ENGINE_PRESETS[a.engine]["adapter"] == "openai" else inference.TritonAdapter(url, a.model)
    prompts = [f"Write a short paragraph about GPU cluster number {i}." for i in range(a.requests)]
    points = []
    for c in a.concurrency:
        recs, wall = asyncio.run(inference.run_load(eng, prompts, a.max_tokens, c))
        points.append({"concurrency": c, **inference.aggregate(recs, wall, gpus=a.gpus,
                                                                cost_per_gpu_hour=a.cost_per_gpu_hour)})
    from .schedulers.local import detect_capabilities

    g = detect_capabilities()["gpu_count"]
    tier = EvidenceTier.SINGLE_GPU if g == 1 else EvidenceTier.MULTI_GPU if g > 1 else EvidenceTier.CPU
    return inference.result_from_sweep(a.engine, points, tier, {"engine": a.engine, "url": url, "model": a.model})


def _bundle_path(a: argparse.Namespace) -> Path:
    if getattr(a, "bundle", None):
        return Path(a.bundle)
    scen = getattr(a, "scenario", None) or "healthy-baseline"
    p = SCENARIO_DIR / scen
    if not p.exists():
        raise SystemExit(f"scenario fixture not found: {p}. Run: gpulab fixtures generate")
    return p


def cmd_diagnose(a: argparse.Namespace) -> int:
    from .diagnostics.correlator import load_bundle
    from .diagnostics.root_cause import analyze

    comp = None if a.component in (None, "all") else {"nccl": "network"}.get(a.component, a.component)
    res = analyze(load_bundle(_bundle_path(a)), only_component=comp)
    _out(a.output, res)
    return 0


def cmd_simulate(a: argparse.Namespace) -> int:
    from .diagnostics.correlator import load_bundle
    from .diagnostics.root_cause import analyze
    from .simulation.generator import SCENARIOS, generate_scenario

    names = list(SCENARIOS) if a.all else [a.scenario]
    out = []
    for n in names:
        if n not in SCENARIOS:
            raise SystemExit(f"unknown scenario {n}; known: {', '.join(SCENARIOS)}")
        d = generate_scenario(n, Path(a.out_dir))
        res = analyze(load_bundle(d))
        expected = SCENARIOS[n]["expect"]
        got = [f["incident_id"] for f in res["findings"]]
        ok = set(expected) <= set(got) and (res["primary"] in expected if expected else not got)
        out.append({"scenario": n, "evidence_tier": "synthetic_fixture", "expected": expected,
                    "primary": res["primary"], "findings": got, "match": ok})
    _print(out if a.all else {**out[0], "detail": res})
    return 0 if all(o["match"] for o in out) else 1


def cmd_compare(a: argparse.Namespace) -> int:
    from .qualification.regression import compare_metrics

    def load(x: str) -> dict[str, Any]:
        p = Path(x)
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
        else:
            from .store import EvidenceStore

            rec = (EvidenceStore(a.db) if a.db else EvidenceStore()).get(int(x))
            if not rec:
                raise SystemExit(f"no record or file: {x}")
            d = rec["payload"]
        return d.get("metrics", d)

    b, c = load(a.baseline), load(a.candidate)
    res = compare_metrics(b, c, default_threshold=a.threshold)
    _print(res)
    return 1 if res["regressions"] else 0


def cmd_qualify(a: argparse.Namespace) -> int:
    from .pipeline import run_bundle

    _diag, qual, _ctx = run_bundle(_bundle_path(a), a.profile)
    _out(a.output, qual.model_dump(mode="json"))
    return 0 if qual.decision.startswith("QUALIFIED") else 1 if qual.decision == "NOT QUALIFIED" else 2


def cmd_report(a: argparse.Namespace) -> int:
    from .pipeline import run_bundle
    from .reporting.generator import write

    _d, _q, ctx = run_bundle(_bundle_path(a), a.profile)
    fmts = ["md", "html", "json", "csv"] if a.format == "all" else [a.format]
    stem = a.stem or (Path(_bundle_path(a)).name + "-" + a.profile)
    for p in write(ctx, Path(a.out_dir), fmts, stem=stem):
        print(p)
    return 0


def cmd_fixtures(a: argparse.Namespace) -> int:
    from .simulation.generator import generate_all

    for p in generate_all(Path(a.out_dir), seed=a.seed):
        print(p)
    return 0


def cmd_render(a: argparse.Namespace) -> int:
    if a.target == "k8s-job":
        from .schedulers import kubernetes

        print(kubernetes.to_yaml(kubernetes.benchmark_job(image=a.image, suite=a.suite, gpus=a.gpus,
                                                          rdma_resource=a.rdma_resource)))
    elif a.target == "k8s-pytorchjob":
        from .schedulers import kubernetes

        print(kubernetes.to_yaml(kubernetes.pytorchjob("gpulab-train", a.image, a.nodes, a.gpus, a.mode)))
    elif a.target == "slurm":
        from .schedulers import slurm

        print(slurm.sbatch_script(nodes=a.nodes, gpus_per_node=a.gpus, partition=a.partition))
    elif a.target == "nccl-cmd":
        from .benchmarks import nccl

        argv = nccl.build_command(a.collective or "all_reduce", gpus_per_process=a.gpus, mpi=a.nodes > 1,
                                  nprocs=a.nodes * a.gpus, hostfile="hosts", procs_per_node=a.gpus)
        print(" ".join(argv))
    return 0


def cmd_profiles(a: argparse.Namespace) -> int:
    rows = []
    for n in list_profiles():
        p = load_profile(n)
        rows.append({"profile": n, "required_tier": p.required_tier.value, "verified": p.hardware.verified,
                     "description": p.description})
    _print(rows)
    return 0


def cmd_serve(a: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("gpu_performance_lab.api.app:app", host=a.host, port=a.port, log_level="warning")
    return 0


# --- parser ----------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gpulab", description="GPU cluster performance & qualification lab")
    p.add_argument("--version", action="version", version=f"gpulab {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("discover", help="discover GPU/CPU/NUMA/PCIe/NVLink/RDMA/storage inventory")
    s.add_argument("--output", "-o")
    s.add_argument("--from-dir", help="parse captured tool outputs instead of running tools")
    s.add_argument("--capture", help="also save raw tool output to this directory")
    s.set_defaults(fn=cmd_discover)

    s = sub.add_parser("preflight", help="check which suites of a profile can run here")
    s.add_argument("--profile", default="cpu-simulation")
    s.add_argument("--nodes", type=int, default=1)
    s.set_defaults(fn=cmd_preflight)

    s = sub.add_parser("benchmark", help="run a benchmark suite")
    s.add_argument("--suite", required=True, choices=["nccl", "training", "inference", "storage", "rdma"])
    s.add_argument("--collective", action="append")
    s.add_argument("--build-dir", default="./build")
    s.add_argument("--mode", default="single", choices=["single", "ddp", "fsdp"])
    s.add_argument("--nproc", type=int, default=2)
    s.add_argument("--steps", type=int, default=10)
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--precision", default="fp32", choices=["fp32", "bf16", "fp16"])
    s.add_argument("--engine", default="simulated", choices=["vllm", "tensorrt-llm", "nim", "triton", "simulated"])
    s.add_argument("--endpoint")
    s.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    s.add_argument("--requests", type=int, default=32)
    s.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    s.add_argument("--max-tokens", type=int, default=128)
    s.add_argument("--gpus", type=int, default=1)
    s.add_argument("--cost-per-gpu-hour", type=float)
    s.add_argument("--size-mib", type=int, default=256)
    s.add_argument("--directory")
    s.add_argument("--dataloader", action="store_true")
    s.add_argument("--db")
    s.add_argument("--output", "-o")
    s.set_defaults(fn=cmd_benchmark)

    for name, fn, hlp in (("diagnose", cmd_diagnose, "root-cause analysis over an evidence bundle"),
                          ("qualify", cmd_qualify, "evaluate qualification gates"),
                          ("report", cmd_report, "generate a customer report")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("--bundle", help="evidence directory (capture or fixture)")
        s.add_argument("--scenario", help="named fixture scenario under fixtures/incident-scenarios")
        if name == "diagnose":
            s.add_argument("--component", default="all",
                           choices=["all", "network", "nccl", "topology", "pcie", "gpu", "workload", "storage",
                                    "inference"])
            s.add_argument("--output", "-o")
        if name in ("qualify", "report"):
            s.add_argument("--profile", default="cpu-simulation")
        if name == "qualify":
            s.add_argument("--output", "-o")
        if name == "report":
            s.add_argument("--format", default="html", choices=["html", "md", "json", "csv", "all"])
            s.add_argument("--out-dir", default="results/synthetic/reports")
            s.add_argument("--stem")
        s.set_defaults(fn=fn)

    s = sub.add_parser("simulate", help="generate and diagnose a synthetic incident scenario")
    s.add_argument("--scenario", default="rdma-fallback")
    s.add_argument("--all", action="store_true")
    s.add_argument("--out-dir", default="results/synthetic/scenarios")
    s.set_defaults(fn=cmd_simulate)

    s = sub.add_parser("compare", help="compare baseline and candidate metrics (JSON files or store ids)")
    s.add_argument("--baseline", required=True)
    s.add_argument("--candidate", required=True)
    s.add_argument("--threshold", type=float, default=10.0)
    s.add_argument("--db")
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("fixtures", help="regenerate deterministic fixtures")
    s.add_argument("action", choices=["generate"])
    s.add_argument("--out-dir", default=str(SCENARIO_DIR))
    s.add_argument("--seed", type=int, default=20261208)
    s.set_defaults(fn=cmd_fixtures)

    s = sub.add_parser("render", help="render Kubernetes/Slurm manifests and NCCL commands (no execution)")
    s.add_argument("target", choices=["k8s-job", "k8s-pytorchjob", "slurm", "nccl-cmd"])
    s.add_argument("--image", default="ghcr.io/example/gpu-performance-lab@sha256:"
                                      "0000000000000000000000000000000000000000000000000000000000000000")
    s.add_argument("--suite", default="nccl")
    s.add_argument("--gpus", type=int, default=8)
    s.add_argument("--nodes", type=int, default=2)
    s.add_argument("--mode", default="ddp", choices=["ddp", "fsdp"])
    s.add_argument("--partition")
    s.add_argument("--collective")
    s.add_argument("--rdma-resource")
    s.set_defaults(fn=cmd_render)

    s = sub.add_parser("profiles", help="list execution profiles")
    s.set_defaults(fn=cmd_profiles)

    s = sub.add_parser("serve", help="start the local API (and dashboard if built)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    s.set_defaults(fn=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
