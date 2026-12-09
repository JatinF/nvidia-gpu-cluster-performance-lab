"""Evidence bundle: everything the rules may look at, assembled from parsed sources.

``load_bundle`` reads a capture directory (a live capture or a fixture scenario)
and runs every parser over the raw tool output it finds. Rules therefore never
see hand-written summaries, only parser output.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..benchmarks import nccl, storage
from ..inventory import discover, network
from ..models import EvidenceTier
from ..telemetry import dcgm, fabric


@dataclass
class EvidenceBundle:
    tier: EvidenceTier = EvidenceTier.SYNTHETIC
    name: str = "unnamed"
    inventory: dict[str, Any] = field(default_factory=dict)
    expected: dict[str, Any] = field(default_factory=dict)
    nccl: dict[str, Any] | None = None
    nccl_baseline: dict[str, Any] | None = None
    nccl_log: dict[str, Any] | None = None
    dcgm: dict[str, Any] | None = None
    fabric: dict[str, Any] | None = None
    ib_errors: dict[str, dict[str, int]] = field(default_factory=dict)
    training: dict[str, Any] | None = None
    training_baseline: dict[str, Any] | None = None
    inference: dict[str, Any] | None = None
    inference_baseline: dict[str, Any] | None = None
    storage: dict[str, Any] | None = None
    events: dict[str, Any] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)

    def has(self, attr: str) -> bool:
        return bool(getattr(self, attr))


def _read(base: Path, name: str) -> str | None:
    p = base / name
    return p.read_text(encoding="utf-8") if p.exists() else None


def _json(base: Path, name: str) -> Any:
    t = _read(base, name)
    return json.loads(t) if t is not None else None


def load_bundle(path: Path | str) -> EvidenceBundle:
    base = Path(path)
    meta = _json(base, "meta.json") or {}
    tier = EvidenceTier(meta.get("evidence_tier", EvidenceTier.SYNTHETIC.value))
    b = EvidenceBundle(tier=tier, name=meta.get("scenario", base.name), expected=meta.get("expected", {}),
                       events=meta.get("events", {}))
    topo_dir = base / "inventory"
    if topo_dir.exists():
        b.inventory = discover.discover_from_dir(topo_dir, tier)
        b.sources.append("inventory")
    t = _read(base, "nccl-allreduce.txt")
    if t:
        b.nccl = nccl.summarize(nccl.parse_output(t))
        b.sources.append("nccl-allreduce.txt")
    t = _read(base, "nccl-allreduce-baseline.txt")
    if t:
        b.nccl_baseline = nccl.summarize(nccl.parse_output(t))
        b.sources.append("nccl-allreduce-baseline.txt")
    t = _read(base, "nccl-debug.log")
    if t:
        b.nccl_log = nccl.analyze_debug_log(t)
        b.sources.append("nccl-debug.log")
    scrapes = sorted(base.glob("dcgm-scrape-*.prom"))
    if scrapes:
        b.dcgm = dcgm.summarize(dcgm.load_scrapes([s.read_text(encoding="utf-8") for s in scrapes]))
        b.sources.append(f"dcgm x{len(scrapes)}")
    before, after = _read(base, "ethtool-S-before.txt"), _read(base, "ethtool-S-after.txt")
    if before and after:
        interval = float(meta.get("counter_interval_s", 60))
        deltas = fabric.counter_deltas(network.parse_ethtool_stats(before), network.parse_ethtool_stats(after))
        b.fabric = fabric.congestion_assessment(deltas, interval)
        b.sources.append("ethtool -S delta")
    for f in sorted(base.glob("perfquery-*.txt")):
        errs = fabric.ib_port_errors(fabric.parse_ib_port_counters(f.read_text(encoding="utf-8")))
        b.ib_errors[f.stem.replace("perfquery-", "")] = errs
        b.sources.append(f.name)
    b.training = _json(base, "training.json")
    b.training_baseline = _json(base, "training-baseline.json")
    b.inference = _json(base, "inference.json")
    b.inference_baseline = _json(base, "inference-baseline.json")
    fio_text = _read(base, "fio-checkpoint-read.json")
    ck = _json(base, "checkpoint.json")
    if fio_text or ck:
        b.storage = {"checkpoint": ck or {}}
        if fio_text:
            b.storage["fio"] = storage.parse_fio_json(fio_text)
    for attr in ("training", "training_baseline", "inference", "inference_baseline"):
        if getattr(b, attr):
            b.sources.append(attr.replace("_", "-") + ".json")
    return b
