"""Regression tests: fixtures are reproducible and diagnoses do not drift silently."""

import filecmp
import json
from pathlib import Path

import pytest

from gpu_performance_lab.diagnostics.correlator import load_bundle
from gpu_performance_lab.diagnostics.root_cause import analyze
from gpu_performance_lab.simulation.generator import SCENARIOS, generate_all
from tests.conftest import SCEN

pytestmark = pytest.mark.regression
FROZEN = Path(__file__).parent / "frozen_findings.json"


def _snapshot() -> dict:
    out = {}
    for n in SCENARIOS:
        r = analyze(load_bundle(SCEN / n))
        out[n] = {"primary": r["primary"],
                  "findings": [[f["incident_id"], f["severity"], f["confidence"]] for f in r["findings"]]}
    return out


def test_fixture_generation_is_deterministic(tmp_path):
    generate_all(tmp_path)
    for n in SCENARIOS:
        cmp = filecmp.dircmp(SCEN / n, tmp_path / n)
        assert not cmp.diff_files and not cmp.left_only and not cmp.right_only, n
        sub = filecmp.dircmp(SCEN / n / "inventory", tmp_path / n / "inventory")
        assert not sub.diff_files, n


def test_findings_match_frozen_snapshot():
    snap = _snapshot()
    if not FROZEN.exists():  # first run writes the snapshot; commit it
        FROZEN.write_text(json.dumps(snap, indent=2, sort_keys=True))
    assert snap == json.loads(FROZEN.read_text())


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_scenario_metadata_labels_synthetic(name):
    meta = json.loads((SCEN / name / "meta.json").read_text())
    assert meta["evidence_tier"] == "synthetic_fixture" and "SYNTHETIC" in meta["notice"]
