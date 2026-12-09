"""Baselines: named reference results stored as JSON (results/<tier>/baselines/)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..models import EvidenceTier


def save_baseline(directory: Path, name: str, tier: EvidenceTier, metrics: dict[str, Any],
                  provenance: dict[str, Any] | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(json.dumps({"name": name, "tier": tier.value, "metrics": metrics,
                                "provenance": provenance or {}}, indent=2), encoding="utf-8")
    return path


def load_baseline(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["tier"] = EvidenceTier(data["tier"])
    return data


def comparable(baseline_tier: EvidenceTier, candidate_tier: EvidenceTier) -> bool:
    """A regression comparison is only meaningful within the same evidence tier."""
    return baseline_tier == candidate_tier
