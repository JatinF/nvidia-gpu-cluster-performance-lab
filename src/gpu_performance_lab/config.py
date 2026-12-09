"""Execution profiles and qualification thresholds (configs/*.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from .models import EvidenceTier

from .paths import repo_root

CONFIG_DIR = repo_root() / "configs"


class Thresholds(BaseModel):
    nccl_max_correctness_errors: int = 0
    nccl_bw_regression_pct: float = 10.0
    inference_p95_regression_pct: float = 10.0
    training_throughput_regression_pct: float = 5.0
    max_unexpected_oom: int = 0
    max_new_uncorrectable_ecc: int = 0
    checkpoint_integrity_pct: float = 100.0
    min_busbw_fraction_of_expected: float = 0.80
    max_gpu_temp_c: float = 85.0
    pfc_pause_rate_warn_per_s: float = 1000.0


class HardwareExpectations(BaseModel):
    gpu_model: str | None = None
    gpus_per_node: int = 0
    nodes: int = 1
    # Expected NCCL all_reduce bus bandwidth at large message size, GB/s.
    # Reference values are configurable planning numbers, not vendor guarantees.
    expected_intra_node_busbw_gbs: float | None = None
    expected_inter_node_busbw_gbs: float | None = None
    nic_rate_gbps: int | None = None
    fabric: str | None = None  # infiniband | roce | ethernet | none
    pcie_gen: int | None = None
    nvlink: bool = False
    verified: bool = False  # True only after the profile was run on real equipment


class Profile(BaseModel):
    name: str
    description: str = ""
    required_tier: EvidenceTier = EvidenceTier.SYNTHETIC
    suites: list[str] = Field(default_factory=list)
    hardware: HardwareExpectations = Field(default_factory=HardwareExpectations)
    thresholds: Thresholds = Field(default_factory=Thresholds)
    required_capabilities: list[str] = Field(default_factory=list)
    cost_per_gpu_hour_usd: float | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


def list_profiles(config_dir: Path = CONFIG_DIR) -> list[str]:
    return sorted(p.stem for p in config_dir.glob("*.yaml"))


def load_profile(name_or_path: str, config_dir: Path = CONFIG_DIR) -> Profile:
    path = Path(name_or_path)
    if not path.suffix:
        path = config_dir / f"{name_or_path}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"profile not found: {name_or_path} (known: {', '.join(list_profiles(config_dir))})")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data.setdefault("name", path.stem)
    return Profile.model_validate(data)
