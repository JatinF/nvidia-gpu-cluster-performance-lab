from __future__ import annotations

import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FIX = REPO / "fixtures"
SCEN = FIX / "incident-scenarios"


def read(rel: str) -> str:
    return (FIX / rel).read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def fix() -> Path:
    return FIX


@pytest.fixture(scope="session")
def scen() -> Path:
    return SCEN


@pytest.fixture(scope="session")
def healthy_inventory():
    from gpu_performance_lab.inventory.discover import discover_from_dir

    return discover_from_dir(SCEN / "healthy-baseline" / "inventory")


def has_nvidia_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None


def pytest_collection_modifyitems(config, items):
    skip_hw = pytest.mark.skip(reason="NOT RUN: requires physical NVIDIA GPU hardware (nvidia-smi not found)")
    for item in items:
        if "hardware" in item.keywords and not has_nvidia_gpu():
            item.add_marker(skip_hw)
