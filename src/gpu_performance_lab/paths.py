"""Locate the project data directories (configs/, fixtures/, workloads/).

Order: $GPULAB_HOME, the source checkout (editable install), then the current directory.
"""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    env = os.environ.get("GPULAB_HOME")
    if env:
        return Path(env)
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "configs").is_dir():
        return checkout
    return Path.cwd()
