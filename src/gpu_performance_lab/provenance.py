"""Collect run provenance: timestamp, host, git commit, tool versions."""

from __future__ import annotations

import platform
import socket
import subprocess
import sys

from .models import Provenance

from .paths import repo_root

REPO_ROOT = repo_root()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(  # noqa: S603,S607
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def collect(tool_versions: dict[str, str] | None = None) -> Provenance:
    commit = _git("rev-parse", "HEAD") or "uncommitted"
    dirty = bool(_git("status", "--porcelain"))
    versions = {"gpu_performance_lab": __import__("gpu_performance_lab").__version__}
    try:
        import torch  # type: ignore

        versions["torch"] = torch.__version__
    except Exception:  # noqa: BLE001 - optional dependency
        pass
    versions.update(tool_versions or {})
    return Provenance(
        hostname=socket.gethostname(),
        git_commit=commit,
        git_dirty=dirty,
        tool_versions=versions,
        python_version=sys.version.split()[0],
        platform=platform.platform(),
    )
