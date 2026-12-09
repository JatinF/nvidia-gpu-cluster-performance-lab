"""Prometheus text-exposition parser and a small read-only HTTP query client."""

from __future__ import annotations

import re
from typing import Any

import httpx

_LINE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{(.*)\})?\s+([^\s]+)(?:\s+(\d+))?$')
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse_text(text: str) -> list[dict[str, Any]]:
    """Parse Prometheus exposition format into samples ``{name, labels, value, ts}``."""
    samples = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        labels = {k: v.replace('\\"', '"').replace("\\\\", "\\") for k, v in _LABEL.findall(m.group(3) or "")}
        raw = m.group(4)
        try:
            value = float(raw)
        except ValueError:
            continue
        samples.append({"name": m.group(1), "labels": labels, "value": value,
                        "ts": int(m.group(5)) if m.group(5) else None})
    return samples


def select(samples: list[dict[str, Any]], name: str, **labels: str) -> list[dict[str, Any]]:
    return [s for s in samples if s["name"] == name and all(s["labels"].get(k) == v for k, v in labels.items())]


class PrometheusClient:
    """Read-only client for the Prometheus HTTP API (instant and range queries)."""

    def __init__(self, base_url: str, timeout: float = 10.0, transport: httpx.BaseTransport | None = None):
        self._c = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, transport=transport)

    def query(self, promql: str) -> list[dict[str, Any]]:
        r = self._c.get("/api/v1/query", params={"query": promql})
        r.raise_for_status()
        body = r.json()
        if body.get("status") != "success":
            raise RuntimeError(f"prometheus error: {body.get('error')}")
        return [{"labels": res["metric"], "value": float(res["value"][1])} for res in body["data"]["result"]]
