"""Baseline vs candidate comparison across suites."""

from __future__ import annotations

from typing import Any

# metric -> True if higher is better
DIRECTION: dict[str, bool] = {
    "large_msg_busbw_gbs": True,
    "peak_busbw_gbs": True,
    "small_msg_latency_us": False,
    "samples_per_s": True,
    "tokens_per_s": True,
    "step_time_median_s": False,
    "output_tokens_per_s": True,
    "e2e_p95_ms": False,
    "e2e_p99_ms": False,
    "ttft_p95_ms": False,
    "tpot_p50_ms": False,
    "write_mib_s": True,
    "read_mib_s": True,
}


def regression_pct(metric: str, baseline: float, candidate: float) -> float:
    """Positive number = candidate is worse than baseline, in percent."""
    if baseline == 0:
        return 0.0
    higher_better = DIRECTION.get(metric, True)
    delta = (baseline - candidate) / baseline if higher_better else (candidate - baseline) / baseline
    return round(delta * 100, 2)


def compare_metrics(baseline: dict[str, Any], candidate: dict[str, Any],
                    thresholds: dict[str, float] | None = None, default_threshold: float = 10.0) -> dict[str, Any]:
    rows = []
    for metric, higher in DIRECTION.items():
        b, c = baseline.get(metric), candidate.get(metric)
        if not isinstance(b, (int, float)) or not isinstance(c, (int, float)):
            continue
        reg = regression_pct(metric, b, c)
        thr = (thresholds or {}).get(metric, default_threshold)
        rows.append({"metric": metric, "baseline": b, "candidate": c, "regression_pct": reg, "threshold_pct": thr,
                     "higher_is_better": higher, "regressed": reg > thr})
    return {"compared": len(rows), "regressions": [r for r in rows if r["regressed"]], "rows": rows}
