"""LLM inference benchmarking (Module 5).

Engines are interchangeable adapters behind one interface:

* ``OpenAICompatibleAdapter`` - vLLM, TensorRT-LLM (trtllm-serve), NVIDIA NIM and
  SGLang all expose an OpenAI-compatible ``/v1/completions`` streaming endpoint.
* ``TritonAdapter`` - Triton Inference Server ``generate_stream`` endpoint.
* ``SimulatedEngine`` - deterministic latency model used only for the CPU
  simulation tier. Its results are always tagged ``synthetic_fixture``.

Metrics: TTFT, TPOT (inter-token latency), end-to-end P50/P95/P99, output tok/s,
requests/s, errors/timeouts, tokens per GPU-hour and cost per million tokens.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol

import httpx

from ..models import BenchmarkResult, EvidenceTier, Status
from ..provenance import collect as collect_provenance


@dataclass
class RequestRecord:
    ok: bool
    ttft_s: float | None = None
    e2e_s: float | None = None
    output_tokens: int = 0
    prompt_tokens: int = 0
    error: str | None = None
    token_times: list[float] = field(default_factory=list)

    @property
    def tpot_s(self) -> float | None:
        if self.ttft_s is None or self.e2e_s is None or self.output_tokens < 2:
            return None
        return (self.e2e_s - self.ttft_s) / (self.output_tokens - 1)


class Engine(Protocol):
    name: str
    tier: EvidenceTier

    def stream(self, prompt: str, max_tokens: int) -> AsyncIterator[str]: ...


def percentile(values: list[float], p: float) -> float | None:
    """Linear-interpolated percentile (same convention as numpy's default)."""
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * p / 100
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return v[int(k)]
    return v[f] + (v[c] - v[f]) * (k - f)


class OpenAICompatibleAdapter:
    """Streaming client for OpenAI-compatible servers (vLLM, TRT-LLM serve, NIM)."""

    def __init__(self, base_url: str, model: str, name: str = "openai-compatible", api_key: str | None = None,
                 timeout: float = 120.0, transport: httpx.AsyncBaseTransport | None = None,
                 tier: EvidenceTier = EvidenceTier.SINGLE_GPU):
        self.name = name
        self.model = model
        self.tier = tier
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout,
                                         transport=transport)

    async def stream(self, prompt: str, max_tokens: int) -> AsyncIterator[str]:
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "stream": True,
                "temperature": 0.0, "ignore_eos": True}
        async with self._client.stream("POST", "/v1/completions", json=body) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                for ch in chunk.get("choices", []):
                    text = ch.get("text") or (ch.get("delta") or {}).get("content")
                    if text:
                        yield text

    async def aclose(self) -> None:
        await self._client.aclose()


class TritonAdapter:
    """Triton Inference Server generate_stream (SSE) adapter."""

    def __init__(self, base_url: str, model: str, timeout: float = 120.0,
                 transport: httpx.AsyncBaseTransport | None = None, tier: EvidenceTier = EvidenceTier.SINGLE_GPU):
        self.name = "triton"
        self.model = model
        self.tier = tier
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout, transport=transport)

    async def stream(self, prompt: str, max_tokens: int) -> AsyncIterator[str]:
        body = {"text_input": prompt, "max_tokens": max_tokens, "stream": True}
        async with self._client.stream("POST", f"/v2/models/{self.model}/generate_stream", json=body) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if line.startswith("data:"):
                    out = json.loads(line[5:]).get("text_output")
                    if out:
                        yield out

    async def aclose(self) -> None:
        await self._client.aclose()


class SimulatedEngine:
    """Deterministic queueing-flavoured latency model for the simulation tier only.

    TTFT grows with prefill size and with concurrency beyond ``max_batch``; TPOT
    grows mildly with batch occupancy. The parameters are illustrative, not
    measurements of any GPU.
    """

    tier = EvidenceTier.SYNTHETIC

    def __init__(self, name: str = "simulated", prefill_tok_per_s: float = 20000.0, base_tpot_s: float = 0.012,
                 max_batch: int = 32, seed: int = 7, time_scale: float = 0.0, error_rate: float = 0.0):
        self.name = name
        self.prefill = prefill_tok_per_s
        self.base_tpot = base_tpot_s
        self.max_batch = max_batch
        self.rng = random.Random(seed)
        self.time_scale = time_scale  # 0 = do not actually sleep
        self.error_rate = error_rate
        self.active = 0

    def model(self, prompt_tokens: int, output_tokens: int, concurrency: int) -> tuple[float, float]:
        occupancy = min(concurrency, self.max_batch) / self.max_batch
        queue = max(0, concurrency - self.max_batch) / self.max_batch
        jitter = 1 + self.rng.uniform(-0.05, 0.05)
        ttft = (prompt_tokens / self.prefill) * (1 + queue) * jitter + 0.015 * (1 + 2 * queue)
        tpot = self.base_tpot * (1 + 0.8 * occupancy) * jitter
        return ttft, tpot

    def simulate_request(self, prompt_tokens: int, output_tokens: int, concurrency: int) -> RequestRecord:
        if self.rng.random() < self.error_rate:
            return RequestRecord(ok=False, error="simulated timeout")
        ttft, tpot = self.model(prompt_tokens, output_tokens, concurrency)
        e2e = ttft + tpot * (output_tokens - 1)
        return RequestRecord(ok=True, ttft_s=ttft, e2e_s=e2e, output_tokens=output_tokens,
                             prompt_tokens=prompt_tokens)


async def _timed_request(engine: Any, prompt: str, max_tokens: int, timeout_s: float) -> RequestRecord:
    start = time.perf_counter()
    rec = RequestRecord(ok=False, prompt_tokens=len(prompt.split()))
    try:
        async def consume() -> None:
            async for _chunk in engine.stream(prompt, max_tokens):
                now = time.perf_counter() - start
                if rec.ttft_s is None:
                    rec.ttft_s = now
                rec.token_times.append(now)
                rec.output_tokens += 1

        await asyncio.wait_for(consume(), timeout=timeout_s)
        rec.e2e_s = time.perf_counter() - start
        rec.ok = rec.output_tokens > 0
        if not rec.ok:
            rec.error = "empty response"
    except asyncio.TimeoutError:
        rec.error = "timeout"
    except httpx.HTTPStatusError as exc:
        rec.error = f"http {exc.response.status_code}"
    except Exception as exc:  # noqa: BLE001 - record any transport failure as a request error
        rec.error = type(exc).__name__
    return rec


async def run_load(engine: Any, prompts: list[str], max_tokens: int, concurrency: int,
                   timeout_s: float = 120.0) -> tuple[list[RequestRecord], float]:
    sem = asyncio.Semaphore(concurrency)

    async def one(p: str) -> RequestRecord:
        async with sem:
            return await _timed_request(engine, p, max_tokens, timeout_s)

    t0 = time.perf_counter()
    records = await asyncio.gather(*(one(p) for p in prompts))
    return list(records), time.perf_counter() - t0


def simulate_load(engine: SimulatedEngine, num_requests: int, prompt_tokens: int, output_tokens: int,
                  concurrency: int) -> tuple[list[RequestRecord], float]:
    """Closed-loop simulation without real sleeping; wall time derived from the model."""
    recs = [engine.simulate_request(prompt_tokens, output_tokens, concurrency) for _ in range(num_requests)]
    ok = [r.e2e_s for r in recs if r.ok and r.e2e_s]
    wall = (sum(ok) / max(concurrency, 1)) if ok else 0.0
    return recs, wall


def aggregate(records: list[RequestRecord], wall_s: float, gpus: int = 1,
              cost_per_gpu_hour: float | None = None) -> dict[str, Any]:
    ok = [r for r in records if r.ok]
    ttft = [r.ttft_s for r in ok if r.ttft_s is not None]
    tpot = [r.tpot_s for r in ok if r.tpot_s is not None]
    e2e = [r.e2e_s for r in ok if r.e2e_s is not None]
    out_tokens = sum(r.output_tokens for r in ok)
    tok_s = out_tokens / wall_s if wall_s > 0 else 0.0
    m: dict[str, Any] = {
        "requests": len(records),
        "successful": len(ok),
        "errors": len(records) - len(ok),
        "timeouts": sum(1 for r in records if r.error == "timeout"),
        "error_rate": round((len(records) - len(ok)) / len(records), 4) if records else None,
        "ttft_p50_ms": _ms(percentile(ttft, 50)),
        "ttft_p95_ms": _ms(percentile(ttft, 95)),
        "ttft_p99_ms": _ms(percentile(ttft, 99)),
        "tpot_p50_ms": _ms(percentile(tpot, 50)),
        "tpot_p95_ms": _ms(percentile(tpot, 95)),
        "e2e_p50_ms": _ms(percentile(e2e, 50)),
        "e2e_p95_ms": _ms(percentile(e2e, 95)),
        "e2e_p99_ms": _ms(percentile(e2e, 99)),
        "output_tokens": out_tokens,
        "output_tokens_per_s": round(tok_s, 2),
        "requests_per_s": round(len(ok) / wall_s, 3) if wall_s > 0 else 0.0,
        "wall_s": round(wall_s, 3),
        "gpus": gpus,
        "tokens_per_gpu_hour": round(tok_s * 3600 / max(gpus, 1), 1),
    }
    if cost_per_gpu_hour and tok_s > 0:
        m["cost_per_million_tokens_usd"] = round(cost_per_gpu_hour * gpus / (tok_s * 3600) * 1e6, 4)
    return m


def _ms(v: float | None) -> float | None:
    return round(v * 1000, 3) if v is not None else None


def sweep_simulated(concurrencies: list[int], num_requests: int = 64, prompt_tokens: int = 512,
                    output_tokens: int = 128, profile: dict[str, Any] | None = None,
                    cost_per_gpu_hour: float | None = None) -> list[dict[str, Any]]:
    points = []
    for c in concurrencies:
        eng = SimulatedEngine(**(profile or {}))
        recs, wall = simulate_load(eng, num_requests, prompt_tokens, output_tokens, c)
        points.append({"concurrency": c, **aggregate(recs, wall, cost_per_gpu_hour=cost_per_gpu_hour)})
    return points


def result_from_sweep(engine: str, points: list[dict[str, Any]], tier: EvidenceTier,
                      config: dict[str, Any]) -> BenchmarkResult:
    errors = sum(p["errors"] for p in points)
    return BenchmarkResult(
        run_id=uuid.uuid4().hex[:12], suite="inference", name=engine,
        status=Status.PASS if points and errors == 0 else Status.FAIL,
        tier=tier, reason="" if errors == 0 else f"{errors} failed requests",
        metrics={"sweep": points, "best_tokens_per_s": max((p["output_tokens_per_s"] for p in points), default=0)},
        units={"latency": "ms", "throughput": "tokens/s"}, repetitions=sum(p["requests"] for p in points),
        config=config, provenance=collect_provenance(),
    )


ENGINE_PRESETS: dict[str, dict[str, Any]] = {
    "vllm": {"adapter": "openai", "default_url": "http://localhost:8000"},
    "tensorrt-llm": {"adapter": "openai", "default_url": "http://localhost:8000"},
    "nim": {"adapter": "openai", "default_url": "http://localhost:8000"},
    "triton": {"adapter": "triton", "default_url": "http://localhost:8000"},
    "simulated": {"adapter": "simulated"},
}


def endpoint_reachable(url: str, timeout: float = 2.0) -> bool:
    try:
        r = httpx.get(url.rstrip("/") + "/v1/models", timeout=timeout)
        return r.status_code < 500
    except httpx.HTTPError:
        return False
