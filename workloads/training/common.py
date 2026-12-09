"""Shared pieces for the training workloads.

The model is a small decoder-style transformer trained on synthetic tokens, so
runs need no dataset download and are reproducible from a seed. Every workload
prints one ``GPULAB_METRICS {json}`` line that the framework parses.

Device selection: CUDA + NCCL when available, otherwise CPU + Gloo. The emitted
``evidence_tier`` says which one actually ran.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
import time
from typing import Any

import torch
import torch.nn as nn


def build_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--vocab", type=int, default=8192)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--checkpoint", action="store_true", help="time a checkpoint save/load")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return p


class Block(nn.Module):
    def __init__(self, d: int, heads: int = 4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, seq_len: int, grad_ckpt: bool = False):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d))
        self.blocks = nn.ModuleList(Block(d) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.grad_ckpt = grad_ckpt

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx) + self.pos[:, : idx.size(1)]
        for b in self.blocks:
            if self.grad_ckpt and self.training:
                from torch.utils.checkpoint import checkpoint

                x = checkpoint(b, x, use_reentrant=False)
            else:
                x = b(x)
        return self.head(self.ln(x))


def pick_device(pref: str, local_rank: int = 0) -> torch.device:
    if pref == "cuda" or (pref == "auto" and torch.cuda.is_available()):
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)
    return torch.device("cpu")


def autocast_ctx(device: torch.device, precision: str):
    if precision == "fp32":
        return torch.autocast(device_type=device.type, enabled=False)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.bfloat16  # CPU autocast supports bf16; recorded in metrics
    return torch.autocast(device_type=device.type, dtype=dtype)


def synthetic_batch(gen: torch.Generator, bs: int, seq: int, vocab: int, device: torch.device):
    x = torch.randint(0, vocab, (bs, seq + 1), generator=gen)
    x = x.to(device, non_blocking=True)
    return x[:, :-1], x[:, 1:]


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def tier_for(device: torch.device, world_size: int, nodes: int) -> str:
    if device.type == "cpu":
        return "cpu_measurement"
    if nodes > 1:
        return "multi_node_rdma" if os.environ.get("NCCL_IB_DISABLE") != "1" else "multi_gpu"
    return "single_gpu" if world_size == 1 else "multi_gpu"


def peak_memory_mib(device: torch.device) -> float | None:
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
    return None


def time_checkpoint(model: nn.Module) -> dict[str, float]:
    import hashlib

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ckpt.pt")
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        t0 = time.perf_counter()
        torch.save(state, path)
        save_s = time.perf_counter() - t0
        size = os.path.getsize(path)
        t0 = time.perf_counter()
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        load_s = time.perf_counter() - t0
        h1 = hashlib.sha256(b"".join(v.numpy().tobytes() for v in state.values())).hexdigest()
        h2 = hashlib.sha256(b"".join(loaded[k].numpy().tobytes() for k in state)).hexdigest()
    return {"checkpoint_save_s": round(save_s, 4), "checkpoint_load_s": round(load_s, 4),
            "checkpoint_bytes": size, "checkpoint_integrity_ok": h1 == h2}


def emit(metrics: dict[str, Any]) -> None:
    metrics.setdefault("torch", torch.__version__)
    metrics.setdefault("host", platform.node())
    print("GPULAB_METRICS " + json.dumps(metrics), flush=True)


def summarize_steps(step_times: list[float], bs: int, seq: int, world: int, accum: int) -> dict[str, float]:
    import statistics

    med = statistics.median(step_times)
    samples = bs * world * accum
    return {
        "step_time_median_s": round(med, 5),
        "step_time_p90_s": round(sorted(step_times)[int(0.9 * (len(step_times) - 1))], 5),
        "samples_per_s": round(samples / med, 2),
        "tokens_per_s": round(samples * seq / med, 1),
        "measured_steps": len(step_times),
    }
