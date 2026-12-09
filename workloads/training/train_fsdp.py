"""Fully Sharded Data Parallel (FSDP2, ``fully_shard``) training workload.

    torchrun --standalone --nproc-per-node=8 workloads/training/train_fsdp.py --precision bf16
    python workloads/training/train_fsdp.py --spawn 2          # local CPU/Gloo smoke run

Shards parameters, gradients and optimizer state per transformer block. On CUDA,
``--precision bf16`` uses an FSDP MixedPrecisionPolicy (bf16 params, fp32 reduce).
"""

from __future__ import annotations

import datetime
import os
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

from common import (TinyLM, build_parser, emit, peak_memory_mib, pick_device, summarize_steps,  # noqa: E402
                    sync, synthetic_batch, tier_for)


def _fully_shard():
    try:
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard  # torch >= 2.6
    except ImportError:  # pragma: no cover - older torch
        from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard  # type: ignore
    return fully_shard, MixedPrecisionPolicy


def train(rank: int, world: int, args, init_method: str | None = None) -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = pick_device(args.device, local_rank)
    backend = "nccl" if device.type == "cuda" else "gloo"
    kw = {"init_method": init_method} if init_method else {}
    dist.init_process_group(backend, rank=rank, world_size=world, timeout=datetime.timedelta(minutes=5), **kw)
    nodes = int(os.environ.get("GPULAB_NNODES", os.environ.get("SLURM_NNODES", "1")))
    fully_shard, MP = _fully_shard()
    torch.manual_seed(args.seed)
    model = TinyLM(args.vocab, args.d_model, args.layers, args.seq_len, args.grad_checkpointing).to(device)
    mp_policy = None
    if args.precision == "bf16" and device.type == "cuda":
        mp_policy = MP(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    shard_kw = {"mp_policy": mp_policy} if mp_policy else {}
    for block in model.blocks:
        fully_shard(block, **shard_kw)
    fully_shard(model, **shard_kw)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    gen = torch.Generator().manual_seed(args.seed + rank)
    loss_fn = torch.nn.CrossEntropyLoss()
    times = []
    loss = torch.tensor(0.0)
    for s in range(args.warmup + args.steps):
        sync(device)
        t0 = time.perf_counter()
        for _ in range(args.grad_accum):
            x, y = synthetic_batch(gen, args.batch_size, args.seq_len, args.vocab, device)
            loss = loss_fn(model(x).float().view(-1, args.vocab), y.reshape(-1)) / args.grad_accum
            loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        sync(device)
        if s >= args.warmup:
            times.append(time.perf_counter() - t0)
    local_params = sum(p.to_local().numel() if hasattr(p, "to_local") else p.numel() for p in model.parameters())
    if rank == 0:
        emit({
            "workload": "train_fsdp",
            "mode": "fsdp" if nodes == 1 else "multi_node_fsdp",
            "backend": backend,
            "device": device.type,
            "world_size": world,
            "nodes": nodes,
            "evidence_tier": tier_for(device, world, nodes),
            "precision": args.precision if device.type == "cuda" else "fp32(cpu)",
            "batch_size_per_rank": args.batch_size,
            "local_param_shard": local_params,
            "final_loss": round(float(loss.item()) * args.grad_accum, 4),
            "peak_memory_mib": peak_memory_mib(device),
            **summarize_steps(times, args.batch_size, args.seq_len, world, args.grad_accum),
        })
    dist.barrier()
    dist.destroy_process_group()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn_entry(rank: int, world: int, args, init_method: str) -> None:
    train(rank, world, args, init_method)


def main() -> None:
    p = build_parser(__doc__ or "")
    p.add_argument("--spawn", type=int, default=0)
    args = p.parse_args()
    os.environ.setdefault("USE_LIBUV", "0")
    if args.spawn:
        init = f"tcp://127.0.0.1:{_free_port()}"
        mp.spawn(_spawn_entry, args=(args.spawn, args, init), nprocs=args.spawn, join=True)
        return
    train(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), args)


if __name__ == "__main__":
    main()
