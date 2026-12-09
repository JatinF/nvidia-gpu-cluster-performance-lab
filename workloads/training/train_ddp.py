"""DistributedDataParallel training workload.

Launch with torchrun (single or multi node):

    torchrun --standalone --nproc-per-node=2 workloads/training/train_ddp.py --batch-size 32 --steps 200 --precision bf16
    torchrun --nnodes=2 --nproc-per-node=8 --rdzv-backend=c10d --rdzv-endpoint=$HEAD:29500 workloads/training/train_ddp.py

or without torchrun (local process spawn, useful on hosts where torchrun is unavailable):

    python workloads/training/train_ddp.py --spawn 2

Backend is NCCL on CUDA and Gloo on CPU. Communication time is estimated as the
difference between a synchronised step and a ``no_sync()`` (compute-only) step
on identical inputs, so it captures *exposed* (non-overlapped) communication.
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
from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: E402

from common import (TinyLM, autocast_ctx, build_parser, emit, peak_memory_mib, pick_device,  # noqa: E402
                    summarize_steps, sync, synthetic_batch, tier_for, time_checkpoint)


def train(rank: int, world: int, args, init_method: str | None = None) -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = pick_device(args.device, local_rank)
    backend = "nccl" if device.type == "cuda" else "gloo"
    kw = {"init_method": init_method} if init_method else {}
    dist.init_process_group(backend, rank=rank, world_size=world, timeout=datetime.timedelta(minutes=5), **kw)
    nodes = int(os.environ.get("GPULAB_NNODES", os.environ.get("SLURM_NNODES", "1")))
    torch.manual_seed(args.seed)
    model = TinyLM(args.vocab, args.d_model, args.layers, args.seq_len, args.grad_checkpointing).to(device)
    ddp = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)
    opt = torch.optim.AdamW(ddp.parameters(), lr=3e-4)
    gen = torch.Generator().manual_seed(args.seed + rank)
    loss_fn = torch.nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(enabled=args.precision == "fp16" and device.type == "cuda")

    def step(no_sync: bool) -> float:
        sync(device)
        t0 = time.perf_counter()
        for i in range(args.grad_accum):
            x, y = synthetic_batch(gen, args.batch_size, args.seq_len, args.vocab, device)
            last = i == args.grad_accum - 1
            ctx = ddp.no_sync() if (no_sync or not last) else _null()
            with ctx:
                with autocast_ctx(device, args.precision):
                    loss = loss_fn(ddp(x).float().view(-1, args.vocab), y.reshape(-1)) / args.grad_accum
                scaler.scale(loss).backward()
        if not no_sync:
            scaler.step(opt)
            scaler.update()
        opt.zero_grad(set_to_none=True)
        sync(device)
        step.loss = float(loss.item()) * args.grad_accum  # type: ignore[attr-defined]
        return time.perf_counter() - t0

    for _ in range(args.warmup):
        step(False)
    synced = [step(False) for _ in range(args.steps)]
    compute_only = [step(True) for _ in range(max(3, args.steps // 4))]

    t = torch.tensor(synced, dtype=torch.float64)
    gathered = [torch.zeros_like(t) for _ in range(world)]
    dist.all_gather(gathered, t)
    if rank == 0:
        import statistics

        per_rank_med = [statistics.median(g.tolist()) for g in gathered]
        med_sync = statistics.median(synced)
        med_comp = statistics.median(compute_only)
        m = {
            "workload": "train_ddp",
            "mode": "ddp" if nodes == 1 else "multi_node_ddp",
            "backend": backend,
            "device": device.type,
            "world_size": world,
            "nodes": nodes,
            "evidence_tier": tier_for(device, world, nodes),
            "precision": args.precision,
            "batch_size_per_rank": args.batch_size,
            "grad_accum": args.grad_accum,
            "final_loss": round(step.loss, 4),  # type: ignore[attr-defined]
            "peak_memory_mib": peak_memory_mib(device),
            "compute_only_step_s": round(med_comp, 5),
            "exposed_comm_s": round(max(med_sync - med_comp, 0.0), 5),
            "exposed_comm_fraction": round(max(med_sync - med_comp, 0.0) / med_sync, 4) if med_sync else None,
            "per_rank_step_median_s": [round(v, 5) for v in per_rank_med],
            "straggler_ratio": round(max(per_rank_med) / min(per_rank_med), 4) if min(per_rank_med) else None,
            **summarize_steps(synced, args.batch_size, args.seq_len, world, args.grad_accum),
        }
        if args.checkpoint:
            m.update(time_checkpoint(model))
        emit(m)
    dist.barrier()
    dist.destroy_process_group()


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn_entry(rank: int, world: int, args, init_method: str) -> None:
    train(rank, world, args, init_method)


def main() -> None:
    p = build_parser(__doc__ or "")
    p.add_argument("--spawn", type=int, default=0, help="spawn N local processes instead of torchrun")
    args = p.parse_args()
    if args.spawn:
        os.environ.setdefault("USE_LIBUV", "0")
        init = f"tcp://127.0.0.1:{_free_port()}"
        mp.spawn(_spawn_entry, args=(args.spawn, args, init), nprocs=args.spawn, join=True)
        return
    os.environ.setdefault("USE_LIBUV", "0")
    train(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), args)


if __name__ == "__main__":
    main()
