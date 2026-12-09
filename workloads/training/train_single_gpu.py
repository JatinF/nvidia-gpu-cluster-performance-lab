"""Single-device training baseline (GPU if available, else CPU).

    python workloads/training/train_single_gpu.py --steps 20 --precision bf16
    nsys profile --trace=cuda,nvtx,osrt -o training-profile python workloads/training/train_single_gpu.py
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from common import (TinyLM, autocast_ctx, build_parser, emit, peak_memory_mib, pick_device,  # noqa: E402
                    summarize_steps, sync, synthetic_batch, tier_for, time_checkpoint)


def main() -> None:
    args = build_parser(__doc__ or "").parse_args()
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    model = TinyLM(args.vocab, args.d_model, args.layers, args.seq_len, args.grad_checkpointing).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    gen = torch.Generator().manual_seed(args.seed)
    scaler = torch.amp.GradScaler(enabled=args.precision == "fp16" and device.type == "cuda")
    loss_fn = torch.nn.CrossEntropyLoss()
    times: list[float] = []
    nvtx = torch.cuda.nvtx if device.type == "cuda" else None
    for step in range(args.warmup + args.steps):
        sync(device)
        t0 = time.perf_counter()
        if nvtx:
            nvtx.range_push(f"step{step}")
        for _ in range(args.grad_accum):
            x, y = synthetic_batch(gen, args.batch_size, args.seq_len, args.vocab, device)
            with autocast_ctx(device, args.precision):
                loss = loss_fn(model(x).float().view(-1, args.vocab), y.reshape(-1)) / args.grad_accum
            scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if nvtx:
            nvtx.range_pop()
        sync(device)
        if step >= args.warmup:
            times.append(time.perf_counter() - t0)
    m = {
        "workload": "train_single_gpu",
        "mode": "single",
        "device": str(device),
        "world_size": 1,
        "evidence_tier": tier_for(device, 1, 1),
        "precision": args.precision if not (device.type == "cpu" and args.precision == "fp16") else "bf16(cpu)",
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "grad_checkpointing": args.grad_checkpointing,
        "params": sum(p.numel() for p in model.parameters()),
        "final_loss": round(float(loss.item()) * args.grad_accum, 4),
        "peak_memory_mib": peak_memory_mib(device),
        **summarize_steps(times, args.batch_size, args.seq_len, 1, args.grad_accum),
    }
    if args.checkpoint:
        m.update(time_checkpoint(model))
    emit(m)


if __name__ == "__main__":
    main()
