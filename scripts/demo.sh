#!/usr/bin/env bash
# Tier 1 demonstration: everything that runs without GPU hardware.
set -euo pipefail
gpulab profiles
gpulab preflight --profile h100-reference || true          # shows why hardware suites are SKIPPED
gpulab fixtures generate >/dev/null
gpulab simulate --all --out-dir results/synthetic/scenarios
gpulab diagnose --scenario rdma-fallback --component nccl
gpulab qualify --scenario healthy-baseline --profile cpu-simulation || true
gpulab qualify --scenario healthy-baseline --profile h100-reference || true   # INCOMPLETE by design
gpulab report --scenario rdma-fallback --format all --out-dir results/synthetic/reports
gpulab benchmark --suite training --mode ddp --nproc 2 --steps 10 -o results/cpu/training-ddp-2proc.json
gpulab benchmark --suite storage --size-mib 256 --dataloader -o results/cpu/storage.json
gpulab benchmark --suite nccl -o results/cpu/nccl.json                     # SKIPPED without GPUs
