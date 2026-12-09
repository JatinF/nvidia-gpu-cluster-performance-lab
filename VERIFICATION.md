# Verification report

Date: 2026-12-08. Build host: Windows 11 laptop, Python 3.12.10, PyTorch 2.14.1+cpu, Node 18.19.1.
No NVIDIA GPU, CUDA toolkit, RDMA NIC, Docker daemon, kubectl, Helm or Slurm on the build host.

## Summary

| Area | Result | Evidence tier |
|---|---|---|
| Automated tests | **412 passed, 5 skipped** (hardware tests, reported as NOT RUN) | software |
| Core Python coverage | **95%** (3,407 statements); CI gate set to 85% | software |
| Lint | `ruff check` clean (E, F, W, B, S rule sets) | software |
| Incident scenarios | **16/16** diagnosed with the expected primary finding | synthetic_fixture |
| `scripts/demo.sh` | completed, exit 0 (simulate, diagnose, qualify, report, CPU training, storage, NCCL skip) | mixed, labelled |
| Fixture reproducibility | regenerating fixtures yields byte-identical files (test + CI `git diff --exit-code`) | software |
| Dashboard | `tsc` + `vite build` succeed; rendered in headless Chrome, light and dark | software |
| CPU training | single process, 2-process DDP (Gloo), 2-process FSDP2 (Gloo) completed | cpu_measurement |
| CPU storage | 256 MiB checkpoint write/read, 100% sha256 integrity; DataLoader probe | cpu_measurement |
| NCCL, RDMA, fio, GDS, vLLM | **SKIPPED** with recorded reasons | none |
| GPU / multi-GPU / multi-node | **NOT RUN** | none |

Test counts by area (417 collected): inventory/topology parsers 67, NCCL 42, RDMA/fabric 22, telemetry
(DCGM/Prometheus/Nsight) 26, root-cause diagnostics 72, qualification/regression gates 39, schedulers 28,
core/execution safety 28, inference/storage/training 26, API/reporting 23, integration 21, regression 18,
hardware 5 (not run). Many tests are parametrized: one test function checked against several inputs.

## CPU measurements (`results/cpu/`)

Measured on the build host's CPU. They show that the workloads, the distributed launch, metric extraction and
evidence recording work end to end. **They say nothing about GPU performance.**

| Run | World size | Backend | Samples/s | Step time (median) | Notes |
|---|---|---|---|---|---|
| train_single_gpu (device=cpu) | 1 | - | 24.93 | 0.321 s | 7.39M params, 10 measured steps; checkpoint save/load verified |
| train_ddp `--spawn 2` | 2 | gloo | 35.25 | 0.454 s | exposed communication 44.0% of step; straggler ratio 1.006 (an earlier run: 35.59 samples/s, 31.2%) |
| train_fsdp `--spawn 2` | 2 | gloo | 18.45 | 0.867 s | FSDP2 `fully_shard`; local parameter shard 3.71M (about half the model) |
| checkpoint benchmark | - | - | - | - | 256 MiB: write 967.2 MiB/s, read 906.6 MiB/s (page cache likely; an earlier run: 596.8 / 1006.4), integrity 100% |

## Skipped and not-run items (recorded, not hidden)

| Item | Status | Reason recorded |
|---|---|---|
| NCCL all_reduce / all_gather / reduce_scatter / alltoall / broadcast / sendrecv | SKIPPED | no NVIDIA GPU detected |
| RDMA perftest | SKIPPED | perftest (ib_write_bw) not installed |
| fio | SKIPPED | fio not installed |
| GPUDirect Storage (gdsio) | SKIPPED | gdsio not installed |
| vLLM inference | SKIPPED | endpoint not reachable at http://localhost:8000 |
| Live discovery | sources `not_available` | nvidia-smi, lscpu, numactl, lspci, ibstat... absent on Windows host |
| `workloads/cuda/membw.cu` | NOT RUN | not compiled (no nvcc) |
| Hardware tests (`tests/hardware`) | NOT RUN | nvidia-smi not found |
| Helm lint, container build, Kubernetes manifests | runs in GitHub Actions | no helm/docker locally |
| H100 / H200 / Blackwell profiles | UNVERIFIED | never executed on that equipment |

Qualifying `healthy-baseline` against `h100-reference` returns `INCOMPLETE`: nine gates SKIPPED with
"evidence tier 'synthetic_fixture' cannot qualify a 'multi_node_rdma' profile". This is the intended
behaviour and is covered by tests.

## Reproduce

```bash
pip install -e ".[dev]" && pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2" && pip install "numpy>=1.24"
pytest -q --cov=gpu_performance_lab --cov-fail-under=85
gpulab simulate --all
bash scripts/demo.sh
```

## Path to hardware evidence

0. One command on a GPU host runs every tier the host supports and records what it could not: `bash scripts/run_hardware_tiers.sh` (add `PEER=<ip>` for Tier 4).
1. Tier 2: any single NVIDIA GPU. Run `pytest tests/hardware`, `nvcc workloads/cuda/membw.cu`,
   `gpulab benchmark --suite training --mode single`, vLLM against a 0.5B model, and `nsys profile`.
2. Tier 3: an 8-GPU node. `workloads/nccl/build.sh` then `gpulab benchmark --suite nccl`; DDP/FSDP scaling.
3. Tier 4: two RDMA nodes. `infrastructure/slurm/nccl-allreduce-2node.sbatch` and `nccl-ab-rdma-vs-tcp.sbatch`,
   `scripts/rdma_pairwise.sh`, then `gpulab diagnose --bundle <capture>`.

Validated runs go in `results/hardware-validated/` with their raw logs. The matching profile's `verified` flag
and expected bandwidth values are then updated from those measurements.
