# GPU Cluster Performance Lab

By **Jatinder Singh**

`nvidia-gpu-cluster-performance-lab` is a GPU infrastructure qualification and performance-diagnostics framework. It covers
topology discovery, NCCL collective benchmarking, InfiniBand/RoCE/GPUDirect RDMA diagnostics, distributed
PyTorch training and LLM inference benchmarks, Kubernetes and Slurm execution, DCGM/Nsight telemetry, a
deterministic root-cause engine, PASS/FAIL/SKIPPED/NOT RUN qualification gates and customer-facing reports.

> **Independent project.** Not affiliated with, sponsored or endorsed by NVIDIA. NVIDIA product names are used
> only to identify the hardware and software the framework integrates with.

## Evidence status (read this first)

| Tier | What it proves | Status in this repository |
|---|---|---|
| 1. CPU + synthetic fixtures | Parsers, rules, gates, reports, API, dashboard, CPU DDP/FSDP | **Run.** 412 tests pass, 95% core coverage, 16/16 incident scenarios diagnosed correctly |
| 2. One physical GPU | CUDA workloads, live discovery, DCGM, inference, Nsight | **NOT RUN.** No GPU on the build host |
| 3. Multi-GPU node | Intra-node NCCL, NVLink, DDP/FSDP scaling | **NOT RUN** |
| 4. Multi-node RDMA | Inter-node NCCL, IB/RoCE, GPUDirect RDMA | **NOT RUN** |

No GPU, NCCL, InfiniBand, RoCE or Spectrum-X measurement in this repository was taken on hardware. Every
synthetic number is labelled `synthetic_fixture`; CPU runs are labelled `cpu_measurement`. The H100, H200 and
Blackwell profiles are **unverified planning profiles**. Run against synthetic evidence, they return `INCOMPLETE`
with every hardware gate `SKIPPED`, by design. See [VERIFICATION.md](VERIFICATION.md) for the exact record.

## Architecture

![System architecture](docs/diagrams/01-system-architecture.svg)

<details>
<summary>More diagrams: diagnosis pipeline, evidence tiers, topology, Kubernetes, Slurm, CI/CD, safety model</summary>

![Diagnosis pipeline](docs/diagrams/02-diagnosis-pipeline.svg)
![Evidence tiers and gates](docs/diagrams/03-evidence-tiers-and-gates.svg)
![GPU / NIC / NUMA topology](docs/diagrams/04-gpu-nic-numa-topology.svg)
![Kubernetes deployment](docs/diagrams/05-kubernetes-deployment.svg)
![Slurm deployment](docs/diagrams/06-slurm-deployment.svg)
![CI/CD pipeline](docs/diagrams/07-ci-cd-pipeline.svg)
![Safety model](docs/diagrams/08-safety-model.svg)

</details>

## Quickstart (no GPU needed)

```bash
pip install -e ".[dev]"
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2" && pip install "numpy>=1.24"   # for CPU training workloads

gpulab simulate --all                      # generate + diagnose 16 incident scenarios
gpulab diagnose --scenario rdma-fallback   # root-cause analysis with evidence and validation steps
gpulab qualify  --scenario healthy-baseline --profile h100-reference   # -> INCOMPLETE (synthetic != hardware)
gpulab report   --scenario rdma-fallback --format all                   # HTML, Markdown, JSON, CSV
gpulab benchmark --suite training --mode ddp --nproc 2                  # real CPU/Gloo DDP run
gpulab benchmark --suite nccl              # SKIPPED with a reason on hosts without GPUs
gpulab serve                               # API + dashboard on http://127.0.0.1:8080
pytest -q
```

On a GPU cluster:

```bash
gpulab discover -o inventory.json --capture capture/      # live, read-only; raw tool output saved
gpulab preflight --profile multi-node-rdma                # which suites can run here, and why not
workloads/nccl/build.sh && gpulab benchmark --suite nccl  # nccl-tests with NCCL_DEBUG=INFO transport capture
sbatch infrastructure/slurm/nccl-ab-rdma-vs-tcp.sbatch    # controlled RDMA-vs-TCP experiment
gpulab render k8s-pytorchjob --nodes 2 --gpus 8           # multi-node DDP manifest (render only)
```

## What is implemented

| # | Module | Implementation | Key files |
|---|---|---|---|
| 1 | Topology discovery | Parsers for `nvidia-smi -L/-q/topo -m/nvlink -s`, `lscpu`, `numactl`, `lspci -vv`, `ibstat`, `ibv_devinfo`, `rdma link`, `lsblk`; normalized inventory and a GPU/NIC/NUMA graph | `src/.../inventory/` |
| 2 | NCCL benchmarking | nccl-tests argv (single node and MPI), table parser (current and legacy layouts, `#wrong N/A`), busbw factors, transport detection from `NCCL_DEBUG=INFO`, regression, scaling, per-node variation | `benchmarks/nccl.py` |
| 3 | RDMA/fabric diagnostics | perftest parsers, A/B experiments with transport verification, RoCE PFC/ECN/drop classification, GID selection, IB port errors, read-only UFM and Spectrum-X adapters (unverified) | `benchmarks/rdma.py`, `telemetry/fabric.py` |
| 4 | Distributed training | Synthetic-token transformer; single, DDP, FSDP2; bf16/fp16, grad accumulation, activation checkpointing; exposed-communication estimate; straggler ratio; checkpoint timing | `workloads/training/`, `benchmarks/training.py` |
| 5 | LLM inference | Streaming adapters for OpenAI-compatible servers (vLLM, TensorRT-LLM, NIM) and Triton; TTFT/TPOT/P50/P95/P99, tokens/s, cost per million tokens; deterministic simulated engine | `benchmarks/inference.py` |
| 6 | Kubernetes | Job and PyTorchJob rendering (digest-pinned), GPU Operator and Network Operator configs, node parsing (MIG, RDMA, racks), topology-aware placement, Helm chart | `schedulers/kubernetes.py`, `infrastructure/` |
| 7 | Slurm | sbatch and gres.conf generation; sinfo/squeue/sacct parsing; GPU-hours; submission gated behind explicit approval | `schedulers/slurm.py`, `infrastructure/slurm/` |
| 8 | Observability | DCGM exporter processing (XID catalog, ECC deltas, clock-event decoding), Prometheus client, Nsight Systems command and kernel-summary analysis, Grafana dashboard, alert rules | `telemetry/`, `monitoring/` |
| 9 | Storage | Read-only fio, gdsio parsing and GDS speedup, checkpoint write/read/sha256 verification, DataLoader probe | `benchmarks/storage.py` |
| 10 | Root-cause engine | 17 deterministic rules; confidence from corroborating signals; symptom-to-cause correlation; alternatives, validation steps and remediation; optional, non-authoritative LLM narrative | `diagnostics/` |
| 11 | Qualification | 10 gates; evidence-tier enforcement; QUALIFIED, NOT QUALIFIED or INCOMPLETE | `qualification/` |
| 12 | Reports | HTML, Markdown, JSON and CSV with methodology, topology, baseline vs candidate, findings, cost, gates and limitations | `reporting/` |

Plus: a FastAPI service (privileged endpoints need a bearer token), a React/TypeScript dashboard, a SQLite
evidence store, structured JSON logging, an allowlisted read-only command runner, Docker/Compose, and CI with
lint, tests, coverage gate, fixture reproducibility, dashboard build, Helm lint, container smoke test and
dependency/secret scanning.

## Root-cause engine

```
$ gpulab diagnose --scenario rdma-fallback
GPU-NET-001  high/high  RDMA transport fallback to TCP sockets
  - NCCL log shows inter-node transport SOCKET (NET/Socket)
  - NCCL_IB_DISABLE=1 set by environment (from NCCL INFO log)
  - 8 RDMA port(s) Active/LinkUp in inventory - RDMA was available but unused
  - all_reduce large-message busbw 94.1% below baseline
  validate: ibv_devinfo / rdma link show; check NCCL_IB_DISABLE, NCCL_NET, NCCL_IB_HCA; ...
GPU-NET-003  (symptom of GPU-NET-001)  high collective latency
GPU-NET-002  (symptom of GPU-NET-001)  low NCCL bus bandwidth
```

| Scenario | Primary finding |
|---|---|
| rdma-fallback | GPU-NET-001 RDMA transport fallback |
| gdr-disabled | GPU-NET-006 GPUDirect RDMA unavailable |
| gpu-nic-numa-mismatch | GPU-TOPO-001 remote GPU-to-NIC placement |
| pcie-downtrained | GPU-PCIE-001 PCIe link below capability |
| roce-pfc-storm | GPU-NET-004 RoCE congestion / flow control |
| ib-link-degraded | GPU-NET-005 IB link down / down-trained |
| dataloader-bottleneck | GPU-UTIL-001 input pipeline bottleneck |
| straggler-gpu | GPU-UTIL-002 straggler (power-capped GPU) |
| thermal-throttle | GPU-THERM-001 thermal throttling |
| xid-errors, ecc-uncorrectable | GPU-HW-001 / GPU-HW-002 hardware fault |
| nvlink-down | GPU-NVL-001 NVLink degradation |
| inference-kv-saturation | GPU-INF-001 (+ GPU-MEM-001) |
| training-oom | GPU-MEM-001 memory pressure |
| slow-checkpoint | GPU-STOR-001 storage bottleneck |
| healthy-baseline | no findings |

## Repository layout

```
src/gpu_performance_lab/   inventory, benchmarks, schedulers, telemetry, diagnostics, qualification, reporting, api
workloads/                 training (single/DDP/FSDP), cuda (membw.cu), nccl (build.sh), inference, storage
infrastructure/            kubernetes, helm, slurm, terraform, ansible
monitoring/                prometheus, grafana, dcgm, alerts
dashboard/                 React + TypeScript (Vite)
configs/                   cpu-simulation, single-gpu, multi-gpu, multi-node-rdma, h100/h200/blackwell-reference
fixtures/                  synthetic tool outputs and 16 incident scenarios (reproducible)
results/                   synthetic/ (fixture-derived), cpu/ (measured on CPU), hardware-validated/ (empty)
tests/                     unit, integration, regression, hardware
docs/                      architecture, methodology, hardware matrix, deployment, runbooks, reports
```

## Documentation

- [Architecture](docs/architecture.md) · [Benchmark methodology](docs/benchmark-methodology.md) ·
  [Hardware requirements and support matrix](docs/hardware-requirements.md)
- [Customer reference architecture](docs/customer-reference-architecture.md) ·
  [Kubernetes deployment](docs/deployment-kubernetes.md) · [Slurm deployment](docs/deployment-slurm.md)
- [Troubleshooting runbooks](docs/troubleshooting/) · [Example reports](docs/performance-reports/)
- [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md) · [Verification report](VERIFICATION.md)

## Author

Jatinder Singh ([@JatinF](https://github.com/JatinF))

## License

MIT © 2026 Jatinder Singh. See [LICENSE](LICENSE).
