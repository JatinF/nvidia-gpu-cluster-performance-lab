# GPU Cluster Performance & Qualification Report: healthy-baseline

| | |
|---|---|
| Customer / scope | Reference evaluation |
| Profile | cpu-simulation |
| Evidence tier | **synthetic_fixture** |
| Qualification decision | **QUALIFIED (SOFTWARE SIMULATION ONLY)** (PASS) |
| Generated | 2026-12-09T01:42:17+00:00 |
| Git commit | uncommitted |

## 1. Executive summary

- Scenario 'healthy-baseline' evaluated against profile 'cpu-simulation' (requires synthetic_fixture).
- Diagnostic engine produced 0 finding(s); primary: none.
- Qualification decision: QUALIFIED (SOFTWARE SIMULATION ONLY) (PASS).

## 2. Tested configuration

| Item | Value |
|---|---|
| Hosts | sim-node01 |
| GPUs per node | 8 |
| GPU model | NVIDIA H100 80GB HBM3 |
| Driver / CUDA | 550.90.07 / 12.4 |
| NCCL | 2.21.5 |
| RDMA ports | 8 |
| NCCL ranks / hosts | 16 / 2 |
| Inter-node transport (from NCCL log) | IB_GDRDMA |
| Evidence sources | inventory, nccl-allreduce.txt, nccl-allreduce-baseline.txt, nccl-debug.log, dcgm x6, ethtool -S delta, training.json, training-baseline.json, inference.json, inference-baseline.json |

## 3. GPU and fabric topology

| GPU | Model | NUMA | Nearest NIC | Path | PCIe | NVLink active |
|---|---|---|---|---|---|---|
| 0 | NVIDIA H100 80GB HBM3 | 0 | mlx5_0 | PIX | Gen5 x16 | 18 |
| 1 | NVIDIA H100 80GB HBM3 | 0 | mlx5_1 | PIX | Gen5 x16 | 18 |
| 2 | NVIDIA H100 80GB HBM3 | 0 | mlx5_2 | PIX | Gen5 x16 | 18 |
| 3 | NVIDIA H100 80GB HBM3 | 0 | mlx5_3 | PIX | Gen5 x16 | 18 |
| 4 | NVIDIA H100 80GB HBM3 | 1 | mlx5_4 | PIX | Gen5 x16 | 18 |
| 5 | NVIDIA H100 80GB HBM3 | 1 | mlx5_5 | PIX | Gen5 x16 | 18 |
| 6 | NVIDIA H100 80GB HBM3 | 1 | mlx5_6 | PIX | Gen5 x16 | 18 |
| 7 | NVIDIA H100 80GB HBM3 | 1 | mlx5_7 | PIX | Gen5 x16 | 18 |

| RDMA device | State | Rate (Gb/s) | Link layer |
|---|---|---|---|
| mlx5_0/1 | Active / LinkUp | 400 | InfiniBand |
| mlx5_1/1 | Active / LinkUp | 400 | InfiniBand |
| mlx5_2/1 | Active / LinkUp | 400 | InfiniBand |
| mlx5_3/1 | Active / LinkUp | 400 | InfiniBand |
| mlx5_4/1 | Active / LinkUp | 400 | InfiniBand |
| mlx5_5/1 | Active / LinkUp | 400 | InfiniBand |
| mlx5_6/1 | Active / LinkUp | 400 | InfiniBand |
| mlx5_7/1 | Active / LinkUp | 400 | InfiniBand |

## 4. Methodology

- Inventory parsed from nvidia-smi (-L, -q, topo -m, nvlink -s), lscpu, numactl, lspci -vv, ibstat, ibv_devinfo, rdma link, lsblk.
- NCCL all_reduce measured with nccl-tests (8 B to 8 GiB, factor 2, 20 iterations, 5 warmup, validation on); bus bandwidth taken at the largest message size.
- Transport determined from NCCL_DEBUG=INFO channel lines, never from configuration.
- DCGM exporter scraped repeatedly during the run; deltas used for ECC/XID.
- Fabric congestion from ethtool -S counter deltas over a fixed interval.
- Diagnosis by deterministic rules; confidence = number of independent corroborating signals.

## 5. Baseline vs candidate measurements

| Suite | Metric | Baseline | Candidate | Unit | Change % | Evidence tier |
|---|---|---|---|---|---|---|
| nccl all_reduce | large_msg_busbw_gbs | 362.55 | 360.35 | GB/s | -0.61 | synthetic_fixture |
| nccl all_reduce | peak_busbw_gbs | 364.46 | 362.42 | GB/s | -0.56 | synthetic_fixture |
| nccl all_reduce | small_msg_latency_us | 31.88 | 31.69 | us | 0.6 | synthetic_fixture |
| training | samples_per_s | 1852.0 | 1840.0 | samples/s | -0.65 | synthetic_fixture |
| inference | e2e_p95_ms | 2290.0 | 2310.0 | ms | -0.87 | synthetic_fixture |
| inference | ttft_p95_ms | 178.0 | 182.0 | ms | -2.25 | synthetic_fixture |
| inference | output_tokens_per_s | 11300.0 | 11250.0 | tokens/s | -0.44 | synthetic_fixture |
| storage | write_mib_s | None | 5200.0 | MiB/s | None | synthetic_fixture |

## 6. Bottleneck analysis

No findings.

## 7. Recommended infrastructure changes

- None.

## 8. Cost-performance analysis

| Item | Value |
|---|---|
| assumed cost per GPU-hour (USD) | 2.5 |
| output tokens/s (node) | 11250.0 |
| tokens per GPU-hour | 5062500 |
| cost per million output tokens (USD) | 0.4938 |
| basis | evidence tier synthetic_fixture; illustrative unless tier is hardware |

## 9. Qualification decision

**QUALIFIED (SOFTWARE SIMULATION ONLY)** (required tier: synthetic_fixture)

| Gate | Status | Observed | Threshold | Reason |
|---|---|---|---|---|
| nccl_correctness | PASS | 0 | 0 | 0 wrong values reported by nccl-tests |
| nccl_bandwidth_regression | PASS | 0.61 | 10.0 | busbw 360.35 vs baseline 362.55 GB/s |
| nccl_expected_bandwidth | NOT RUN | None | None | profile defines no expected bus bandwidth |
| inference_p95_regression | PASS | 0.87 | 10.0 | P95 2310.0 ms vs baseline 2290.0 ms |
| training_throughput_regression | PASS | 0.65 | 5.0 | 1840.0 vs baseline 1852.0 samples/s |
| gpu_allocation | PASS | 8 | 8 | visible GPUs vs requested |
| unexpected_oom | PASS | 0 | 0 | OOM events during run |
| uncorrectable_ecc | PASS | 0 | 0 | new uncorrectable ECC errors |
| checkpoint_integrity | PASS | 100.0 | 100.0 | checkpoint shards verified by sha256 |
| evidence_completeness | PASS | 8 | 8 | all mandatory metadata present |

> Thresholds are project acceptance criteria, not NVIDIA certification standards.

## 10. Known limitations and outstanding tests

- All numbers in this report come from synthetic fixtures. They demonstrate the analysis workflow and are not GPU, NCCL or fabric measurements.
- Gate 'nccl_expected_bandwidth' NOT RUN: profile defines no expected bus bandwidth

---
Independent project; not affiliated with or endorsed by NVIDIA. Thresholds are project acceptance criteria, not vendor certification standards.