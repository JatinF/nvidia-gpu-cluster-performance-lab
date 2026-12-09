# GPU Cluster Performance & Qualification Report: roce-pfc-storm

| | |
|---|---|
| Customer / scope | Reference evaluation |
| Profile | cpu-simulation |
| Evidence tier | **synthetic_fixture** |
| Qualification decision | **NOT QUALIFIED** (FAIL) |
| Generated | 2026-12-09T01:42:12+00:00 |
| Git commit | uncommitted |

## 1. Executive summary

- Scenario 'roce-pfc-storm' evaluated against profile 'cpu-simulation' (requires synthetic_fixture).
- Most likely root cause: RoCE congestion / flow-control misconfiguration (high severity, high confidence).
- Diagnostic engine produced 3 finding(s); primary: GPU-NET-004.
- Qualification decision: NOT QUALIFIED (FAIL).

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
| mlx5_0/1 | Active / LinkUp | 400 | Ethernet |
| mlx5_1/1 | Active / LinkUp | 400 | Ethernet |
| mlx5_2/1 | Active / LinkUp | 400 | Ethernet |
| mlx5_3/1 | Active / LinkUp | 400 | Ethernet |
| mlx5_4/1 | Active / LinkUp | 400 | Ethernet |
| mlx5_5/1 | Active / LinkUp | 400 | Ethernet |
| mlx5_6/1 | Active / LinkUp | 400 | Ethernet |
| mlx5_7/1 | Active / LinkUp | 400 | Ethernet |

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
| nccl all_reduce | large_msg_busbw_gbs | 362.55 | 241.39 | GB/s | -33.42 | synthetic_fixture |
| nccl all_reduce | peak_busbw_gbs | 364.46 | 241.39 | GB/s | -33.77 | synthetic_fixture |
| nccl all_reduce | small_msg_latency_us | 31.88 | 60.46 | us | -89.65 | synthetic_fixture |
| training | samples_per_s | 1852.0 | 1840.0 | samples/s | -0.65 | synthetic_fixture |
| inference | e2e_p95_ms | 2290.0 | 2310.0 | ms | -0.87 | synthetic_fixture |
| inference | ttft_p95_ms | 178.0 | 182.0 | ms | -2.25 | synthetic_fixture |
| inference | output_tokens_per_s | 11300.0 | 11250.0 | tokens/s | -0.44 | synthetic_fixture |
| storage | write_mib_s | None | 5200.0 | MiB/s | None | synthetic_fixture |

## 6. Bottleneck analysis

### GPU-NET-004: RoCE congestion / flow-control misconfiguration
- Symptom: High PFC pause counters
- Severity / confidence: high / high
- Evidence (synthetic_fixture):
  - PFC pause rate 50000.0/s over 60.0s (top: rx_prio3_pause, tx_prio3_pause, rx_pause_ctrl_phy)
  - 190000 ECN/CNP events in interval
  - 1310 drops/discards despite PFC (lossless violation)
  - 2250 RDMA retransmission/out-of-sequence events
  - small-message collective latency +89.6% vs baseline
- Alternative explanations: Single slow receiver (host-side back-pressure) rather than fabric congestion; Incast from collective algorithm choice
- Validation steps:
  1. Collect PFC pause and ECN/CNP counters per priority on hosts and switch ports
  1. Verify DSCP/priority mapping and that RoCE traffic uses the lossless priority
  1. Check switch buffer and ECN thresholds for the RoCE traffic class
- Automatic remediation: no (operator approval required)

### GPU-NET-003: Congestion, placement or transport issue on the latency path (symptom, explained by GPU-NET-004)
- Symptom: High collective latency
- Severity / confidence: medium / medium
- Evidence (synthetic_fixture):
  - small-message all_reduce latency 60.46 us vs baseline 31.88 us (+89.6%)
  - 3000000 pause frames in interval
- Alternative explanations: Different NCCL version/algorithm between runs; Noisy neighbour job on shared links
- Validation steps:
  1. Compare small-message latency with a baseline and across node pairs
  1. Check the NCCL algorithm/protocol selection and channel count in the INFO log
- Automatic remediation: no (operator approval required)

### GPU-NET-002: Network or topology bottleneck (see correlated findings) (symptom, explained by GPU-NET-004)
- Symptom: Low NCCL bus bandwidth
- Severity / confidence: medium / medium
- Evidence (synthetic_fixture):
  - large-message busbw 241.39 GB/s is 71.0% of expected 340.0 GB/s
  - busbw regression 33.4% vs baseline
- Alternative explanations: Expected value set too high for this topology; Benchmark contention with other jobs
- Validation steps:
  1. Run per-node-pair ib_write_bw to find slow links
  1. Compare against expected busbw for the topology and NIC rate
- Automatic remediation: no (operator approval required)


## 7. Recommended infrastructure changes

- [GPU-NET-004] Enable/tune ECN-based congestion control (DCQCN) and ECN marking thresholds
- [GPU-NET-004] Ensure consistent trust mode (DSCP) and PFC on exactly the RoCE priority end to end

## 8. Cost-performance analysis

| Item | Value |
|---|---|
| assumed cost per GPU-hour (USD) | 2.5 |
| output tokens/s (node) | 11250.0 |
| tokens per GPU-hour | 5062500 |
| cost per million output tokens (USD) | 0.4938 |
| basis | evidence tier synthetic_fixture; illustrative unless tier is hardware |

## 9. Qualification decision

**NOT QUALIFIED** (required tier: synthetic_fixture)

| Gate | Status | Observed | Threshold | Reason |
|---|---|---|---|---|
| nccl_correctness | PASS | 0 | 0 | 0 wrong values reported by nccl-tests |
| nccl_bandwidth_regression | FAIL | 33.42 | 10.0 | busbw 241.39 vs baseline 362.55 GB/s |
| nccl_expected_bandwidth | NOT RUN | None | None | profile defines no expected bus bandwidth |
| inference_p95_regression | PASS | 0.87 | 10.0 | P95 2310.0 ms vs baseline 2290.0 ms |
| training_throughput_regression | PASS | 0.65 | 5.0 | 1840.0 vs baseline 1852.0 samples/s |
| gpu_allocation | PASS | 8 | 8 | visible GPUs vs requested |
| unexpected_oom | PASS | 0 | 0 | OOM events during run |
| uncorrectable_ecc | PASS | 0 | 0 | new uncorrectable ECC errors |
| checkpoint_integrity | PASS | 100.0 | 100.0 | checkpoint shards verified by sha256 |
| evidence_completeness | PASS | 8 | 8 | all mandatory metadata present |

> Thresholds are project acceptance criteria, not NVIDIA certification standards.
> Skipped or not-run gates do not count as passed.

## 10. Known limitations and outstanding tests

- All numbers in this report come from synthetic fixtures. They demonstrate the analysis workflow and are not GPU, NCCL or fabric measurements.
- Gate 'nccl_bandwidth_regression' FAIL: busbw 241.39 vs baseline 362.55 GB/s
- Gate 'nccl_expected_bandwidth' NOT RUN: profile defines no expected bus bandwidth

---
Independent project; not affiliated with or endorsed by NVIDIA. Thresholds are project acceptance criteria, not vendor certification standards.