# Benchmark methodology

Every result records execution mode, evidence tier, hardware inventory, software versions, exact argv,
environment overrides, configuration, raw log tail, timestamp, git commit, repetitions and units
(`BenchmarkResult`, `Provenance`). The `evidence_completeness` gate fails when mandatory metadata is missing.

## NCCL collectives (nccl-tests)

- Binaries: NVIDIA/nccl-tests, pinned commit recorded in `build/NCCL_TESTS_COMMIT`.
- Sweep: `-b 8 -e 8G -f 2 -n 20 -w 5 -c 1` (validation on). Correctness is a gate; a run with `-c 0`
  FAILs `nccl_correctness` because correctness was not established.
- Metric for gates: out-of-place **bus bandwidth at the largest message**. Algorithm bandwidth is reported
  too. busbw = algbw x factor, where all_reduce = 2(n-1)/n, all_gather / reduce_scatter / alltoall = (n-1)/n,
  broadcast / sendrecv = 1.
- Latency: minimum out-of-place time for messages of 8 KiB or less.
- Transport: from `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH` channel lines.
- Multi-node: one rank per GPU (`-g 1`) under `mpirun --map-by ppr:N:node` or `srun --mpi=pmix`.
  Report intra- vs inter-node busbw, scaling efficiency (inter/intra) and per-node coefficient of variation.
- Regression: (baseline - candidate) / baseline. Baselines are only compared within the same evidence tier.

## RDMA / fabric

- `ib_write_bw` / `ib_read_bw` / `ib_send_bw` at 64 KiB, 5000 iterations, `--report_gbits`. RoCE adds
  `-x <gid>` (lowest RoCE v2 GID with IPv4). GPUDirect uses `--use_cuda=<gpu>` on CUDA-enabled perftest.
- Efficiency = measured / negotiated port rate (`ibstat` Rate).
- Congestion: `ethtool -S` before and after a fixed interval; PFC pause rate per second, ECN/CNP, discards,
  out-of-sequence. A PFC storm is a pause rate of 1000/s or more (configurable). Drops while pausing count as a
  lossless violation.
- A/B rule: the effect must be at least 5% and repeated-sample ranges must not overlap. This is a
  deterministic decision rule, not a statistical significance test.

## Training

- Synthetic-token decoder model; seeded. Warmup steps are excluded. Median and P90 step time.
- samples/s = batch x world x accum / median step. tokens/s = samples/s x sequence length.
- Exposed communication (DDP) = median synced step - median `no_sync()` step. This is the non-overlapped part.
- Straggler ratio = slowest rank median / fastest rank median (all-gathered).
- Weak-scaling efficiency = multi samples/s / (world x single samples/s).
- Checkpoint: save, load and sha256 compare of the state dict.

## Inference

- Closed-loop load at fixed concurrency levels with streamed responses. TTFT = time to first streamed chunk.
  TPOT = (e2e - TTFT) / (tokens - 1). Percentiles use linear interpolation.
- tokens/s = successful output tokens / wall time. Cost per million tokens = cost per GPU-hour x GPUs /
  (tokens/s x 3600) x 1e6, using the cost the operator supplies.
- Errors, timeouts and HTTP failures are counted and never dropped silently.

## Storage

- fio reads only against a prepared disposable file (`--readonly`, `--direct=1`). Write workloads require
  `allow_write=True`.
- gdsio GPU_DIRECT vs CPU-mediated transfer types; speedup = best GPUD / best CPU path.
- The checkpoint benchmark fsyncs writes. Reads are likely page-cache hits and are labelled as such.

## Thresholds

The defaults in `config.Thresholds` are project acceptance criteria, not vendor certification standards:
NCCL busbw regression of 10% or less, inference P95 regression of 10% or less, training throughput regression
of 5% or less, zero OOM, zero new uncorrectable ECC, 100% checkpoint integrity. Each profile can override them.
