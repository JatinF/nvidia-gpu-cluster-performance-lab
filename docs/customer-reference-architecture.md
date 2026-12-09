# Customer reference architecture: GPU cluster qualification engagement

How the lab structures a customer proof of concept or cluster acceptance.

## 1. Scope and success criteria (day 0)

- Agree on the profile (or clone one) and thresholds. Record them in `configs/<customer>.yaml` with
  `verified: false` until measured.
- Agree on baselines: the vendor reference value, a known-good node, or the previous run.

## 2. Evidence capture (day 1)

- Run `ansible-playbook infrastructure/ansible/collect-evidence.yml`. It is read-only, and raw outputs are
  parsed offline with `gpulab discover --from-dir`.
- Run `gpulab preflight --profile <p> --nodes N`. The list of SKIPPED suites is the gap list, and it is
  shared up front.

## 3. Benchmarks (days 1-3)

| Order | What | Why first |
|---|---|---|
| 1 | Single-node nccl-tests on every node | Finds bad nodes before multi-node tests mix them in |
| 2 | Pairwise `ib_write_bw` (`scripts/rdma_pairwise.sh`) | Isolates links and cables |
| 3 | Multi-node NCCL + RDMA-vs-TCP A/B | Proves the fabric and GPUDirect path |
| 4 | DDP/FSDP scaling 1 -> 8 -> 16+ GPUs | Application-level scaling efficiency |
| 5 | Inference sweep (vLLM / TRT-LLM / NIM) | Latency knee and cost per million tokens |
| 6 | Checkpoint + fio + gdsio | Storage does not cap training |

## 4. Analysis and report (day 4)

- `gpulab diagnose --bundle <capture>` for each anomaly. Every finding lists validation steps before any change.
- `gpulab report --format all` yields the executive summary, configuration, topology, methodology,
  baseline vs candidate, bottlenecks, recommendations, cost, decision and limitations.
- Changes to hardware or production configuration go through the customer's change process. The tool
  never applies them.

## Typical findings and remediations

See `docs/troubleshooting/`. Common ones: transport fallback from a leftover `NCCL_IB_DISABLE`, a missing
peer-memory module, GPU/NIC NUMA misplacement, PCIe down-training after maintenance, and RoCE PFC storms caused
by inconsistent DSCP trust.
