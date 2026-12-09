# Architecture

![System architecture](diagrams/01-system-architecture.svg)

![Diagnosis pipeline](diagrams/02-diagnosis-pipeline.svg)

![Safety model](diagrams/08-safety-model.svg)

All diagrams: [diagrams/](diagrams/README.md). Text version below.

![gpu_performance_lab: nvidia-smi, host, RDMA, NCCL and DCGM evidence through the read-only execution layer into inventory, benchmarks and telemetry, then correlator, rules, root cause, tier-enforced quality gates and reports.](diagrams/sketch-architecture.svg)

## Design decisions

**Parsers take text, not processes.** Every tool output is parsed from a string. Live runs, captured files
(Ansible `collect-evidence.yml`, air-gapped customer captures) and synthetic fixtures use the same code.

**Evidence tiers are part of the data model.** `EvidenceTier` (synthetic_fixture < cpu_measurement <
single_gpu < multi_gpu < multi_node_rdma) is attached to each result, finding and gate. `satisfies()`
defines what may stand in for what. Synthetic never stands in for CPU, CPU never stands in for GPU, and
multi-node RDMA evidence may stand in for multi-GPU. Qualification turns PASS or FAIL into SKIPPED when the tier is
insufficient. The report states what the logic outcome *would* have been.

**Transport is observed, never assumed.** The NCCL module classifies each `Channel ... via` line
(P2P, SHM, NET/IB, GDRDMA, NET/Socket). A/B experiments verify that each arm actually used its intended
transport.

**Rules need observed evidence.** A rule fires on a log line, counter or measurement, never on
configuration alone. Confidence counts independent corroborating signals (1 = low, 2 = medium, 3+ = high).
Symptom rules (low busbw, high latency, straggler) are linked to the specific cause that explains them.

**Read-only by default.** `execution.run` accepts argv arrays from an allowlist only. Mutating subcommands
(`nvidia-smi -pl`, `ethtool -s`, `kubectl apply`, `sbatch`...) need `allow_mutation=True` and
`GPULAB_ALLOW_MUTATION=1`. Kubernetes manifests are rendered, not applied.

**An optional LLM never decides.** `explain_with_llm` receives the deterministic findings and returns
commentary only.

## Data flow for one diagnosis

1. `load_bundle(dir)` parses `inventory/`, `nccl-allreduce*.txt`, `nccl-debug.log`, `dcgm-scrape-*.prom`,
   `ethtool-S-{before,after}.txt`, `perfquery-*.txt` and workload JSON.
2. Each rule returns a `Finding` or nothing. Rule exceptions are captured in `rule_errors` and do not hide
   other findings.
3. Findings are ranked by severity x confidence. Symptoms get `explained_by`.
4. `pipeline.evidence_from_bundle` maps the bundle to gate inputs. `quality_gates.evaluate` applies the profile.
5. `ReportContext.finalize` lists every non-PASS gate under limitations and derives recommendations from
   root causes only.
