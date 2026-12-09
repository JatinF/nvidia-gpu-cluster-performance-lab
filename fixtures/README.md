# Fixtures

Everything in this directory is **synthetic** (`evidence_tier: synthetic_fixture`). The files reproduce
the *layout* of real tool output (nvidia-smi, nccl-tests, NCCL INFO logs, dcgm-exporter, perftest,
ethtool, perfquery, fio, gdsio, Slurm, kubectl) so that parsers and diagnostic rules can be tested
without hardware. The numbers are not measurements of any GPU, NIC or fabric.

- `incident-scenarios/` - complete synthetic evidence bundles.
- `nccl-logs/`, `dcgm-metrics/`, `rdma-counters/`, `topology/`, `scheduler/`, `storage/` - individual
  tool outputs, some generated and some hand-written to cover format variants (legacy nccl-tests
  columns, `#wrong N/A`, MB/sec perftest units, MIG listings).
