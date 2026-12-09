# Troubleshooting runbooks

Each runbook maps to rule IDs emitted by `gpulab diagnose`. Every step starts read-only. Changes go through
the operator's change process; the tool never applies them.

| Runbook | Rule IDs |
|---|---|
| [nccl-transport-fallback.md](nccl-transport-fallback.md) | GPU-NET-001, GPU-NET-006 |
| [roce-congestion.md](roce-congestion.md) | GPU-NET-004, GPU-NET-005 |
| [topology-and-pcie.md](topology-and-pcie.md) | GPU-TOPO-001, GPU-PCIE-001, GPU-NVL-001 |
| [xid-errors.md](xid-errors.md) | GPU-HW-001, GPU-HW-002 |
| [thermal-throttling.md](thermal-throttling.md) | GPU-THERM-001, GPU-UTIL-002 |
| [low-utilization.md](low-utilization.md) | GPU-UTIL-001, GPU-STOR-001, GPU-MEM-001, GPU-INF-001 |
