# Architecture diagrams

| Diagram | Shows |
|---|---|
| ![](01-system-architecture.svg) | Interfaces, core library modules, evidence sources, backends and outputs |
| ![](02-diagnosis-pipeline.svg) | Raw tool output to decision, with the rdma-fallback worked example |
| ![](03-evidence-tiers-and-gates.svg) | The five evidence tiers and the gate decision logic |
| ![](04-gpu-nic-numa-topology.svg) | Node topology, GPUDirect RDMA path and socket fallback |
| ![](05-kubernetes-deployment.svg) | GPU Operator, Network Operator, PyTorchJob, DCGM, Helm |
| ![](06-slurm-deployment.svg) | sbatch, slurmctld, GRES nodes, fabric, shared FS, sacct |
| ![](07-ci-cd-pipeline.svg) | CI, security scans and the manual GPU benchmark workflow |
| ![](08-safety-model.svg) | Read-only command execution and the token-gated API |
