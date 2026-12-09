# Infrastructure

| Path | Purpose | Applied by CI? |
|---|---|---|
| `kubernetes/` | Namespace, least-privilege RBAC, GPU Operator values, Network Operator policy, NCCL/DDP/MIG jobs | No (manifests are linted and rendered only) |
| `helm/gpu-performance-lab` | Benchmark Job and optional API Deployment; refuses to render without a pinned image digest | No |
| `slurm/` | sbatch templates (NCCL 2-node, RDMA-vs-TCP A/B, multi-node DDP), gres.conf and slurm.conf snippets | No |
| `terraform/` | Optional small GPU node pool for Tier 2/3 validation | No |
| `ansible/` | Read-only evidence capture across GPU nodes, parsed offline with `gpulab discover --from-dir` | No |

All image references use `REPLACE_WITH_VALIDATED_DIGEST`; replace them with the digest of a build you
have validated. Operator chart keys and versions must be checked against the release you deploy.
