# Kubernetes deployment

![](diagrams/05-kubernetes-deployment.svg)

1. Install the NVIDIA GPU Operator with `infrastructure/kubernetes/gpu-operator/values.yaml`. This enables the
   DCGM exporter, GFD labels, the MIG manager and `driver.rdma` for GPUDirect RDMA. Pin the chart version.
2. For RDMA, install the NVIDIA Network Operator and apply
   `infrastructure/kubernetes/network-operator/nicclusterpolicy.yaml` after validating image versions.
3. `kubectl apply -f infrastructure/kubernetes/namespace.yaml -f infrastructure/kubernetes/rbac/`
4. Build and push the image, then record the digest.
5. Single-node NCCL: edit the digest in `jobs/nccl-single-node.yaml`, then apply.
   Multi-node DDP: `gpulab render k8s-pytorchjob --nodes 2 --gpus 8 --image <repo>@sha256:...` (needs the
   Kubeflow Training Operator).
6. Or use Helm: `helm install gpulab infrastructure/helm/gpu-performance-lab --set image.digest=sha256:...`.
   The chart refuses to render without a digest.

Placement: `schedulers.kubernetes.place_ranks` packs nodes into the fewest NVLink cliques
(`nvidia.com/gpu.clique`) or racks. Label racks with `gpulab/rack` if the cluster has no topology labels.

Verify allocation: compare the pod's `nvidia.com/gpu` limit with `nvidia-smi -L` inside the pod
(`allocation_matches`). The `gpu_allocation` gate fails on mismatch.
