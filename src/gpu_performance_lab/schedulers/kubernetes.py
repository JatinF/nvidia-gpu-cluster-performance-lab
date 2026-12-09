"""Kubernetes GPU orchestration (Module 6).

Renders manifests (never applies them - applying is a mutating action that is
left to the operator or to Helm), and parses ``kubectl get nodes -o json`` to
derive GPU capacity, MIG resources and GPU-Operator / NFD labels for
topology-aware placement.
"""

from __future__ import annotations

import json
from typing import Any

import yaml

GPU_RESOURCE = "nvidia.com/gpu"
RDMA_RESOURCE_DEFAULT = "rdma/rdma_shared_device_a"  # Network Operator shared-device plugin default name


def benchmark_job(name: str = "gpu-benchmark", image: str = "ghcr.io/example/gpu-performance-lab@sha256:REPLACE",
                  suite: str = "nccl", gpus: int = 2, node_selector: dict[str, str] | None = None,
                  tolerate_gpu_taint: bool = True, rdma_resource: str | None = None, namespace: str = "gpulab",
                  args: list[str] | None = None, active_deadline_s: int = 3600,
                  service_account: str = "gpulab-runner") -> dict[str, Any]:
    if "@sha256:" not in image and not image.endswith(":dev"):
        raise ValueError("use a pinned image digest (image@sha256:...) for benchmark jobs")
    limits: dict[str, Any] = {GPU_RESOURCE: gpus}
    if rdma_resource:
        limits[rdma_resource] = 1
    container: dict[str, Any] = {
        "name": "benchmark",
        "image": image,
        "args": args or ["benchmark", "--suite", suite, "--output", "/results"],
        "resources": {"limits": limits, "requests": {"cpu": "4", "memory": "16Gi"}},
        "env": [{"name": "NCCL_DEBUG", "value": "INFO"}],
        "securityContext": {"allowPrivilegeEscalation": False, "readOnlyRootFilesystem": False,
                            "capabilities": {"add": ["IPC_LOCK"]} if rdma_resource else {"drop": ["ALL"]}},
        "volumeMounts": [{"name": "results", "mountPath": "/results"}, {"name": "dshm", "mountPath": "/dev/shm"}],
    }
    spec: dict[str, Any] = {
        "restartPolicy": "Never",
        "serviceAccountName": service_account,
        "containers": [container],
        "volumes": [{"name": "results", "emptyDir": {}},
                    {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "16Gi"}}],
    }
    if node_selector:
        spec["nodeSelector"] = node_selector
    if tolerate_gpu_taint:
        spec["tolerations"] = [{"key": GPU_RESOURCE, "operator": "Exists", "effect": "NoSchedule"}]
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "namespace": namespace, "labels": {"app.kubernetes.io/name": "gpu-performance-lab",
                                                                       "gpulab/suite": suite}},
        "spec": {"backoffLimit": 0, "activeDeadlineSeconds": active_deadline_s, "template": {"spec": spec}},
    }


def pytorchjob(name: str, image: str, nodes: int, gpus_per_node: int, mode: str = "ddp",
               rdma_resource: str | None = RDMA_RESOURCE_DEFAULT, namespace: str = "gpulab",
               topology_key: str = "kubernetes.io/hostname") -> dict[str, Any]:
    """Kubeflow Training Operator PyTorchJob for multi-node DDP/FSDP."""
    script = {"ddp": "train_ddp.py", "fsdp": "train_fsdp.py"}[mode]
    limits: dict[str, Any] = {GPU_RESOURCE: gpus_per_node}
    if rdma_resource:
        limits[rdma_resource] = 1

    def replica(n: int) -> dict[str, Any]:
        return {
            "replicas": n,
            "restartPolicy": "Never",
            "template": {"spec": {
                "containers": [{
                    "name": "pytorch", "image": image,
                    "command": ["torchrun", f"--nproc-per-node={gpus_per_node}",
                                f"/workspace/workloads/training/{script}", "--precision", "bf16"],
                    "resources": {"limits": limits},
                    "securityContext": {"capabilities": {"add": ["IPC_LOCK"]}},
                    "env": [{"name": "NCCL_DEBUG", "value": "INFO"},
                            {"name": "GPULAB_NNODES", "value": str(nodes)}],
                }],
                "tolerations": [{"key": GPU_RESOURCE, "operator": "Exists", "effect": "NoSchedule"}],
                "affinity": {"podAntiAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": [{
                    "labelSelector": {"matchLabels": {"training.kubeflow.org/job-name": name}},
                    "topologyKey": topology_key}]}},
            }},
        }

    return {
        "apiVersion": "kubeflow.org/v1",
        "kind": "PyTorchJob",
        "metadata": {"name": name, "namespace": namespace},
        "spec": {"pytorchReplicaSpecs": {"Master": replica(1), "Worker": replica(nodes - 1)} if nodes > 1 else
                 {"Master": replica(1)}},
    }


def to_yaml(*docs: dict[str, Any]) -> str:
    return "---\n".join(yaml.safe_dump(d, sort_keys=False) for d in docs)


def parse_nodes(kubectl_json: str) -> list[dict[str, Any]]:
    """Summarize GPU nodes from ``kubectl get nodes -o json``."""
    data = json.loads(kubectl_json)
    out = []
    for item in data.get("items", []):
        labels = item.get("metadata", {}).get("labels", {})
        status = item.get("status", {})
        alloc = status.get("allocatable", {})
        cap = status.get("capacity", {})
        mig = {k: int(v) for k, v in alloc.items() if k.startswith("nvidia.com/mig-")}
        rdma = {k: v for k, v in alloc.items() if k.startswith("rdma/") or k.startswith("nvidia.com/rdma")}
        taints = item.get("spec", {}).get("taints", []) or []
        ready = any(c.get("type") == "Ready" and c.get("status") == "True" for c in status.get("conditions", []))
        out.append({
            "name": item["metadata"]["name"],
            "ready": ready,
            "gpu_capacity": int(cap.get(GPU_RESOURCE, 0)),
            "gpu_allocatable": int(alloc.get(GPU_RESOURCE, 0)),
            "gpu_product": labels.get("nvidia.com/gpu.product"),
            "gpu_memory_mib": int(labels["nvidia.com/gpu.memory"]) if labels.get("nvidia.com/gpu.memory") else None,
            "mig_strategy": labels.get("nvidia.com/mig.strategy"),
            "mig_resources": mig,
            "rdma_resources": rdma,
            "driver": labels.get("nvidia.com/cuda.driver.major"),
            "topology_zone": labels.get("topology.kubernetes.io/zone"),
            "rack": labels.get("gpulab/rack") or labels.get("topology.kubernetes.io/rack"),
            "nvlink_domain": labels.get("nvidia.com/gpu.clique"),
            "taints": [f"{t.get('key')}:{t.get('effect')}" for t in taints],
        })
    return out


def allocation_matches(requested_gpus: int, pod_json: str) -> dict[str, Any]:
    """Check a pod's GPU limit against what the GPU Operator reports as visible devices."""
    pod = json.loads(pod_json)
    limit = 0
    for c in pod.get("spec", {}).get("containers", []):
        limit += int((c.get("resources", {}).get("limits") or {}).get(GPU_RESOURCE, 0))
    return {"requested": requested_gpus, "pod_limit": limit, "match": limit == requested_gpus}


def place_ranks(nodes: list[dict[str, Any]], gpus_needed: int, gpus_per_node: int) -> dict[str, Any]:
    """Topology-aware placement: pack ranks into the fewest NVLink domains / racks.

    Prefers nodes sharing an NVLink clique, then the same rack, so the job's
    collectives cross the fewest network tiers.
    """
    eligible = [n for n in nodes if n["ready"] and n["gpu_allocatable"] >= gpus_per_node
                and not any("NoExecute" in t for t in n["taints"])]
    need_nodes = -(-gpus_needed // gpus_per_node)
    groups: dict[str, list[dict[str, Any]]] = {}
    for n in eligible:
        key = n.get("nvlink_domain") or n.get("rack") or n.get("topology_zone") or "default"
        groups.setdefault(key, []).append(n)
    for key, members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(members) >= need_nodes:
            chosen = sorted(members, key=lambda n: n["name"])[:need_nodes]
            return {"feasible": True, "group": key, "nodes": [n["name"] for n in chosen], "spans_groups": 1}
    flat = sorted(eligible, key=lambda n: (n.get("rack") or "", n["name"]))[:need_nodes]
    if len(flat) < need_nodes:
        return {"feasible": False, "reason": f"need {need_nodes} nodes with {gpus_per_node} GPUs, have {len(eligible)}"}
    spans = len({n.get("nvlink_domain") or n.get("rack") or "default" for n in flat})
    return {"feasible": True, "group": None, "nodes": [n["name"] for n in flat], "spans_groups": spans}
