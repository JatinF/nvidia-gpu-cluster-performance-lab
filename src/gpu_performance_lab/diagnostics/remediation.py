"""Remediation and validation catalog keyed by root-cause id.

Recommendations are text for a human operator. Nothing here executes a change;
``automatic_remediation`` is always False in findings.
"""

from __future__ import annotations

CATALOG: dict[str, dict[str, list[str]]] = {
    "rdma_transport_fallback": {
        "validate": [
            "Confirm RDMA devices are up: `ibv_devinfo`, `rdma link show` (state ACTIVE / PORT_ACTIVE)",
            "Check NCCL_IB_DISABLE, NCCL_NET and NCCL_IB_HCA in the job environment",
            "Verify the container exposes /dev/infiniband and has IPC_LOCK (Kubernetes: RDMA device plugin)",
            "Repeat the NCCL benchmark with NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET and confirm 'via NET/IB'",
        ],
        "remediate": [
            "Remove NCCL_IB_DISABLE=1 / NCCL_NET=Socket from the job or image environment",
            "Request the RDMA resource (e.g. rdma/rdma_shared_device_a) and mount /dev/infiniband",
            "Set NCCL_IB_HCA to the rail-matched HCAs when auto-selection picks the wrong devices",
        ],
    },
    "gpudirect_rdma_disabled": {
        "validate": [
            "Check the nvidia-peermem (or dma-buf) module: `lsmod | grep -E 'nvidia_peermem|nv_peer_mem'`",
            "Inspect NCCL log for 'GPU Direct RDMA Disabled' and NCCL_NET_GDR_LEVEL",
            "Confirm GPU and HCA share a PCIe switch (topo -m PIX/PXB)",
        ],
        "remediate": [
            "Load nvidia-peermem (GPU Operator: driver.rdma.enabled=true) or use dma-buf on supported kernels",
            "Avoid forcing NCCL_NET_GDR_LEVEL below PXB unless deliberately testing",
        ],
    },
    "gpu_nic_numa_mismatch": {
        "validate": [
            "Run `nvidia-smi topo -m` and confirm each GPU's nearest NIC is PIX/PXB, not SYS",
            "Check process CPU binding matches GPU NUMA affinity (`numactl --show`, Slurm --cpu-bind)",
        ],
        "remediate": [
            "Bind ranks to the GPU-local NUMA node (Slurm --gpu-bind=closest / --cpu-bind=cores)",
            "Pin NCCL_IB_HCA per rank to the rail-local HCA or fix the topology XML (NCCL_TOPO_FILE)",
            "Rebalance NIC placement in the chassis if the hardware layout is asymmetric",
        ],
    },
    "pcie_link_degraded": {
        "validate": [
            "Compare LnkCap vs LnkSta in `lspci -vv` for the device and its upstream switch port",
            "Check `nvidia-smi -q` PCIe Generation/Link Width Current vs Max under load (links idle-downshift)",
            "Look for AER errors in `dmesg` / BMC SEL",
        ],
        "remediate": [
            "Reseat the GPU/NIC or riser; replace cable/retimer if the link trains at reduced width",
            "Check BIOS PCIe speed settings and firmware versions",
            "Open a hardware ticket if degradation persists after reseat",
        ],
    },
    "roce_congestion": {
        "validate": [
            "Collect PFC pause and ECN/CNP counters per priority on hosts and switch ports",
            "Verify DSCP/priority mapping and that RoCE traffic uses the lossless priority",
            "Check switch buffer and ECN thresholds for the RoCE traffic class",
        ],
        "remediate": [
            "Enable/tune ECN-based congestion control (DCQCN) and ECN marking thresholds",
            "Ensure consistent trust mode (DSCP) and PFC on exactly the RoCE priority end to end",
            "Spread traffic with NCCL_IB_QPS_PER_CONNECTION / adaptive routing where supported",
        ],
    },
    "ib_link_degraded": {
        "validate": [
            "Check `ibstat` Rate/State on both ends and `iblinkinfo` for links below expected width/speed",
            "Read port error counters (`perfquery`) twice and compare deltas",
            "Correlate with UFM alarms if available",
        ],
        "remediate": [
            "Replace/clean the cable or transceiver on links with rising symbol errors",
            "Drain the node from the scheduler until the link is repaired",
        ],
    },
    "data_pipeline_bottleneck": {
        "validate": [
            "Profile with Nsight Systems: look for GPU idle gaps aligned with DataLoader waits",
            "Measure DataLoader throughput alone (`gpulab benchmark --suite storage --dataloader`)",
            "Check host CPU utilization and I/O wait during training",
        ],
        "remediate": [
            "Increase DataLoader num_workers, enable pin_memory and persistent_workers, add prefetch",
            "Move decode/augmentation to GPU (e.g. NVIDIA DALI) or pre-process offline",
            "Stage datasets on local NVMe or a faster parallel filesystem tier",
        ],
    },
    "straggler": {
        "validate": [
            "Compare per-rank step times and per-GPU SM clocks / utilization",
            "Check the slow GPU for throttling, ECC errors, or a degraded PCIe/NVLink link",
            "Run a single-node NCCL test on the suspect node",
        ],
        "remediate": [
            "Drain or replace the straggling node/GPU",
            "Fix uneven data sharding or sequence-length imbalance across ranks",
        ],
    },
    "thermal_throttling": {
        "validate": [
            "Check clocks-event reasons (HW/SW thermal slowdown) and temperature trend in DCGM",
            "Inspect inlet temperature, fan/airflow and liquid-cooling telemetry from the BMC",
        ],
        "remediate": [
            "Restore airflow/cooling; verify blanking panels and rack inlet temperatures",
            "Engage facilities if multiple GPUs in a rack throttle together",
        ],
    },
    "power_capping": {
        "validate": ["Compare power draw against the enforced limit and SW power-cap reasons in DCGM"],
        "remediate": ["Review power limits and rack power budgets; confirm intended power-capping policy"],
    },
    "gpu_hardware_fault": {
        "validate": [
            "Read `dmesg` / journal for NVRM Xid lines and their context (PID, channel)",
            "Run DCGM diagnostics (`dcgmi diag -r 3`) on the drained node",
            "Check ECC counters, retired pages / row-remapping status in `nvidia-smi -q`",
        ],
        "remediate": [
            "Drain the node; reset the GPU if the XID class requires it (after approval)",
            "Open an RMA/support case with DCGM diag output if errors recur",
        ],
    },
    "application_fault": {
        "validate": [
            "Correlate the XID timestamp with the job's logs; reproduce with compute-sanitizer",
        ],
        "remediate": ["Fix the application (illegal address / OOB access); no hardware action indicated"],
    },
    "nvlink_degraded": {
        "validate": [
            "Run `nvidia-smi nvlink -s` and `nvidia-smi nvlink -e` for inactive links / error counters",
            "Check Fabric Manager status on NVSwitch systems (`systemctl status nvidia-fabricmanager`)",
            "Compare intra-node NCCL busbw against a healthy node",
        ],
        "remediate": [
            "Restart Fabric Manager (after approval) if fabric is not initialized; reseat/RMA if a link is down",
        ],
    },
    "memory_pressure": {
        "validate": [
            "Review peak memory vs. capacity; for inference check KV-cache utilization and preemptions",
            "Check for memory fragmentation (PYTORCH_CUDA_ALLOC_CONF) and other processes on the GPU",
        ],
        "remediate": [
            "Reduce per-GPU batch size or use gradient accumulation / activation checkpointing",
            "Shard with FSDP or increase tensor parallelism; for inference cap max_num_seqs or use KV-cache quantization",
        ],
    },
    "storage_bottleneck": {
        "validate": [
            "Run fio with --direct=1 on the checkpoint path (read-only against a prepared file)",
            "Check whether checkpoints are written synchronously from rank 0 only",
            "Compare GDS vs CPU path with gdsio where supported",
        ],
        "remediate": [
            "Use distributed/sharded checkpointing (torch.distributed.checkpoint) with async save",
            "Write checkpoints to local NVMe and drain to shared storage asynchronously",
            "Engage the storage vendor profile (WEKA/VAST) for client tuning",
        ],
    },
    "collective_latency": {
        "validate": [
            "Compare small-message latency with a baseline and across node pairs",
            "Check the NCCL algorithm/protocol selection and channel count in the INFO log",
        ],
        "remediate": [
            "Fix placement so ranks share leaf switches; check for congested uplinks",
            "Review NCCL_PROTO / NCCL_ALGO overrides left in the environment",
        ],
    },
    "fabric_bandwidth_shortfall": {
        "validate": [
            "Run per-node-pair ib_write_bw to find slow links",
            "Compare against expected busbw for the topology and NIC rate",
        ],
        "remediate": [
            "Fix the slowest link/node identified by pairwise tests and re-run the collective",
        ],
    },
    "inference_saturation": {
        "validate": [
            "Sweep concurrency to locate the knee of the latency/throughput curve",
            "Check KV-cache utilization, preemption/swap counters and queue depth in engine metrics",
        ],
        "remediate": [
            "Cap concurrency at the knee or scale replicas; enable chunked prefill / prefix caching",
            "Use FP8/INT4 weights or KV-cache quantization where accuracy allows",
        ],
    },
}


def for_cause(cause: str) -> tuple[list[str], list[str]]:
    entry = CATALOG.get(cause, {})
    return list(entry.get("validate", [])), list(entry.get("remediate", []))
