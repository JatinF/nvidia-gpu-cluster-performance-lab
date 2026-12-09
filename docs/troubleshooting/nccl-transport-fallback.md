# NCCL transport fallback (GPU-NET-001, GPU-NET-006)

![](../diagrams/04-gpu-nic-numa-topology.svg)

**Symptom:** inter-node all_reduce busbw far below the expected value, and the NCCL INFO log shows `NET/Socket`,
or shows `NET/IB` without `GDRDMA`.

## Validate
1. `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH`, then check the channel lines with
   `gpulab diagnose --bundle <dir>` to get transport counts.
2. Check the environment for `NCCL_IB_DISABLE`, `NCCL_NET`, `NCCL_IB_HCA` and `NCCL_SOCKET_IFNAME` (container
   images and launcher scripts often leave these behind).
3. `ibv_devinfo` and `rdma link show`: the ports must be `PORT_ACTIVE` / `ACTIVE`.
4. GPUDirect: `lsmod | grep -E 'nvidia_peermem|nv_peer_mem'`, or the dma-buf path on recent drivers and
   kernels. Check `nvidia-smi topo -m` for the GPU-to-NIC path (PIX or PXB is best).
5. Kubernetes: the pod needs RDMA device resources from the Network Operator and `IPC_LOCK`.

## Remediate (with approval)
Remove the stray variable, load the peer-memory module, or fix the HCA list. Then repeat the A/B run
(`infrastructure/slurm/nccl-ab-rdma-vs-tcp.sbatch`) and confirm that each arm used its intended transport.
