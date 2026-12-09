# Hardware requirements and support matrix

![](diagrams/03-evidence-tiers-and-gates.svg)

| Tier | Minimum hardware | Software | Unlocks | Status |
|---|---|---|---|---|
| 1 | Any x86_64/arm64 host | Python 3.10+, optional CPU PyTorch | All parsers, rules, gates, reports, API, dashboard, CPU DDP/FSDP | Validated (see VERIFICATION.md) |
| 2 | 1 NVIDIA GPU | Driver, CUDA, PyTorch CUDA, DCGM, Nsight Systems | Live discovery, `membw.cu`, GPU training, inference, DCGM, Nsight | Not run |
| 3 | 2-8 GPUs in one node (NVLink preferred) | + NCCL, nccl-tests | Intra-node collectives, NVLink checks, DDP/FSDP scaling | Not run |
| 4 | 2+ nodes with IB or RoCE v2 NICs | + rdma-core, perftest, MPI/PMIx or Kubernetes Network Operator | Inter-node NCCL, GPUDirect RDMA, fabric diagnostics, A/B transport | Not run |

## Integration profiles

| Profile | Required tier | Verified | Notes |
|---|---|---|---|
| cpu-simulation | synthetic_fixture | yes (software only) | decision reads "QUALIFIED (SOFTWARE SIMULATION ONLY)" |
| single-gpu | single_gpu | no | |
| multi-gpu | multi_gpu | no | |
| multi-node-rdma | multi_node_rdma | no | |
| h100-reference | multi_node_rdma | no | expected busbw 360 / 340 GB/s are planning values |
| h200-reference | multi_node_rdma | no | planning values |
| blackwell-reference | multi_node_rdma | no | expected busbw unset, so the gate is NOT RUN until measured |

## Optional vendor integrations (all UNVERIFIED)

| Integration | Implementation | Verification needed |
|---|---|---|
| NVIDIA UFM | read-only REST adapter (`UFMAdapter`, GET only) | endpoint paths against the deployed UFM version |
| Spectrum-X | counter-dictionary adapter feeding the congestion classifier | switch telemetry export format |
| GPUDirect Storage | gdsio command + parser | `gdscheck -p` on a GDS-enabled filesystem |
| WEKA / VAST | treated as POSIX/NFS targets for fio and checkpoint tests | vendor client tuning profiles |
| BlueField / ConnectX | inventory via ibstat/ibv_devinfo/lspci | firmware and DOCA versions on hardware |
| NVIDIA NIM / TensorRT-LLM / Triton | streaming adapters (tested against mock servers) | live endpoints |
