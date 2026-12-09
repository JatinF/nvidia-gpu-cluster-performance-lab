# Topology, PCIe and NVLink (GPU-TOPO-001, GPU-PCIE-001, GPU-NVL-001)

## GPU/NIC NUMA mismatch
- `nvidia-smi topo -m`: a GPU whose nearest NIC is `SYS` or `NODE` crosses the CPU interconnect.
- Fix with rank-to-NIC mapping (`NCCL_IB_HCA`, a topology file), CPU binding (`--cpu-bind`, `numactl`), or
  physical slot placement.

## PCIe down-training
- `lspci -vv`: compare `LnkSta` with `LnkCap` (speed and width). `nvidia-smi -q` also shows current and max
  PCIe generation and width. GPUs may drop generation when idle, so check under load.
- Causes: riser or slot problems, BIOS ASPM settings, firmware.

## NVLink
- `nvidia-smi nvlink -s`: links reported inactive or below the expected speed. Check `nvidia-smi -q` for
  NVLink errors and Fabric Manager status on NVSwitch systems.
