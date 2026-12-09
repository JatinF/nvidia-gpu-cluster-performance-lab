# XID errors and ECC (GPU-HW-001, GPU-HW-002)

DCGM exporter `DCGM_FI_DEV_XID_ERRORS` reports the last XID. The kernel log (`dmesg | grep -i xid`) has the
full history.

| XID | Typical meaning | First action |
|---|---|---|
| 13, 31, 43 | Application fault (illegal access, MMU fault) | Usually software; check the workload |
| 48 | Double-bit ECC error | Drain the node; check retired/remapped rows |
| 63, 64 | Row remapping event / failure | `nvidia-smi -q -d ROW_REMAPPER` |
| 74 | NVLink error | Check NVLink status and Fabric Manager |
| 79 | GPU fell off the bus | Drain; PCIe, power or thermal investigation |
| 92 | High single-bit ECC error rate | Monitor; check row-remap and retirement counts |
| 94, 95 | Contained / uncontained ECC error | Drain; 95 requires a GPU reset; follow vendor RMA guidance |

## Validate
1. Correlate the XID timestamp with the job; `nvidia-smi -q -d ECC,PAGE_RETIREMENT,ROW_REMAPPER`.
2. Volatile vs aggregate uncorrectable ECC counts. The `uncorrectable_ecc` gate fails on new uncorrectable errors.
3. Run `dcgmi diag -r 3` on a drained node (this is intrusive, so only with approval).

## Remediate
Drain (`kubectl cordon` / `scontrol update state=drain`, with approval). Reset or reboot if a pending remap
requires it. Escalate repeat offenders to hardware support.
