# Thermal and power throttling (GPU-THERM-001, GPU-UTIL-002)

`DCGM_FI_DEV_CLOCKS_EVENT_REASONS` is a bitmask: 0x4 SW power cap, 0x8 HW slowdown, 0x20 SW thermal,
0x40 HW thermal, 0x80 HW power brake. `gpulab` decodes it per GPU.

## Validate
1. Per-GPU SM clock and temperature against peers: one GPU slower than the others is a straggler and drags
   every collective.
2. `nvidia-smi -q -d PERFORMANCE,POWER,TEMPERATURE`: check the power limit against the default limit (a
   lowered cap is a common cause) and the memory temperature.
3. Check facility data: inlet temperature, fan or liquid-cooling alarms, blocked airflow.

## Remediate (with approval)
Restore the power limit, fix cooling, or move the workload off the node. Re-run, and confirm the straggler
ratio returns to about 1.0.
