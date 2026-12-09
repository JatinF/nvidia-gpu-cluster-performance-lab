# RoCE congestion and IB link health (GPU-NET-004, GPU-NET-005)

**Symptom:** latency spikes or bandwidth collapse under load; PFC pause counters rising quickly; discards.

## Validate
1. Take `ethtool -S <if>` before and after a fixed interval. The lab computes pause rate per second, ECN/CNP
   marks, discards and out-of-sequence.
2. A high pause rate together with discards means the lossless configuration is broken. Check that DSCP/PCP
   trust and the PFC priority match end to end (`mlnx_qos -i <if>` on hosts, plus the switch configuration).
3. Check that the GID index points at RoCE v2 (`show_gids`).
4. IB: `ibstat` state and rate; `perfquery` SymbolErrorCounter, LinkDownedCounter, PortRcvErrors. A
   down-trained width (for example 1X) or a rising symbol error count means a cable or transceiver problem.

## Remediate (with approval)
Align the QoS configuration, enable ECN/DCQCN, reseat or replace the cable or optic. Re-test with
`scripts/rdma_pairwise.sh`.
