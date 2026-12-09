#!/usr/bin/env bash
# Pairwise RDMA bandwidth between every host pair and HCA (read-only, perftest).
# Usage: scripts/rdma_pairwise.sh hosts.txt mlx5_0 [gid_index]
# Each pair: start ib_write_bw server on B via ssh, run client on A. Output goes to results/rdma/.
set -euo pipefail
HOSTS_FILE="${1:?hosts file}"; HCA="${2:?hca}"; GID="${3:-}"
mapfile -t HOSTS < "$HOSTS_FILE"
mkdir -p results/rdma
GIDARG=${GID:+-x $GID}
for a in "${HOSTS[@]}"; do
  for b in "${HOSTS[@]}"; do
    [ "$a" = "$b" ] && continue
    ssh "$b" "timeout 60 ib_write_bw -d $HCA $GIDARG -F --report_gbits -s 65536 -n 5000" >/dev/null 2>&1 &
    sleep 2
    ssh "$a" "ib_write_bw -d $HCA $GIDARG -F --report_gbits -s 65536 -n 5000 $b" > "results/rdma/${a}_to_${b}_${HCA}.txt" 2>&1 || true
    wait
  done
done
echo "parse with: python -c 'from gpu_performance_lab.benchmarks.rdma import parse_perftest; ...'"
