#!/usr/bin/env bash
# Run Tier 2 (single GPU), Tier 3 (multi-GPU node) and, when a second node is given, Tier 4 (multi-node
# RDMA) on real hardware, and collect every raw log. Run from a clone of this repository on a GPU host.
#
#   bash scripts/run_hardware_tiers.sh                     # Tier 2 + Tier 3 on this node
#   PEER=10.0.0.12 HCA=mlx5_0 bash scripts/run_hardware_tiers.sh   # + Tier 4 against a second node
#
# Every step is read-only on the host. Failures are recorded and the script continues, so the output
# shows exactly what ran, what failed and what was skipped. Nothing is written outside ./results.
set -uo pipefail
cd "$(dirname "$0")/.."

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="results/hardware-run-$STAMP"
mkdir -p "$OUT"
LOG="$OUT/run.log"
STATUS="$OUT/STATUS.md"
echo "# Hardware run $STAMP" > "$STATUS"
echo "| Step | Tier | Result |" >> "$STATUS"
echo "|---|---|---|" >> "$STATUS"

step() {  # step <name> <tier> <command...>
  local name="$1" tier="$2"; shift 2
  echo "=== $name ($tier): $*" | tee -a "$LOG"
  if "$@" >>"$LOG" 2>&1; then echo "| $name | $tier | ran (exit 0) |" >> "$STATUS"
  else echo "| $name | $tier | FAILED (exit $?) - see run.log |" >> "$STATUS"; fi
}
skip() { echo "| $1 | $2 | NOT RUN: $3 |" >> "$STATUS"; echo "=== $1: NOT RUN ($3)" | tee -a "$LOG"; }

command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: this is not a GPU host" | tee -a "$LOG"; exit 2; }
NGPU="$(nvidia-smi -L | grep -c '^GPU')"
echo "GPUs: $NGPU" | tee -a "$LOG"
nvidia-smi -L > "$OUT/nvidia-smi-L.txt"

# ---- setup ----------------------------------------------------------------------------------------
step "install" setup python3 -m pip install -q -e ".[dev,training]"
step "pip freeze" setup sh -c "python3 -m pip freeze > $OUT/pip-freeze.txt"

# ---- Tier 2: single GPU ---------------------------------------------------------------------------
step "discover (live, raw capture)" single_gpu gpulab discover --capture "$OUT/capture" -o "$OUT/inventory.json"
step "preflight" single_gpu sh -c "gpulab preflight --profile single-gpu > $OUT/preflight.json"
step "hardware tests" single_gpu python3 -m pytest -q tests/hardware -m hardware --junitxml="$OUT/pytest-hardware.xml"
if command -v nvcc >/dev/null; then
  step "membw.cu build" single_gpu nvcc -O3 -o "$OUT/membw" workloads/cuda/membw.cu
  step "membw.cu run" single_gpu sh -c "$OUT/membw > $OUT/membw.txt"
else skip "membw.cu" single_gpu "nvcc not installed"; fi
step "training single GPU (bf16)" single_gpu gpulab benchmark --suite training --mode single --precision bf16 --steps 50 -o "$OUT/training-single.json"
step "storage + checkpoint" single_gpu gpulab benchmark --suite storage --size-mib 1024 --dataloader -o "$OUT/storage.json"
if command -v nsys >/dev/null; then
  step "nsight systems" single_gpu nsys profile -o "$OUT/train-profile" --force-overwrite true \
    python3 workloads/training/train_single_gpu.py --steps 20
else skip "nsight systems" single_gpu "nsys not installed"; fi
if curl -s -m 3 "${INFERENCE_ENDPOINT:-http://localhost:8000}/v1/models" >/dev/null; then
  step "inference (vLLM endpoint)" single_gpu gpulab benchmark --suite inference --engine vllm \
    --endpoint "${INFERENCE_ENDPOINT:-http://localhost:8000}" --concurrency 1 4 16 32 --requests 64 -o "$OUT/inference.json"
else skip "inference" single_gpu "no OpenAI-compatible server at ${INFERENCE_ENDPOINT:-http://localhost:8000} (start vLLM first)"; fi

# ---- Tier 3: multi-GPU node -----------------------------------------------------------------------
step "nccl-tests build" multi_gpu bash workloads/nccl/build.sh
if [ "$NGPU" -ge 2 ]; then
  step "NCCL collectives (NCCL_DEBUG=INFO)" multi_gpu env NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH \
    gpulab benchmark --suite nccl --gpus "$NGPU" -o "$OUT/nccl.json"
  step "nvlink status" multi_gpu sh -c "nvidia-smi nvlink -s > $OUT/nvlink-status.txt"
  step "DDP $NGPU GPUs" multi_gpu gpulab benchmark --suite training --mode ddp --nproc "$NGPU" --precision bf16 --steps 50 -o "$OUT/training-ddp.json"
  step "FSDP $NGPU GPUs" multi_gpu gpulab benchmark --suite training --mode fsdp --nproc "$NGPU" --precision bf16 --steps 30 -o "$OUT/training-fsdp.json"
else
  skip "NCCL / DDP / FSDP multi-GPU" multi_gpu "only $NGPU GPU on this host"
fi

# ---- Tier 4: multi-node RDMA ----------------------------------------------------------------------
if [ -n "${PEER:-}" ]; then
  HCA="${HCA:-mlx5_0}"
  step "ibstat / ibv_devinfo" multi_node_rdma sh -c "ibstat > $OUT/ibstat.txt; ibv_devinfo > $OUT/ibv_devinfo.txt"
  printf '%s\n%s\n' "$(hostname -I | awk '{print $1}')" "$PEER" > "$OUT/hosts.txt"
  step "pairwise ib_write_bw" multi_node_rdma bash scripts/rdma_pairwise.sh "$OUT/hosts.txt" "$HCA" ${GID:-}
  if command -v mpirun >/dev/null && [ -x build/all_reduce_perf_mpi ]; then
    step "2-node all_reduce (RDMA)" multi_node_rdma sh -c "mpirun -np $((NGPU * 2)) -H localhost:$NGPU,$PEER:$NGPU \
      -x NCCL_DEBUG=INFO -x NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH build/all_reduce_perf_mpi -b 8 -e 8G -f 2 -g 1 \
      > $OUT/nccl-allreduce-2node.txt"
    step "2-node all_reduce (TCP A/B arm)" multi_node_rdma sh -c "mpirun -np $((NGPU * 2)) -H localhost:$NGPU,$PEER:$NGPU \
      -x NCCL_IB_DISABLE=1 -x NCCL_DEBUG=INFO build/all_reduce_perf_mpi -b 8 -e 8G -f 2 -g 1 \
      > $OUT/nccl-allreduce-2node-tcp.txt"
    step "diagnose 2-node run" multi_node_rdma sh -c "gpulab diagnose --bundle $OUT > $OUT/diagnosis.txt"
  else skip "2-node NCCL" multi_node_rdma "mpirun or build/all_reduce_perf_mpi missing (MPI_HOME=... workloads/nccl/build.sh)"; fi
else
  skip "Tier 4" multi_node_rdma "set PEER=<second node IP> (passwordless ssh, same repo path, RDMA NICs)"
fi

# ---- package --------------------------------------------------------------------------------------
python3 scripts/scrub_results.py "$OUT" >/dev/null 2>&1 || true
tar -czf "$OUT.tgz" -C results "$(basename "$OUT")"
echo
cat "$STATUS"
echo
echo "Raw evidence: $OUT  (archive: $OUT.tgz)"
