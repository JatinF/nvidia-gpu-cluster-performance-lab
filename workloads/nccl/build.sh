#!/usr/bin/env bash
# Build NVIDIA nccl-tests at a pinned commit (single-node and MPI variants).
# Usage: workloads/nccl/build.sh [CUDA_HOME=/usr/local/cuda] [MPI_HOME=/usr/lib/x86_64-linux-gnu/openmpi]
set -euo pipefail
NCCL_TESTS_REF="${NCCL_TESTS_REF:-master}"   # pin to a validated commit SHA for reproducible results
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
DEST="${DEST:-$(pwd)/build}"
SRC="$(mktemp -d)/nccl-tests"
git clone --filter=blob:none https://github.com/NVIDIA/nccl-tests.git "$SRC"
git -C "$SRC" checkout "$NCCL_TESTS_REF"
make -C "$SRC" -j"$(nproc)" CUDA_HOME="$CUDA_HOME" ${NCCL_HOME:+NCCL_HOME=$NCCL_HOME}
mkdir -p "$DEST" && cp "$SRC"/build/*_perf "$DEST"/
if [ -n "${MPI_HOME:-}" ]; then
  make -C "$SRC" clean
  make -C "$SRC" -j"$(nproc)" MPI=1 MPI_HOME="$MPI_HOME" CUDA_HOME="$CUDA_HOME" ${NCCL_HOME:+NCCL_HOME=$NCCL_HOME}
  for f in "$SRC"/build/*_perf; do cp "$f" "$DEST/$(basename "$f")_mpi"; done
fi
git -C "$SRC" rev-parse HEAD > "$DEST/NCCL_TESTS_COMMIT"
echo "nccl-tests $(cat "$DEST/NCCL_TESTS_COMMIT") built into $DEST"
