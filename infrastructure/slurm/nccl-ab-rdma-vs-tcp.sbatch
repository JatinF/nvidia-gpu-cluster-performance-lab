#!/bin/bash
#SBATCH --job-name=nccl-ab-transport
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --output=results/slurm-%x-%j.out
# Controlled A/B: identical allocation, two arms. The transport actually used is verified from the
# NCCL INFO log by `gpulab diagnose`, not assumed from NCCL_IB_DISABLE.
set -euo pipefail
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
mkdir -p results/ab
for arm in A_default B_tcp; do
  if [ "$arm" = B_tcp ]; then export NCCL_IB_DISABLE=1; else unset NCCL_IB_DISABLE; fi
  for rep in 1 2 3; do
    srun --mpi=pmix --cpu-bind=cores --gpu-bind=closest \
      ./build/all_reduce_perf_mpi -b 1M -e 8G -f 2 -g 1 -c 1 > "results/ab/${arm}-rep${rep}.txt" 2>&1
  done
done
