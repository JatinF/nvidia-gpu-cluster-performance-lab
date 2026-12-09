#!/bin/bash
#SBATCH --job-name=nccl-benchmark
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --exclusive
#SBATCH --output=results/slurm-%x-%j.out
# Adapt --mpi, partition and GPU binding to the site's Slurm build (check `srun --mpi=list`).
set -euo pipefail
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH
export GPULAB_NNODES="$SLURM_NNODES"
srun --ntasks-per-node=1 nvidia-smi topo -m || true
srun --mpi=pmix --cpu-bind=cores --gpu-bind=closest \
  ./build/all_reduce_perf_mpi -b 8 -e 8G -f 2 -g 1 -c 1
