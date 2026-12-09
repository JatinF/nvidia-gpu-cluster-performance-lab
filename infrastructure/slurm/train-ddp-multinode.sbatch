#!/bin/bash
#SBATCH --job-name=gpulab-ddp
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm-%x-%j.out
set -euo pipefail
export NCCL_DEBUG=INFO
export GPULAB_NNODES="$SLURM_NNODES"
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
srun torchrun --nnodes="$SLURM_NNODES" --nproc-per-node=8 \
  --rdzv-backend=c10d --rdzv-endpoint="$HEAD:29500" --rdzv-id="$SLURM_JOB_ID" \
  workloads/training/train_ddp.py --precision bf16 --batch-size 32 --steps 200 --checkpoint
