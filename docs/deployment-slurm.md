# Slurm deployment

![](diagrams/06-slurm-deployment.svg)

1. Merge `infrastructure/slurm/slurm.conf.snippet` and `gres.conf.example` (`AutoDetect=nvml`) into the site
   configuration. For GPU accounting, use `AccountingStorageTRES=gres/gpu` and the NVML-enabled gather plugin.
2. Build nccl-tests with MPI: `MPI_HOME=... workloads/nccl/build.sh`.
3. Check the MPI integration: `srun --mpi=list`. Use `pmix` where available.
4. Submit:
   - `sbatch infrastructure/slurm/nccl-allreduce-2node.sbatch`
   - `sbatch infrastructure/slurm/nccl-ab-rdma-vs-tcp.sbatch` (3 repetitions per arm)
   - `sbatch infrastructure/slurm/train-ddp-multinode.sbatch`
5. Analyse: `gpulab diagnose --bundle <dir with nccl output + debug log>`; GPU-hours from
   `sacct --parsable2 -o JobID,JobName,State,Elapsed,AllocTRES,NodeList` via `schedulers.slurm.gpu_hours`.

`gpulab render slurm --nodes N --gpus G --partition P` generates new scripts. `schedulers.slurm.submit`
refuses to run unless the operator approves (`GPULAB_ALLOW_MUTATION=1` and `approved=True`).
Exclusive allocation (`--exclusive`) is on by default for benchmarks so neighbours do not skew results.
