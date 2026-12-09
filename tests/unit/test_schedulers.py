import json

import pytest
import yaml

from gpu_performance_lab.config import load_profile
from gpu_performance_lab.execution import CommandRefused
from gpu_performance_lab.schedulers import kubernetes, local, slurm
from tests.conftest import read

DIGEST = "ghcr.io/x/gpulab@sha256:" + "0" * 64


def test_benchmark_job_structure():
    job = kubernetes.benchmark_job(image=DIGEST, gpus=2)
    c = job["spec"]["template"]["spec"]["containers"][0]
    assert job["kind"] == "Job" and job["spec"]["backoffLimit"] == 0
    assert c["resources"]["limits"]["nvidia.com/gpu"] == 2
    assert c["args"][:3] == ["benchmark", "--suite", "nccl"]


def test_benchmark_job_requires_digest():
    with pytest.raises(ValueError):
        kubernetes.benchmark_job(image="gpu-performance-lab:latest")


def test_benchmark_job_rdma_adds_ipc_lock_and_resource():
    job = kubernetes.benchmark_job(image=DIGEST, rdma_resource="rdma/rdma_shared_device_a")
    c = job["spec"]["template"]["spec"]["containers"][0]
    assert c["resources"]["limits"]["rdma/rdma_shared_device_a"] == 1
    assert c["securityContext"]["capabilities"]["add"] == ["IPC_LOCK"]


def test_benchmark_job_tolerations_and_selector():
    job = kubernetes.benchmark_job(image=DIGEST, node_selector={"nvidia.com/gpu.product": "H100"})
    spec = job["spec"]["template"]["spec"]
    assert spec["tolerations"][0]["key"] == "nvidia.com/gpu"
    assert spec["nodeSelector"] == {"nvidia.com/gpu.product": "H100"}


def test_pytorchjob_multi_node():
    pj = kubernetes.pytorchjob("t", DIGEST, nodes=4, gpus_per_node=8, mode="fsdp")
    specs = pj["spec"]["pytorchReplicaSpecs"]
    assert specs["Worker"]["replicas"] == 3
    cmd = specs["Master"]["template"]["spec"]["containers"][0]["command"]
    assert "--nproc-per-node=8" in cmd and cmd[2].endswith("train_fsdp.py")


def test_pytorchjob_single_node_has_no_workers():
    assert "Worker" not in kubernetes.pytorchjob("t", DIGEST, nodes=1, gpus_per_node=8)["spec"]["pytorchReplicaSpecs"]


def test_to_yaml_multi_doc():
    text = kubernetes.to_yaml(kubernetes.benchmark_job(image=DIGEST), {"kind": "X"})
    docs = list(yaml.safe_load_all(text))
    assert len(docs) == 2 and docs[0]["kind"] == "Job"


@pytest.fixture(scope="module")
def nodes():
    return kubernetes.parse_nodes(read("scheduler/kubectl-nodes.json"))


def test_parse_nodes(nodes):
    a1 = next(n for n in nodes if n["name"] == "gpu-a1")
    assert a1["gpu_allocatable"] == 8 and a1["gpu_product"] == "NVIDIA-H100-80GB-HBM3"
    assert a1["rdma_resources"] == {"rdma/rdma_shared_device_a": "1k"} and a1["rack"] == "r1"


def test_parse_nodes_mig_and_ready(nodes):
    mig = next(n for n in nodes if n["name"] == "gpu-mig")
    assert mig["mig_resources"] == {"nvidia.com/mig-1g.10gb": 7}
    assert not next(n for n in nodes if n["name"] == "gpu-b2")["ready"]


def test_place_ranks_same_rack(nodes):
    p = kubernetes.place_ranks(nodes, 16, 8)
    assert p["feasible"] and p["group"] == "r1" and p["nodes"] == ["gpu-a1", "gpu-a2"]


def test_place_ranks_spans_racks(nodes):
    p = kubernetes.place_ranks(nodes, 24, 8)
    assert p["feasible"] and p["spans_groups"] == 2


def test_place_ranks_infeasible(nodes):
    assert not kubernetes.place_ranks(nodes, 64, 8)["feasible"]


def test_allocation_matches():
    pod = json.dumps({"spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": "4"}}}]}})
    assert kubernetes.allocation_matches(4, pod)["match"]
    assert not kubernetes.allocation_matches(8, pod)["match"]


def test_sbatch_script_contents():
    s = slurm.sbatch_script(nodes=2, gpus_per_node=4, partition="gpu", env={"NCCL_IB_HCA": "mlx5_0,mlx5_1"})
    for needle in ("#SBATCH --nodes=2", "#SBATCH --gres=gpu:4", "#SBATCH --ntasks-per-node=4", "#SBATCH --exclusive",
                   "#SBATCH --partition=gpu", "srun --mpi=pmix", "--gpu-bind=closest", "export NCCL_DEBUG=INFO",
                   "export NCCL_IB_HCA=mlx5_0,mlx5_1", "all_reduce_perf_mpi"):
        assert needle in s


def test_sbatch_rejects_bad_env_name():
    with pytest.raises(ValueError):
        slurm.sbatch_script(env={"BAD;rm": "x"})


def test_sbatch_quotes_command():
    s = slurm.sbatch_script(command=["echo", "a b; rm -rf /"])
    assert "'a b; rm -rf /'" in s


def test_gres_conf():
    assert "AutoDetect=nvml" in slurm.gres_conf("n1", 8)
    manual = slurm.gres_conf("n1", 2, autodetect=None, nic_cpus={0: "0-27"})
    assert "File=/dev/nvidia0 Cores=0-27" in manual and "File=/dev/nvidia1\n" in manual


def test_parse_sinfo():
    rows = slurm.parse_sinfo(read("scheduler/sinfo.txt"))
    assert rows[0] == {"node": "sim-node01", "partition": "gpu", "state": "idle", "gpu_type": "h100", "gpus": 8,
                       "cpus": 224, "memory_mb": 2063000}
    assert rows[2]["gpus"] == 8 and rows[3]["gpus"] == 0


def test_parse_squeue():
    rows = slurm.parse_squeue(read("scheduler/squeue.txt"))
    assert rows[1]["state"] == "PENDING" and rows[1]["reason_or_nodelist"] == "(Resources)"


def test_parse_sacct_and_gpu_hours():
    rows = slurm.parse_sacct(read("scheduler/sacct.txt"))
    assert rows[0]["alloc_gpus"] == 8 and rows[2]["alloc_gpus"] == 16
    assert rows[2]["elapsed_s"] == 93600
    # 8 GPUs x 12.5 min + 16 x 26 h + 1 x 45m10s
    assert slurm.gpu_hours(rows) == pytest.approx(8 * 750 / 3600 + 16 * 26 + 2710 / 3600, rel=1e-3)


@pytest.mark.parametrize("s,sec", [("00:01:00", 60), ("45:10", 2710), ("1-00:00:00", 86400), ("", None)])
def test_elapsed(s, sec):
    assert slurm.elapsed_to_seconds(s) == sec


def test_submit_refused_without_approval():
    with pytest.raises(CommandRefused):
        slurm.submit("job.sh")


def test_preflight_cpu_host():
    caps = {"torch": True, "nvidia_driver": False, "gpu_count": 0, "nodes": 1, "fio": False}
    pf = local.preflight(load_profile("h100-reference"), caps)
    assert not pf["ready"] and "nvidia_driver" in pf["missing_profile_capabilities"]
    assert all(s["status"] == "SKIPPED" for s in pf["suites"] if s["suite"] != "discovery")
    assert pf["hardware_profile_verified"] is False


def test_preflight_simulation_ready():
    caps = {"torch": True, "gpu_count": 0, "nodes": 1, "fio": True}
    assert local.preflight(load_profile("cpu-simulation"), caps)["ready"]


def test_detect_capabilities_shape():
    caps = local.detect_capabilities(gpu_count=0)
    assert caps["gpu_count"] == 0 and "torch" in caps and "nvidia_driver" in caps
