"""Architecture diagram definitions.

Writes docs/diagrams/sketch-*.svg. Edit the specs here, never the SVGs.
Output is deterministic (seeded jitter).
"""

from pathlib import Path

from sketch import write_all

OUT = Path(__file__).resolve().parent

DIAGRAMS = {
    "sketch-architecture": {
        "title": "gpu_performance_lab: evidence in, ranked diagnosis out",
        "subtitle": "Commands run through a read-only allowlist with timeouts. Evidence is "
        "live or captured; each result is tagged with the tier it came from.",
        "rows": [
            {
                "label": "Evidence sources (live or captured)",
                "color": "gray",
                "boxes": [
                    ("smi", "nvidia-smi", "-L · -q · topo -m\nnvlink -s", "white"),
                    ("sys", "Host", "lscpu · numactl\nlspci · lsblk", "white"),
                    ("rdma", "RDMA", "ibstat · ibv_devinfo\nethtool -S · perfquery",
                     "white"),
                    ("nccl", "nccl-tests", "NCCL_DEBUG=INFO", "white"),
                    ("dcgm", "DCGM + Nsight", "exporter scrapes\nnsys traces", "white"),
                ],
            },
            {
                "label": None,
                "boxes": [
                    ("exe", "execution.py", "allowlist · read-only · timeouts", "red"),
                ],
            },
            {
                "label": "Collect",
                "color": "blue",
                "boxes": [
                    ("inv", "Inventory parsers", "normalize", "blue"),
                    ("ben", "Benchmarks", "→ SQLite evidence store", "blue"),
                    ("tel", "Telemetry", None, "blue"),
                ],
            },
            {
                "label": "Diagnose",
                "color": "purple",
                "chain": True,
                "boxes": [
                    ("cor", "Correlator", "EvidenceBundle", "purple"),
                    ("rul", "Rules", "17 deterministic", "purple"),
                    ("rca", "Root cause", "rank + correlate", "purple"),
                    ("qg", "Quality gates", "tier-enforced", "yellow"),
                    ("rep", "Reports", "HTML · MD · JSON · CSV", "green"),
                ],
            },
            {
                "label": "Front ends and backends",
                "color": "gray",
                "fill": "white",
                "dash": "6 5",
                "boxes": [
                    ("cli", "gpulab CLI", None),
                    ("api", "FastAPI + React dashboard", None),
                    ("k8s", "Kubernetes", "GPU + Network Operator"),
                    ("slurm", "Slurm", "GRES"),
                ],
            },
        ],
        "edges": [
            ("smi", "exe", None),
            ("sys", "exe", None),
            ("rdma", "exe", None),
            ("nccl", "exe", None),
            ("dcgm", "exe", None),
            ("exe", "inv", None),
            ("exe", "ben", None),
            ("exe", "tel", None),
            ("inv", "cor", None),
            ("tel", "cor", None),
        ],
        "notes": ["A gate passes or fails only on evidence from its required tier; weaker "
                  "evidence leaves it SKIPPED."],
    },
}

if __name__ == "__main__":
    write_all(DIAGRAMS, OUT)
