"""Draw the architecture diagrams as hand-drawn (sketch-style) SVGs into docs/diagrams/.

Deterministic: every stroke's jitter comes from a seeded RNG, so re-running produces identical files.
    python scripts/draw_diagrams.py
"""

from __future__ import annotations

import math
import random
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "diagrams"
FONT = "'Segoe Print', 'Comic Sans MS', 'Chalkboard SE', 'Comic Neue', cursive"
INK = "#1e1e1e"
MUTED = "#5f6368"
FILLS = {
    "blue": "#d6e6fb", "orange": "#fde0cf", "green": "#d5f0da", "yellow": "#fdf0c4",
    "gray": "#ececec", "purple": "#e9e0fa", "red": "#fbd5d5", "white": "#ffffff",
}
ACCENT = {"blue": "#1c6dd0", "orange": "#e8590c", "green": "#2f9e44", "red": "#d6336c", "purple": "#7048e8",
          "gray": "#868e96", "ink": INK}


def esc(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Sketch:
    def __init__(self, w: int, h: int, title: str, subtitle: str = "", seed: int = 7):
        self.w, self.h, self.title, self.subtitle = w, h, title, subtitle
        self.r = random.Random(seed)
        self.out: list[str] = []
        self.boxes: dict[str, tuple[float, float, float, float]] = {}

    # ---- primitives -------------------------------------------------------------------------------
    def j(self, a: float = 1.5) -> float:
        return self.r.uniform(-a, a)

    def _curve(self, x1, y1, x2, y2, rough=1.0, bend=0.0) -> str:
        L = math.hypot(x2 - x1, y2 - y1) or 1.0
        nx, ny = -(y2 - y1) / L, (x2 - x1) / L
        off = min(3.0, L * 0.012) * rough
        parts = []
        for _ in range(2):
            ax, ay = x1 + self.j(1.1 * rough), y1 + self.j(1.1 * rough)
            bx, by = x2 + self.j(1.1 * rough), y2 + self.j(1.1 * rough)
            k = bend + self.r.uniform(-off, off)
            mx, my = (ax + bx) / 2 + nx * k, (ay + by) / 2 + ny * k
            parts.append(f"M{ax:.1f},{ay:.1f} Q{mx:.1f},{my:.1f} {bx:.1f},{by:.1f}")
        return " ".join(parts)

    def _stroke(self, d, color=INK, width=1.6, dash=None, opacity=1.0):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
                        f'stroke-linecap="round" stroke-linejoin="round"{da} opacity="{opacity}"/>')

    def line(self, p1, p2, color=INK, width=1.6, dash=None, rough=1.0):
        self._stroke(self._curve(*p1, *p2, rough=rough), color, width, dash)

    def polyline(self, pts, color=INK, width=1.6, dash=None, head=True):
        for a, b in zip(pts, pts[1:]):
            self._stroke(self._curve(*a, *b, rough=0.7), color, width, dash)
        if head:
            self._head(pts[-2], pts[-1], color, width)

    def _head(self, frm, to, color, width):
        ang = math.atan2(to[1] - frm[1], to[0] - frm[0])
        for s in (1, -1):
            a = ang + math.pi - s * 0.45
            hx, hy = to[0] + 13 * math.cos(a), to[1] + 13 * math.sin(a)
            self._stroke(self._curve(hx, hy, *to, rough=0.4), color, width)

    def text(self, x, y, s, size=16, anchor="middle", color=INK, weight=400):
        lines = s.split("\n")
        lh = size * 1.28
        y0 = y - (len(lines) - 1) * lh / 2
        for i, ln in enumerate(lines):
            self.out.append(f'<text x="{x:.1f}" y="{y0 + i * lh:.1f}" font-size="{size}" text-anchor="{anchor}" '
                            f'dominant-baseline="central" fill="{color}" font-weight="{weight}">{esc(ln)}</text>')

    def _rect_path(self, x, y, w, h):
        o = 4
        r = self.r.random
        return " ".join([
            self._curve(x - o * r(), y, x + w + o * r(), y),
            self._curve(x + w, y - o * r(), x + w, y + h + o * r()),
            self._curve(x + w + o * r(), y + h, x - o * r(), y + h),
            self._curve(x, y + h + o * r(), x, y - o * r()),
        ])

    # ---- shapes -----------------------------------------------------------------------------------
    def box(self, key, x, y, w, h, label, fill="blue", sub=None, size=17, sub_size=13.5, dash=None,
            stroke=INK, width=1.7):
        pts = [(x + self.j(2), y + self.j(2)), (x + w + self.j(2), y + self.j(2)),
               (x + w + self.j(2), y + h + self.j(2)), (x + self.j(2), y + h + self.j(2))]
        self.out.append('<polygon points="%s" fill="%s"/>' % (
            " ".join(f"{a:.1f},{b:.1f}" for a, b in pts), FILLS.get(fill, fill)))
        self._stroke(self._rect_path(x, y, w, h), stroke, width, dash)
        nl = len(label.split("\n"))
        ns = len(sub.split("\n")) if sub else 0
        lh, slh = size * 1.28, sub_size * 1.28
        gap = 6 if sub else 0
        top = y + h / 2 - (nl * lh + gap + ns * slh) / 2
        self.text(x + w / 2, top + nl * lh / 2, label, size, weight=600)
        if sub:
            self.text(x + w / 2, top + nl * lh + gap + ns * slh / 2, sub, sub_size, color="#3c4043")
        if key:
            self.boxes[key] = (x, y, w, h)

    def group(self, x, y, w, h, label, color="gray", size=18):
        c = ACCENT.get(color, color)
        self._stroke(self._rect_path(x, y, w, h), c, 1.5, dash="9 7", opacity=0.9)
        self.text(x + 14, y + 20, label, size, anchor="start", color=c, weight=600)

    def note(self, x, y, s, size=14, anchor="start", color=MUTED):
        self.text(x, y, s, size, anchor=anchor, color=color)

    # ---- connectors -------------------------------------------------------------------------------
    def _anchor(self, ref, toward):
        if isinstance(ref, tuple):
            return ref
        x, y, w, h = self.boxes[ref]
        cx, cy = x + w / 2, y + h / 2
        dx, dy = toward[0] - cx, toward[1] - cy
        if dx == 0 and dy == 0:
            return cx, cy
        t = min((w / 2 + 7) / abs(dx) if dx else 1e9, (h / 2 + 7) / abs(dy) if dy else 1e9)
        return cx + dx * t, cy + dy * t

    def _center(self, ref):
        if isinstance(ref, tuple):
            return ref
        x, y, w, h = self.boxes[ref]
        return x + w / 2, y + h / 2

    def arrow(self, a, b, label=None, color="ink", dash=None, bend=0.0, both=False, width=1.7,
              lpos=0.5, loff=(0, -14), lsize=13.5, head=True):
        c = ACCENT.get(color, color)
        ca, cb = self._center(a), self._center(b)
        p1, p2 = self._anchor(a, cb), self._anchor(b, ca)
        L = math.hypot(p2[0] - p1[0], p2[1] - p1[1]) or 1
        nx, ny = -(p2[1] - p1[1]) / L, (p2[0] - p1[0]) / L
        ctrl = ((p1[0] + p2[0]) / 2 + nx * bend, (p1[1] + p2[1]) / 2 + ny * bend)
        self._stroke(self._curve(*p1, *p2, rough=0.6, bend=bend), c, width, dash)
        if head:
            self._head(ctrl if bend else p1, p2, c, width)
        if both:
            self._head(ctrl if bend else p2, p1, c, width)
        if label:
            t = lpos
            lx = (1 - t) ** 2 * p1[0] + 2 * (1 - t) * t * ctrl[0] + t * t * p2[0]
            ly = (1 - t) ** 2 * p1[1] + 2 * (1 - t) * t * ctrl[1] + t * t * p2[1]
            self.text(lx + loff[0], ly + loff[1], label, lsize, color=c if color != "ink" else MUTED)

    def legend(self, x, y, items, gap=250):
        for i, (label, color, dash) in enumerate(items):
            lx = x + i * gap
            self.line((lx, y), (lx + 40, y), ACCENT.get(color, color), 2.6, dash, rough=0.4)
            self.note(lx + 50, y, label, 14, color=INK)

    # ---- output -----------------------------------------------------------------------------------
    def svg(self) -> str:
        head = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}" role="img" aria-label="{esc(self.title)}">',
            f"<title>{esc(self.title)}</title>",
            f'<rect x="0" y="0" width="{self.w}" height="{self.h}" rx="14" fill="#fffdf8"/>',
        ]
        self.text(36, 36, self.title, 26, anchor="start", weight=700)
        if self.subtitle:
            self.note(36, 66, self.subtitle, 14.5)
        return "\n".join(head + self.out + ["</svg>"]) + "\n"


# =====================================================================================================
def system_architecture() -> Sketch:
    d = Sketch(1400, 1000, "GPU Cluster Performance Lab: system architecture",
               "Interfaces drive one core library; evidence is captured read-only and every result carries its evidence tier.")
    d.group(40, 90, 1320, 130, "Interfaces", "blue")
    for k, x, lab, sub in [("cli", 70, "gpulab CLI", "discover · benchmark · diagnose\nqualify · report · render"),
                           ("api", 390, "FastAPI service", "read-only GET endpoints\nbearer token for runs"),
                           ("dash", 710, "React dashboard", "scenarios · charts\nfindings · gates"),
                           ("gha", 1030, "GitHub Actions", "CI · security scans\nmanual GPU runner")]:
        d.box(k, x, 125, 280, 80, lab, "blue", sub)
    d.arrow("dash", "api", "/api", lpos=0.5, loff=(0, -16))

    d.group(40, 260, 1320, 420, "gpu_performance_lab (core library)", "ink")
    d.box("exec", 70, 300, 260, 110, "execution.py", "yellow", "argv allowlist · no shell\ntimeouts · read-only\nmutation = double opt-in")
    d.box("sched", 70, 440, 260, 90, "schedulers/", "blue", "local · Kubernetes · Slurm\nrender + preflight")
    d.box("store", 70, 560, 260, 90, "SQLite evidence store", "gray", "results · provenance\ncommand records")
    d.box("inv", 370, 300, 300, 90, "inventory/", "blue", "nvidia-smi · topo -m · lspci\nNUMA · ibstat · lsblk parsers")
    d.box("bench", 700, 300, 300, 90, "benchmarks/", "blue", "NCCL · RDMA perftest · training\ninference · storage")
    d.box("tel", 1030, 300, 300, 90, "telemetry/", "blue", "DCGM · Prometheus\nNsight · fabric counters")
    d.box("corr", 370, 430, 960, 60, "diagnostics/correlator: EvidenceBundle (parsed evidence + evidence tier)", "purple")
    d.box("rules", 370, 540, 220, 110, "rules.py", "orange", "17 deterministic rules\nconfidence =\ncorroborating signals")
    d.box("rca", 620, 540, 220, 110, "root_cause.py", "orange", "rank findings\nsymptom → cause\nLLM text optional")
    d.box("gates", 870, 540, 220, 110, "qualification/", "green", "10 gates · tier check\nQUALIFIED / NOT /\nINCOMPLETE")
    d.box("rep", 1120, 540, 210, 110, "reporting/", "green", "HTML · Markdown\nJSON · CSV")
    d.arrow("exec", "inv")
    for k in ("inv", "bench", "tel"):
        d.arrow(k, (d._center(k)[0], 423))
    d.arrow((480, 497), "rules")
    d.arrow("rules", "rca")
    d.arrow("rca", "gates")
    d.arrow("gates", "rep")
    d.arrow("exec", "sched")
    d.arrow("sched", "store")
    for x in (200, 530, 1170):
        d.arrow((x, 212), (x, 253))

    d.group(40, 720, 640, 250, "Evidence sources (live or captured)", "gray")
    items = ["nvidia-smi\ntopo -m", "lspci · lscpu\nnumactl", "ibstat · ethtool\nperftest", "nccl-tests\nNCCL_DEBUG",
             "DCGM\nexporter", "Nsight\nSystems", "fio · gdsio\ncheckpoints", "DDP · FSDP\nvLLM · Triton"]
    for i, it in enumerate(items):
        d.box(None, 60 + (i % 4) * 155, 760 + (i // 4) * 100, 140, 80, it, "white", size=14.5)
    d.group(720, 720, 300, 250, "Execution backends", "gray")
    for i, (lab, sub) in enumerate([("local host", None), ("Kubernetes", "GPU + Network Operator"), ("Slurm", "GRES · srun --mpi=pmix")]):
        d.box(None, 740, 755 + i * 70, 260, 58, lab, "white", sub, size=15, sub_size=12.5)
    d.group(1060, 720, 300, 250, "Outputs", "green")
    d.box("out1", 1080, 760, 260, 70, "customer reports", "white", "decision · findings · limits", size=15)
    d.box("out2", 1080, 860, 260, 80, "Prometheus · Grafana", "white", "dashboards · alerts\n→ runbooks", size=15)
    d.arrow((360, 714), (360, 686), "read-only capture", loff=(95, 0))
    d.arrow((870, 714), (870, 686), "launch jobs", both=True, loff=(70, 0))
    d.arrow("rep", "out1")
    return d


def diagnosis_flow() -> Sketch:
    d = Sketch(1400, 680, "Diagnosis pipeline: from raw tool output to a qualification decision",
               "Parsers take text, not processes: live runs, customer captures and synthetic fixtures all use the same code.")
    steps = [("s1", "Evidence bundle", "captured files\nor live tools", "gray"),
             ("s2", "Parsers", "text → typed models\nno subprocess", "blue"),
             ("s3", "EvidenceBundle", "inventory · NCCL\nDCGM · counters\nworkload JSON", "purple"),
             ("s4", "17 rules", "fire only on\nobserved evidence", "orange"),
             ("s5", "Root-cause ranking", "severity × confidence\nsymptom → explained_by", "orange"),
             ("s6", "Gates + report", "tier-enforced\nQUALIFIED / NOT /\nINCOMPLETE", "green")]
    for i, (k, lab, sub, f) in enumerate(steps):
        d.box(k, 40 + i * 225, 110, 195, 120, lab, f, sub, size=16)
    for a, b in zip(steps, steps[1:]):
        d.arrow(a[0], b[0])

    d.group(40, 280, 1320, 370, "Worked example: rdma-fallback scenario (synthetic fixture)", "orange")
    sig = [("NCCL log: channels via NET/Socket", "orange"),
           ("env: NCCL_IB_DISABLE=1", "orange"),
           ("ibstat: 8 RDMA ports Active", "blue"),
           ("busbw 94% below baseline", "red")]
    for i, (t, f) in enumerate(sig):
        d.box(f"g{i}", 70, 330 + i * 75, 340, 58, t, f, size=15.5)
    d.box("f1", 540, 400, 320, 130, "GPU-NET-001", "red", "RDMA transport fallback\nto TCP sockets\nconfidence: high (4 signals)", size=19)
    for i in range(4):
        d.arrow((412, 359 + i * 75), "f1")
    d.box("sy1", 990, 330, 340, 80, "GPU-NET-002 low busbw", "gray", "symptom", dash="6 5", size=15.5)
    d.box("sy2", 990, 450, 340, 80, "GPU-NET-003 high latency", "gray", "symptom", dash="6 5", size=15.5)
    d.box(None, 990, 565, 340, 62, "validate first:", "white", "ibv_devinfo · rdma link · NCCL env", size=14.5)
    d.arrow("sy1", "f1", "explained_by", dash="6 5", loff=(0, -16))
    d.arrow("sy2", "f1", "explained_by", dash="6 5", loff=(0, 16))
    return d


def tiers_and_gates() -> Sketch:
    d = Sketch(1400, 720, "Evidence tiers and qualification gates",
               "A skipped or not-run gate is never counted as passed. Synthetic evidence can never qualify hardware.")
    tiers = [("synthetic_fixture", "seeded tool-format fixtures", "gray"),
             ("cpu_measurement", "CPU torch · Gloo DDP/FSDP", "yellow"),
             ("single_gpu", "CUDA · DCGM · Nsight · vLLM", "green"),
             ("multi_gpu", "intra-node NCCL · NVLink", "green"),
             ("multi_node_rdma", "inter-node NCCL · IB/RoCE · GDR", "green")]
    for i, (t, sub, f) in enumerate(tiers):
        d.box(f"t{i}", 60 + i * 55, 590 - i * 105, 330, 75, f"{i + 1}. {t}", f, sub, size=16.5)
    d.arrow((632, 650), (632, 180), color="gray")
    d.text(632, 140, "stronger\nevidence", 13.5, color=MUTED)
    d.note(60, 680, "hardware tiers satisfy weaker hardware tiers · synthetic ≠ CPU ≠ GPU", 14)

    d.box("q1", 680, 110, 360, 70, "evidence tier ≥ profile's\nrequired tier?", "yellow", size=16)
    d.box("skip", 1090, 100, 270, 90, "SKIPPED", "gray", "logic result reported,\nnever counted as PASS", size=17)
    d.box("q2", 680, 230, 360, 60, "measurement present?", "yellow", size=16)
    d.box("nr", 1090, 225, 270, 70, "NOT RUN", "gray", "reason recorded", size=17)
    d.box("q3", 680, 340, 360, 60, "within threshold?", "yellow", size=16)
    d.box("pass", 680, 455, 160, 60, "PASS", "green", size=18)
    d.box("fail", 880, 455, 160, 60, "FAIL", "red", size=18)
    d.box("dec", 1090, 330, 270, 170, "Decision", "purple",
          "any mandatory FAIL\n→ NOT QUALIFIED\nelse any SKIPPED / NOT RUN\n→ INCOMPLETE\nelse → QUALIFIED", size=17)
    d.arrow("q1", "skip", "no")
    d.arrow("q1", "q2", "yes", loff=(22, 0))
    d.arrow("q2", "nr", "no")
    d.arrow("q2", "q3", "yes", loff=(22, 0))
    d.arrow("q3", "pass", "yes", loff=(-18, -4))
    d.arrow("q3", "fail", "no", loff=(18, -4))
    d.note(680, 560, "cpu-simulation profile → \"QUALIFIED (SOFTWARE SIMULATION ONLY)\"", 14)
    d.note(680, 590, "h100 / h200 / blackwell profiles + synthetic data → INCOMPLETE", 14)
    return d


def node_topology() -> Sketch:
    d = Sketch(1400, 760, "GPU · NIC · NUMA topology and NCCL transport paths",
               "Transport is read from NCCL_DEBUG=INFO channel lines, never assumed from configuration.")

    def node(ox, name, gpu0):
        d.group(ox, 90, 560, 540, name, "ink")
        d.box(None, ox + 30, 130, 500, 48, "NVLink / NVSwitch  (P2P, intra-node)", "purple", size=15.5)
        for i in range(4):
            x = ox + 30 + i * 130
            d.box(f"{name}g{i}", x, 220, 110, 60, f"GPU{gpu0 + i}", "green", size=16)
            d.box(f"{name}p{i}", x, 330, 110, 50, "PCIe sw", "gray", size=14)
            d.box(f"{name}n{i}", x, 430, 110, 55, f"mlx5_{gpu0 + i}", "blue", size=15)
            d.line((x + 55, 180), (x + 55, 218), ACCENT["purple"], 2.2)
            d.line((x + 55, 282), (x + 55, 328))
            d.line((x + 55, 382), (x + 55, 428))
        d.box(f"{name}c0", ox + 30, 540, 240, 60, "CPU0 · NUMA 0", "yellow", size=15.5)
        d.box(f"{name}c1", ox + 290, 540, 240, 60, "CPU1 · NUMA 1", "yellow", size=15.5)
        for i, c in ((0, 0), (1, 0), (2, 1), (3, 1)):
            d.line((ox + 30 + i * 130 + 55, 487), (ox + 30 + c * 260 + 60 + (i % 2) * 120, 538), MUTED, 1.4, "4 4")

    node(40, "node A", 0)
    node(800, "node B", 4)
    d.box("fab", 612, 410, 176, 95, "IB / RoCE\nfabric", "orange", "leaf · spine", size=16)
    # GPUDirect RDMA path: GPU3(A) -> PCIe -> NIC3 -> fabric -> NIC4(B) -> GPU4(B)
    o = ACCENT["orange"]
    d.polyline([(572, 250), (586, 250), (586, 457), (610, 457)], o, 3.2, head=False)
    d.polyline([(790, 457), (814, 457), (814, 250), (828, 250)], o, 3.2)
    d.text(700, 385, "GPUDirect RDMA\nNET/IB GDRDMA", 13.5, color=o, weight=600)
    # socket fallback: GPU1(A) -> host memory (CPU0) -> TCP -> NIC -> fabric
    rd = ACCENT["red"]
    d.polyline([(208, 282), (208, 538)], rd, 2.6, "8 6")
    d.polyline([(270, 600), (590, 600), (650, 507)], rd, 2.6, "8 6")
    d.text(430, 648, "fallback: NET/Socket via host memory + TCP (GPU-NET-001)", 13.5, color=rd)
    d.legend(60, 680, [("NVLink / P2P", "purple", None), ("GPUDirect RDMA", "orange", None),
                       ("socket fallback", "red", "8 6"), ("PCIe root complex → NUMA node", "gray", "4 4")], gap=270)
    d.note(60, 730, "Checks: nvidia-smi topo -m (PIX/PXB best, SYS = crosses CPU link) · lspci LnkSta vs LnkCap · "
                    "nvidia-smi nvlink -s · ibstat rate/width", 14)
    return d


def kubernetes() -> Sketch:
    d = Sketch(1400, 800, "Kubernetes deployment",
               "Manifests are rendered, not applied. Images are pinned by sha256 digest; the Helm chart refuses to render without one.")
    d.group(40, 90, 1320, 680, "Kubernetes cluster", "blue")
    d.box("cp", 70, 130, 250, 70, "control plane", "gray", "kube-apiserver · scheduler", size=16)
    d.box("kto", 70, 400, 250, 70, "Training Operator", "purple", "PyTorchJob CRD → pods", size=16)
    d.box("api", 70, 255, 250, 110, "gpulab API (Helm)", "blue", "image@sha256 digest\nread-only + token\napply needs approval", size=16)
    d.box("prom", 70, 510, 250, 90, "Prometheus + Grafana", "yellow", "scrapes dcgm-exporter\nalerts → runbooks", size=16)
    d.group(360, 130, 980, 130, "Operators (cluster-wide)", "gray", size=16)
    d.box("gpuop", 380, 165, 460, 80, "NVIDIA GPU Operator", "green",
          "driver · toolkit · device plugin\nDCGM exporter · GFD labels · MIG manager", size=16, sub_size=13)
    d.box("netop", 860, 165, 460, 80, "NVIDIA Network Operator", "orange",
          "RDMA shared device plugin · peermem\nNicClusterPolicy", size=16, sub_size=13)
    d.group(360, 290, 470, 460, "node-1  (8 GPU · 8 RDMA NIC)", "ink", size=16)
    d.group(870, 290, 470, 460, "node-2  (8 GPU · 8 RDMA NIC)", "ink", size=16)
    d.box("nccl", 380, 330, 430, 70, "nccl-tests Job", "blue", "1 pod · 8 GPUs · IPC_LOCK", size=16)
    d.box("m", 380, 425, 430, 70, "PyTorchJob master", "green", "torchrun · DDP / FSDP · NCCL", size=16)
    d.box("dc1", 380, 520, 430, 60, "dcgm-exporter (DaemonSet)", "yellow", size=15)
    d.box("mig", 380, 605, 430, 75, "MIG inference smoke", "purple", "vLLM on a MIG slice", size=16)
    d.box("res", 890, 330, 430, 70, "allocatable resources", "gray", "nvidia.com/gpu: 8 · rdma/rdma_shared_device_a", size=16)
    d.box("w", 890, 425, 430, 70, "PyTorchJob worker", "green", "torchrun · DDP / FSDP · NCCL", size=16)
    d.box("dc2", 890, 520, 430, 60, "dcgm-exporter (DaemonSet)", "yellow", size=15)
    d.box(None, 890, 605, 430, 75, "placement check", "white",
          "allocation_matches(pod limit, nvidia-smi -L)\nrank packing by NVLink clique / rack", size=15, sub_size=12.5)
    d.arrow("kto", "m")
    d.arrow("m", "w", "NCCL over GPUDirect RDMA", color="orange", both=True, width=2.6, loff=(0, -48), lsize=12.5)
    d.arrow("dc1", "prom")
    d.arrow("api", "cp", "render only", dash="6 5", loff=(55, 0))
    d.arrow((760, 250), (760, 322), "installs", loff=(38, 0))
    d.arrow((1270, 250), (1270, 322), "installs", loff=(38, 0))
    return d


def slurm() -> Sketch:
    d = Sketch(1400, 700, "Slurm deployment",
               "Benchmarks run --exclusive so neighbours do not skew results; submission requires explicit operator approval.")
    d.box("render", 60, 110, 270, 90, "gpulab render slurm", "blue", "sbatch scripts · gres.conf\nfrom a profile", size=16)
    d.box("login", 60, 270, 270, 90, "login node", "gray", "sbatch nccl-ab-rdma-vs-tcp\n(operator approval)", size=16)
    d.box("ctld", 400, 270, 260, 90, "slurmctld", "yellow", "GRES gpu:8 · --exclusive", size=16)
    d.box("dbd", 400, 430, 260, 80, "slurmdbd", "gray", "sacct → GPU-hours", size=16)
    d.group(720, 90, 640, 440, "compute nodes  (srun --mpi=pmix)", "ink", size=16)
    d.box("n1", 750, 135, 280, 140, "node-01", "green", "slurmd · 8 GPU · 8 NIC\ngres.conf AutoDetect=nvml\nnccl-tests / torchrun", size=17)
    d.box("n2", 1050, 135, 280, 140, "node-02", "green", "slurmd · 8 GPU · 8 NIC\ngres.conf AutoDetect=nvml\nnccl-tests / torchrun", size=17)
    d.box("fab", 750, 320, 580, 55, "InfiniBand / RoCE fabric", "orange", size=16)
    d.box("fs", 750, 420, 580, 80, "shared filesystem", "gray", "nccl output · NCCL_DEBUG=INFO logs · metrics JSON", size=16)
    d.box("diag", 400, 580, 560, 80, "gpulab diagnose · qualify · report", "green", "root cause · gates · customer report", size=17)
    d.arrow("render", "login")
    d.arrow("login", "ctld", "sbatch")
    d.arrow("ctld", (714, 315), "allocate", loff=(0, -14))
    d.arrow("ctld", "dbd")
    d.line((890, 277), (890, 318), ACCENT["orange"], 2.6)
    d.line((1190, 277), (1190, 318), ACCENT["orange"], 2.6)
    d.arrow((1040, 377), (1040, 413), "logs", loff=(28, 0))
    d.arrow("fs", "diag")
    d.arrow("dbd", "diag", "GPU-hours", loff=(-48, 0))
    return d


def ci_cd() -> Sketch:
    d = Sketch(1400, 660, "CI/CD and evidence pipeline",
               "Hosted CI proves software (Tier 1). Hardware tiers run only on a self-hosted GPU runner, triggered manually.")
    d.box("push", 50, 270, 190, 80, "git push / PR", "gray", size=17)
    d.group(290, 90, 1070, 230, "ci.yml  (ubuntu, Python 3.10 + 3.12)", "blue", size=16)
    row1 = [("ruff lint", None), ("fixtures\nreproducible", "git diff --exit-code"), ("pytest", "coverage ≥ 85%"),
            ("Tier 1 demo", "simulate · qualify\nreport · NCCL skip")]
    for i, (lab, sub) in enumerate(row1):
        d.box(f"c{i}", 310 + i * 260, 130, 230, 80, lab, "blue", sub, size=16)
    for i in range(3):
        d.arrow(f"c{i}", f"c{i + 1}")
    for i, (lab, sub) in enumerate([("dashboard", "tsc + vite build"), ("Helm lint", "digest required"),
                                    ("container", "build + smoke test")]):
        d.box(None, 310 + i * 260, 230, 230, 70, lab, "white", sub, size=16)
    d.group(290, 340, 1070, 125, "security.yml  (push · PR · weekly)", "purple", size=16)
    for i, (lab, sub) in enumerate([("pip-audit", "Python deps"), ("bandit", "source scan"),
                                    ("npm audit", "dashboard deps"), ("gitleaks", "full git history")]):
        d.box(None, 310 + i * 260, 385, 230, 65, lab, "purple", sub, size=16)
    d.group(290, 490, 1070, 140, "gpu-benchmark.yml  (workflow_dispatch only)", "orange", size=16)
    for i, (k, lab, sub, f) in enumerate([("h0", "self-hosted runner", "label: gpu", "orange"),
                                          ("h1", "discover · preflight", "raw capture saved", "orange"),
                                          ("h2", "nccl-tests · training", "pytest tests/hardware", "orange"),
                                          ("h3", "results/\nhardware-validated", "raw logs + provenance", "green")]):
        d.box(k, 310 + i * 260, 525, 230, 85, lab, f, sub, size=16)
    for i in range(3):
        d.arrow(f"h{i}", f"h{i + 1}")
    d.arrow("push", (288, 200))
    d.arrow("push", (288, 405))
    d.arrow("push", (288, 560), "manual", dash="6 5", loff=(-40, 0))
    return d


def safety_model() -> Sketch:
    d = Sketch(1400, 640, "Safety model: read-only by default, double opt-in to change anything",
               "Diagnostics never modify hosts, fabrics or clusters unless an operator explicitly allows it.")
    d.group(40, 90, 640, 520, "Command execution  (execution.py)", "ink", size=16)
    d.box("r0", 80, 130, 290, 55, "run(argv, timeout)", "blue", size=16)
    d.box("r1", 80, 225, 290, 60, "executable in allowlist?", "yellow", size=16)
    d.box("r2", 80, 325, 290, 60, "mutating subcommand?", "yellow", size=16)
    d.box("r3", 80, 425, 290, 75, "allow_mutation=True AND\nGPULAB_ALLOW_MUTATION=1?", "yellow", size=15)
    d.box("r4", 80, 535, 290, 60, "execute", "green", "no shell · timeout · CommandRecord", size=16, sub_size=12.5)
    d.box("x1", 430, 225, 220, 60, "refused", "red", size=16)
    d.box("x2", 430, 432, 220, 60, "refused", "red", size=16)
    d.arrow("r0", "r1")
    d.arrow("r1", "x1", "no")
    d.arrow("r1", "r2", "yes", loff=(22, 0))
    d.arrow("r2", "r3", "yes", loff=(22, 0))
    d.arrow("r3", "x2", "no")
    d.arrow("r3", "r4", "yes", loff=(22, 0))
    d.polyline([(78, 355), (58, 355), (58, 565), (74, 565)], ACCENT["green"], 1.7)
    d.text(66, 405, "no (read-only)", 13.5, anchor="start", color=ACCENT["green"])

    d.group(720, 90, 640, 520, "API  (FastAPI)", "blue", size=16)
    d.box("a0", 760, 130, 300, 55, "POST /api/benchmarks/run", "blue", size=15.5)
    d.box("a1", 760, 225, 300, 60, "GPULAB_API_TOKEN set?", "yellow", size=16)
    d.box("a2", 760, 325, 300, 70, "bearer token matches?", "yellow", "hmac.compare_digest", size=16)
    d.box("a3", 760, 435, 300, 70, "allowlisted suite?", "yellow", "training · storage · inference-sim", size=16, sub_size=12.5)
    d.box("a4", 760, 540, 300, 55, "run · tag evidence tier", "green", size=16)
    d.box("e1", 1110, 225, 210, 60, "403", "red", "privileged API off", size=17)
    d.box("e2", 1110, 330, 210, 60, "401", "red", size=17)
    d.box("e3", 1110, 440, 210, 60, "rejected", "red", size=17)
    d.arrow("a0", "a1")
    d.arrow("a1", "e1", "no")
    d.arrow("a1", "a2", "yes", loff=(22, 0))
    d.arrow("a2", "e2", "no")
    d.arrow("a2", "a3", "yes", loff=(22, 0))
    d.arrow("a3", "e3", "no")
    d.arrow("a3", "a4", "yes", loff=(22, 0))
    d.note(1110, 140, "GET endpoints are\nread-only", 14)
    return d


DIAGRAMS = {
    "01-system-architecture": system_architecture,
    "02-diagnosis-pipeline": diagnosis_flow,
    "03-evidence-tiers-and-gates": tiers_and_gates,
    "04-gpu-nic-numa-topology": node_topology,
    "05-kubernetes-deployment": kubernetes,
    "06-slurm-deployment": slurm,
    "07-ci-cd-pipeline": ci_cd,
    "08-safety-model": safety_model,
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in DIAGRAMS.items():
        (OUT / f"{name}.svg").write_text(fn().svg(), encoding="utf-8", newline="\n")
        print("wrote", OUT / f"{name}.svg")


if __name__ == "__main__":
    main()
