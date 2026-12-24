"""Hand-drawn (sketch-style) SVG diagram kit with automatic layout.

Deterministic: stroke jitter comes from a seeded RNG, so the same spec always
renders the same SVG. Specs live in draw.py next to this file; this module has no
project-specific content.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

FONT = "'Segoe Print', 'Comic Sans MS', 'Chalkboard SE', 'Comic Neue', cursive"
INK = "#1e1e1e"
MUTED = "#5f6368"
FILLS = {
    "blue": "#d6e6fb",
    "orange": "#fde0cf",
    "green": "#d5f0da",
    "yellow": "#fdf0c4",
    "gray": "#ececec",
    "purple": "#e9e0fa",
    "red": "#fbd5d5",
    "white": "#ffffff",
}
ACCENT = {
    "blue": "#1c6dd0",
    "yellow": "#a67c00",
    "orange": "#e8590c",
    "green": "#2f9e44",
    "red": "#d6336c",
    "purple": "#7048e8",
    "gray": "#868e96",
    "ink": INK,
}


def esc(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Sketch:
    def __init__(self, w: int, h: int, title: str, subtitle: str = "", seed: int = 7):
        self.w, self.h, self.title, self.subtitle = w, h, title, subtitle
        self.r = random.Random(seed)
        self.out: list[str] = []
        self.labels: list[str] = []  # drawn last, so no line crosses a label
        self.titles: list[tuple] = []
        self.segments: list[tuple] = []
        self.boxes: dict[str, tuple[float, float, float, float]] = {}

    # ---- primitives ----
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
        self.out.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linecap="round" stroke-linejoin="round"{da} opacity="{opacity}"/>'
        )

    def line(self, p1, p2, color=INK, width=1.6, dash=None, rough=1.0):
        self._stroke(self._curve(*p1, *p2, rough=rough), color, width, dash)

    def polyline(self, pts, color=INK, width=1.6, dash=None, head=True):
        for a, b in zip(pts, pts[1:], strict=False):
            self._stroke(self._curve(*a, *b, rough=0.7), color, width, dash)
        if head:
            self._head(pts[-2], pts[-1], color, width)

    def _head(self, frm, to, color, width):
        ang = math.atan2(to[1] - frm[1], to[0] - frm[0])
        for s in (1, -1):
            a = ang + math.pi - s * 0.45
            hx, hy = to[0] + 13 * math.cos(a), to[1] + 13 * math.sin(a)
            self._stroke(self._curve(hx, hy, *to, rough=0.4), color, width)

    def text(self, x, y, s, size=16, anchor="middle", color=INK, weight=400, halo=False):
        out = self.labels if halo else self.out
        extra = ' stroke="#fffdf8" stroke-width="6" stroke-linejoin="round" paint-order="stroke"' if halo else ""
        lines = s.split("\n")
        lh = size * 1.28
        y0 = y - (len(lines) - 1) * lh / 2
        for i, ln in enumerate(lines):
            out.append(
                f'<text x="{x:.1f}" y="{y0 + i * lh:.1f}" font-size="{size}" '
                f'text-anchor="{anchor}" dominant-baseline="central" fill="{color}" '
                f'font-weight="{weight}"{extra}>{esc(ln)}</text>'
            )

    def _rect_path(self, x, y, w, h):
        o = 4
        r = self.r.random
        return " ".join(
            [
                self._curve(x - o * r(), y, x + w + o * r(), y),
                self._curve(x + w, y - o * r(), x + w, y + h + o * r()),
                self._curve(x + w + o * r(), y + h, x - o * r(), y + h),
                self._curve(x, y + h + o * r(), x, y - o * r()),
            ]
        )

    # ---- shapes ----
    def box(
        self,
        key,
        x,
        y,
        w,
        h,
        label,
        fill="blue",
        sub=None,
        size=17,
        sub_size=13.5,
        dash=None,
        stroke=INK,
        width=1.7,
    ):
        pts = [
            (x + self.j(2), y + self.j(2)),
            (x + w + self.j(2), y + self.j(2)),
            (x + w + self.j(2), y + h + self.j(2)),
            (x + self.j(2), y + h + self.j(2)),
        ]
        points = " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
        self.out.append(f'<polygon points="{points}" fill="{FILLS.get(fill, fill)}"/>')
        self._stroke(self._rect_path(x, y, w, h), stroke, width, dash)
        nl = len(label.split("\n"))
        ns = len(sub.split("\n")) if sub else 0
        lh, slh = size * 1.28, sub_size * 1.28
        gap = 6 if sub else 0
        top = y + h / 2 - (nl * lh + gap + ns * slh) / 2
        self.text(x + w / 2, top + nl * lh / 2, label, size, weight=600)
        if sub:
            self.text(
                x + w / 2,
                top + nl * lh + gap + ns * slh / 2,
                sub,
                sub_size,
                color="#3c4043",
            )
        if key:
            self.boxes[key] = (x, y, w, h)

    def group(self, x, y, w, h, label, color="gray", size=18):
        c = ACCENT.get(color, color)
        self._stroke(self._rect_path(x, y, w, h), c, 1.5, dash="9 7", opacity=0.9)
        self.titles.append((x, y, w, label, size, c))

    def _place_titles(self):
        """Put each group title left, right or centre: the first spot no arrow crosses."""
        for x, y, w, label, size, c in self.titles:
            tw = len(label) * size * 0.56
            spots = [x + 14, x + w - 14 - tw, x + (w - tw) / 2]

            def hits(tx, ty=y, tw=tw):
                n = 0
                for (ax, ay), (bx, by) in self.segments:
                    for i in range(41):
                        px, py = ax + (bx - ax) * i / 40, ay + (by - ay) * i / 40
                        if tx - 10 < px < tx + tw + 10 and ty + 6 < py < ty + 36:
                            n += 1
                            break
                return n

            tx = min(spots, key=hits)  # ties keep the leftmost spot
            self.text(tx, y + 20, label, size, anchor="start", color=c, weight=600, halo=True)
        self.titles = []

    def note(self, x, y, s, size=14, anchor="start", color=MUTED):
        self.text(x, y, s, size, anchor=anchor, color=color)

    # ---- connectors ----
    def _anchor(self, ref, toward):
        if isinstance(ref, tuple):
            return ref
        x, y, w, h = self.boxes[ref]
        cx, cy = x + w / 2, y + h / 2
        dx, dy = toward[0] - cx, toward[1] - cy
        if dx == 0 and dy == 0:
            return cx, cy
        if abs(dy) > h / 2 + 30:  # another row: leave through the facing edge
            off = dx * (h / 2 + 7) / abs(dy)
            lim = w / 2 - 18
            return cx + max(-lim, min(lim, off)), cy + math.copysign(h / 2 + 7, dy)
        t = min((w / 2 + 7) / abs(dx) if dx else 1e9, (h / 2 + 7) / abs(dy) if dy else 1e9)
        return cx + dx * t, cy + dy * t

    def _center(self, ref):
        if isinstance(ref, tuple):
            return ref
        x, y, w, h = self.boxes[ref]
        return x + w / 2, y + h / 2

    def arrow(
        self,
        a,
        b,
        label=None,
        color="ink",
        dash=None,
        bend=0.0,
        both=False,
        width=1.7,
        lpos=0.5,
        loff=(0, -14),
        lsize=13.5,
        head=True,
    ):
        c = ACCENT.get(color, color)
        ca, cb = self._center(a), self._center(b)
        p1, p2 = self._anchor(a, cb), self._anchor(b, ca)
        self.segments.append((p1, p2))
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
            self.text(
                lx + loff[0],
                ly + loff[1],
                label,
                lsize,
                color=c if color != "ink" else MUTED,
                halo=True,
            )

    def legend(self, x, y, items, gap=250):
        for i, (label, color, dash) in enumerate(items):
            lx = x + i * gap
            self.line((lx, y), (lx + 40, y), ACCENT.get(color, color), 2.6, dash, rough=0.4)
            self.note(lx + 50, y, label, 14, color=INK)

    # ---- output ----
    def svg(self) -> str:
        self._place_titles()
        head = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" '
            f'height="{self.h}" viewBox="0 0 {self.w} {self.h}" font-family="{FONT}" '
            f'role="img" aria-label="{esc(self.title)}">',
            f"<title>{esc(self.title)}</title>",
            f'<rect x="0" y="0" width="{self.w}" height="{self.h}" rx="14" fill="#fffdf8"/>',
        ]
        self.text(36, 36, self.title, 26, anchor="start", weight=700)
        if self.subtitle:
            self.note(36, 66, self.subtitle, 14.5)
        return "\n".join(head + self.out + self.labels + ["</svg>"]) + "\n"


# ==========================================================================
# Declarative layout: a diagram is a list of rows; a row holds one or more groups
# side by side; a group holds boxes in a grid. Edges connect box ids, or "@down" /
# "@up" for a straight arrow to the next / previous row. Sizes come from the text,
# so specs carry no coordinates.

CHAR_W = 0.6  # average glyph width / font size for the hand-drawn font (conservative)
PAD, GAP_X, GAP_Y, ROW_GAP, HEADER = 18, 40, 34, 52, 40


def _lines(s):
    return s.split("\n") if s else []


def _need(box, size, sub_size):
    lab, sub = _lines(box["label"]), _lines(box.get("sub"))
    w = max([len(x) * size * CHAR_W for x in lab] + [len(x) * sub_size * CHAR_W for x in sub] + [60]) + 34
    h = 24 + len(lab) * size * 1.28 + (6 + len(sub) * sub_size * 1.28 if sub else 0)
    return w, max(h, 62)


def _norm_box(b, defaults=None):
    """A box is a dict or a tuple (id, label, sub, fill-or-options)."""
    out = dict(defaults or {})
    if isinstance(b, dict):
        out.update(b)
        return out
    b = list(b) + [None] * (4 - len(b))
    out.update({"id": b[0], "label": b[1], "sub": b[2]})
    if isinstance(b[3], dict):
        out.update(b[3])
    elif b[3]:
        out["fill"] = b[3]
    out.setdefault("fill", "blue")
    return out


def render(spec: dict) -> str:
    W = spec.get("width", 1400)
    d = Sketch(W, 100, spec["title"], spec.get("subtitle", ""), seed=spec.get("seed", 7))
    y = 100 if spec.get("subtitle") else 82
    row_top, box_row = [], {}
    x0, x1 = 40, W - 40
    for ri, row in enumerate(spec["rows"]):
        row_top.append(y)
        groups = row.get("groups") or [row]
        fracs = [g.get("frac", 1) for g in groups]
        gaps = (len(groups) - 1) * 40
        widths = [(x1 - x0 - gaps) * f / sum(fracs) for f in fracs]
        plans, gx = [], x0
        for g, gw in zip(groups, widths, strict=False):
            boxes = [_norm_box(b, {k: g[k] for k in ("fill", "dash") if k in g}) for b in g.get("boxes", [])]
            cols = g.get("cols") or (len(boxes) if len(groups) == 1 else 1)
            cols = max(1, min(cols, len(boxes) or 1))
            size, sub_size = g.get("size", 16), g.get("sub_size", 13)
            inner = gw - 2 * PAD
            while True:
                bw = (inner - GAP_X * (cols - 1)) / cols
                need = [_need(b, size, sub_size) for b in boxes]
                if all(n[0] <= bw for n in need):
                    break
                # Prefer a slightly smaller font over wrapping the row; wrap only
                # when the font would get too small to read.
                if size > 14:
                    size, sub_size = size - 1, max(12, sub_size - 0.5)
                elif cols > 1 and g.get("cols") is None:
                    cols -= 1
                elif size > 12:
                    size, sub_size = size - 1, max(11, sub_size - 0.5)
                else:
                    break
            bw = min(bw, max([g.get("max_box", 330)] + [n[0] for n in need]))
            nrows = math.ceil(len(boxes) / cols) if boxes else 0
            rh = [max([need[i][1] for i in range(r * cols, min(len(boxes), (r + 1) * cols))] + [0]) for r in range(nrows)]
            head = HEADER if g.get("label") else PAD
            gh = head + sum(rh) + GAP_Y * max(0, nrows - 1) + PAD
            plans.append((g, gx, gw, boxes, cols, bw, rh, head, gh, size, sub_size))
            gx += gw + 40
        H = max(p[8] for p in plans) if plans else 0
        for g, gx, gw, boxes, cols, bw, rh, head, gh, size, sub_size in plans:
            if g.get("label") is not None or len(groups) > 1:
                d.group(gx, y, gw, H, g.get("label") or "", g.get("color", "gray"), size=17)
            by = y + head + (H - gh) / 2 if g.get("center", True) else y + head
            for r in range(len(rh)):
                items = boxes[r * cols : (r + 1) * cols]
                span = len(items) * bw + GAP_X * (len(items) - 1)
                bx = gx + (gw - span) / 2
                for i, b in enumerate(items):
                    hh = rh[r]
                    box_row[b.get("id")] = ri
                    d.box(
                        b.get("id"),
                        bx + i * (bw + GAP_X),
                        by,
                        bw,
                        hh,
                        b["label"],
                        b.get("fill") or "blue",
                        b.get("sub"),
                        size=size,
                        sub_size=sub_size,
                        dash=b.get("dash"),
                    )
                by += rh[r] + GAP_Y
            if g.get("chain"):
                ids = [b["id"] for b in boxes]
                for a, b in zip(ids, ids[1:], strict=False):
                    d.arrow(a, b)
        y += H + ROW_GAP
    row_top.append(y)
    for e in spec.get("edges", []):
        a, b = e[0], e[1]
        if b in (
            "@down",
            "@up",
        ):  # straight arrow from the box to the next/previous row's edge
            bx_, by_, bw_, bh_ = d.boxes[a]
            r = box_row[a]
            cx = bx_ + bw_ / 2
            a, b = (
                ((cx, by_ + bh_ + 7), (cx, row_top[r + 1] - 4))
                if b == "@down"
                else ((cx, by_ - 7), (cx, row_top[r] - ROW_GAP + 4))
            )
        label = e[2] if len(e) > 2 else None
        opts = dict(e[3]) if len(e) > 3 else {}
        if label and "loff" not in opts:
            (ax, ay), (bx2, by2) = d._center(a), d._center(b)
            vertical = abs(by2 - ay) > abs(bx2 - ax)
            longest = max(len(x) for x in label.split("\n"))
            dx = longest * 13.5 * 0.3 + 10
            mid_x = ((d._center(a)[0] + d._center(b)[0]) / 2) if not isinstance(a, tuple) else a[0]
            opts["loff"] = ((-dx if mid_x > W - 260 else dx), 0) if vertical else (0, -15)
        d.arrow(a, b, label, **opts)
    for i, n in enumerate(spec.get("notes", [])):
        d.note(40, y - ROW_GAP + 30 + i * 26, n, 14)
    y += len(spec.get("notes", [])) * 26
    if spec.get("legend"):
        gap = spec.get("legend_gap", 260)
        d.legend(40, y - ROW_GAP + 40, spec["legend"], gap=gap)
        y += 40
    d.h = int(y - ROW_GAP + 40)
    return d.svg()


def write_all(diagrams: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, spec in diagrams.items():
        path = out / f"{name}.svg"
        path.write_text(render(spec), encoding="utf-8", newline="\n")
        print("wrote", path)
