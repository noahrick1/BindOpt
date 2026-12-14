#!/usr/bin/env python3
"""Generate the BindOpt documentation figures (PNG, light surface).

    python docs/figures/gen_figures.py        # writes fig1..fig3 next to this script

Needs only matplotlib. Layout is checked while drawing: every text line is measured and the
script aborts if a line leaves its container or overlaps another line, so overflow/collisions
cannot slip into a figure. Colours: validated categorical palette (blue, orange, aqua, yellow);
text always wears the text inks, colour only marks the shape next to it.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent

SURFACE = "#ffffff"
CARD = "#f4f5f7"
EDGE = "#cfd3d9"
INK = "#191919"        # primary text
INK2 = "#565b63"       # secondary text
ARROW = "#6b7078"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
PT = 7.2               # points per canvas unit (1 unit = 0.1 inch)


class Canvas:
    """A W x H unit canvas (1 unit = 0.1 in) with measured, collision-checked text."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w / 10, h / 10), dpi=200, facecolor=SURFACE)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.axis("off")
        self.r = self.fig.canvas.get_renderer()
        self.boxes = []          # (label, x0, y0, x1, y1) of every text line

    # ---- measuring -------------------------------------------------------
    def _extent(self, t):
        bb = t.get_window_extent(self.r)
        inv = self.ax.transData.inverted()
        (x0, y0), (x1, y1) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
        return x0, y0, x1, y1

    def width_of(self, s, size, weight="normal", family="DejaVu Sans"):
        t = self.ax.text(0, 0, s, fontsize=size, fontweight=weight, family=family)
        x0, _, x1, _ = self._extent(t)
        t.remove()
        return x1 - x0

    def wrap(self, s, size, max_w, weight="normal", family="DejaVu Sans"):
        lines, cur = [], ""
        for word in s.split():
            trial = (cur + " " + word).strip()
            if cur and self.width_of(trial, size, weight, family) > max_w:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        if cur:
            lines.append(cur)
        return lines

    # ---- drawing ---------------------------------------------------------
    def text(self, x, y, s, size=9.5, color=INK, weight="normal", ha="left", va="top",
             max_w=None, family="DejaVu Sans", lh=1.38, within=None, style="normal"):
        """Draw (wrapped) text with its top at y; returns the y just below the last line."""
        lines = self.wrap(s, size, max_w, weight, family) if max_w else [s]
        step = size * lh / PT
        for i, ln in enumerate(lines):
            yy = y - i * step
            t = self.ax.text(x, yy, ln, fontsize=size, color=color, fontweight=weight, ha=ha,
                             va=va, family=family, fontstyle=style)
            x0, y0, x1, y1 = self._extent(t)
            if within:
                cx0, cy0, cx1, cy1 = within
                assert cx0 - 0.05 <= x0 and x1 <= cx1 + 0.05 and cy0 - 0.05 <= y0 and y1 <= cy1 + 0.05, \
                    f"text leaves its container: {ln!r} ({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}) vs {within}"
            self.boxes.append((ln, x0, y0, x1, y1))
        return y - len(lines) * step

    def card(self, x0, y0, x1, y1, accent=None, fill=CARD, edge=EDGE, lw=1.0, dashed=False):
        self.ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                          boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=edge, lw=lw,
                          ls="--" if dashed else "-", zorder=1))
        if accent:
            self.ax.add_patch(Rectangle((x0 + 0.0, y0 + 1.2), 1.1, (y1 - y0) - 2.4, fc=accent,
                                        ec="none", zorder=2))

    def arrow(self, p0, p1, color=ARROW, lw=1.6, rad=0.0, dashed=False, scale=14):
        self.ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=scale, color=color,
                                          lw=lw, ls="--" if dashed else "-",
                                          connectionstyle=f"arc3,rad={rad}", zorder=3,
                                          shrinkA=0, shrinkB=0))

    def pill(self, x, y, s, color, size=8.5):
        """Small coloured tag with dark text (colour marks, text stays ink)."""
        w = self.width_of(s, size, "bold") + 2.6
        self.ax.add_patch(FancyBboxPatch((x, y - 3.0), w, 3.0, boxstyle="round,pad=0,rounding_size=1.5",
                                         fc=color, ec="none", zorder=2, alpha=0.9))
        self.text(x + 1.3, y - 0.35, s, size, INK, "bold", within=(x, y - 3.0, x + w, y))
        return w

    # ---- checks / output -------------------------------------------------
    def lint(self):
        for i, a in enumerate(self.boxes):
            for b in self.boxes[i + 1:]:
                if a[1] < b[3] and b[1] < a[3] and a[2] < b[4] and b[2] < a[4]:
                    raise AssertionError(f"text overlap: {a[0]!r} / {b[0]!r}")
            assert a[1] >= 0 and a[3] <= self.w and a[2] >= 0 and a[4] <= self.h, f"off canvas: {a[0]!r}"

    def save(self, name):
        self.lint()
        self.fig.savefig(OUT / name, dpi=200, facecolor=SURFACE)
        plt.close(self.fig)
        print("wrote", OUT / name)


def header(c, title, sub):
    c.text(4, c.h - 3.5, title, 17, INK, "bold")
    c.text(4, c.h - 8.6, sub, 10, INK2)


def chip(c, x, y, s, size=8.8, fill="#ffffff", edge=EDGE, within=None, h=3.7, right_tag=None):
    """Short label in a rounded box, top-left at (x, y). Returns its bottom y."""
    w = c.width_of(s, size) + 3.0
    c.ax.add_patch(FancyBboxPatch((x, y - h), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                  fc=fill, ec=edge, lw=0.9, zorder=2))
    c.text(x + 1.5, y - h / 2, s, size, INK, va="center",
           within=(x, y - h, x + w, y) if within is None else within)
    return y - h


# ============================================================================
# Figure 1 - pipeline architecture
# ============================================================================
def fig1():
    c = Canvas(150, 76)
    header(c, "BindOpt pipeline", "Cheap filters first, heavy models only on the best candidates")

    top, bot = 58, 30
    stages = [
        ("1  Propose", "Generate candidates",
         ["ESM-IF mutation scan", "Combine best singles", "Free pre-filters"]),
        ("2  Phase 1", "Filter cheaply, rank",
         ["Liability rules", "AntiBERTa2 plausibility", "Ranked pool"]),
        ("3  Phase 2", "Score thoroughly",
         ["ESM-IF + ProteinMPNN", "StaB-ddG + FoldX \u0394\u0394G", "Stability + developability"]),
        ("4  Score", "Combine into one number",
         ["Weighted composite", "Ensemble spread", "Results row"]),
    ]
    pill_w, gap = 15, 4.2
    cw = (150 - 8 - 2 * pill_w - 5 * gap) / 4
    xs = [4 + pill_w + gap + i * (cw + gap) for i in range(4)]

    for x, label, line in ((4, "Input", "Antibody + antigen structure"),
                           (150 - 4 - pill_w, "Output", "Shortlist of designs")):
        c.card(x, bot, x + pill_w, top, fill=SURFACE, edge=INK2, lw=1.2)
        y = c.text(x + 1.6, top - 2.2, label, 11.5, INK, "bold")
        c.text(x + 1.6, y - 1.0, line, 9, INK2, max_w=pill_w - 3.2, within=(x, bot, x + pill_w, top))

    for (title, purpose, chips), x in zip(stages, xs):
        c.card(x, bot, x + cw, top, accent=BLUE)
        y = c.text(x + 2.8, top - 2.2, title, 12, INK, "bold")
        y = c.text(x + 2.8, y - 0.8, purpose, 9.4, INK2, max_w=cw - 4.5, within=(x, bot, x + cw, top)) - 2.0
        for ch in chips:
            y = chip(c, x + 2.8, y, ch, within=(x, bot, x + cw, top)) - 1.3

    ym = (top + bot) / 2 + 3
    c.arrow((4 + pill_w + 0.3, ym), (xs[0] - 0.3, ym))
    for i in range(3):
        c.arrow((xs[i] + cw + 0.3, ym), (xs[i + 1] - 0.3, ym))
    c.arrow((xs[3] + cw + 0.3, ym), (150 - 4 - pill_w - 0.3, ym))

    yb = top + 2.8
    c.arrow((xs[0], yb), (xs[3] + cw, yb), color=INK2, lw=1.2, scale=11)
    c.text(xs[0], yb + 0.9, "cost per design rises, candidate count falls", 8.6, INK2, va="bottom", style="italic")

    oy1, oy0 = 22, 8.5
    c.card(4, oy0, 146, oy1, fill="#eef3fb", edge=BLUE, lw=1.4)
    c.text(7, oy1 - 1.7, "Orchestrator", 11.5, INK, "bold")
    c.text(27, oy1 - 2.1, "login node \u00b7 schedules only, no compute \u00b7 cycle every 60 s", 9, INK2)
    cols = [("Inject phase 2", "best-ranked candidates first"),
            ("Refine winners", "extend and cross top designs"),
            ("Recover", "requeue lost and failed work"),
            ("Scale pilots", "SLURM GPU/CPU on demand")]
    colw = (142 - 3 - 3 * 3) / 4
    for i, (h_, body) in enumerate(cols):
        x = 7 + i * (colw + 3)
        y = c.text(x, oy1 - 7.0, h_, 9.8, INK, "bold")
        c.text(x, y - 0.4, body, 8.8, INK2, max_w=colw, within=(4, oy0, 146, oy1))

    gy = (oy1 + bot) / 2
    c.arrow((xs[2] + cw * 0.5, oy1 + 0.3), (xs[2] + cw * 0.5, bot - 0.3), color=BLUE)
    c.arrow((xs[1] + cw * 0.5, oy1 + 0.3), (xs[1] + cw * 0.5, bot - 0.3), color=ORANGE)
    c.arrow((150 - 4 - pill_w * 0.5, bot - 0.3), (150 - 4 - pill_w * 0.5, oy1 + 0.3), color=ORANGE, dashed=True)
    c.text(xs[2] + cw * 0.5 + 1.6, gy, "best first", 8.4, INK2, va="center")
    c.text(xs[1] + cw * 0.5 + 1.6, gy, "refinements", 8.4, INK2, va="center")
    c.text(150 - 4 - pill_w * 0.5 - 1.6, gy, "top winners", 8.4, INK2, ha="right", va="center")

    c.text(4, 5.2, "State lives in one SQLite file (task queue + results). SLURM pilots do the work: "
           "GPU for stages 1\u20133, CPU for stage 4.", 8.6, INK2)
    c.save("fig1_pipeline_architecture.png")


# ============================================================================
# Figure 2 - scoring ensemble
# ============================================================================
def fig2():
    c = Canvas(150, 84)
    header(c, "Scoring ensemble", "Inverse folding scores affinity; language models only judge plausibility")

    axes = [
        ("Affinity", 0.50, BLUE, [("ESM-IF complex LL", "2\u00d7"), ("ProteinMPNN complex LL", "2\u00d7"),
                                  ("StaB-ddG binding \u0394\u0394G", ""), ("FoldX \u0394\u0394G binding", "")]),
        ("Expression", 0.25, ORANGE, [("AntiBERTa2 LL", ""), ("ESM-2 pseudo-LL", "")]),
        ("Stability", 0.15, AQUA, [("ThermoMPNN \u0394\u0394G", ""), ("FoldX \u0394\u0394G stability", "")]),
        ("Developability", 0.10, YELLOW, [("AbNatiV nativeness", "")]),
    ]
    bx0, bx1, by1, by0 = 4, 146, 65, 57.5
    c.text(4, by1 + 2.6, "Weight of each axis in the score", 10, INK, "bold", va="bottom")
    x = bx0
    for name, wgt, col, _ in axes:
        w = (bx1 - bx0) * wgt
        c.ax.add_patch(Rectangle((x + 0.15, by0), w - 0.3, by1 - by0, fc=col, ec="none", zorder=2, alpha=0.92))
        c.text(x + w / 2, (by0 + by1) / 2 + 0.2, f"{name}  {wgt:.2f}", 9.2 if wgt > 0.12 else 8.4, INK, "bold",
               ha="center", va="center", within=(x, by0, x + w, by1))
        x += w

    colw, cgap = (142 - 3 * 3) / 4, 3
    top = 51
    for i, (name, wgt, col, sigs) in enumerate(axes):
        cx0 = 4 + i * (colw + cgap)
        y = top
        for sname, tag in sigs:
            h = 6.0
            c.card(cx0, y - h, cx0 + colw, y, accent=col)
            c.text(cx0 + 2.8, y - h / 2, sname, 9.4, INK, "bold", va="center",
                   within=(cx0, y - h, cx0 + colw, y))
            if tag:
                c.text(cx0 + colw - 2, y - h / 2, tag, 9.4, INK2, "bold", ha="right", va="center")
            y -= h + 1.6

    c.text(4, 17.2, "2\u00d7 = counts double within its axis", 8.8, INK2)
    c.text(4, 12.0, "score = \u03a3 weight \u00b7 axis / \u03a3 weight  over the axes that are present",
           10, INK, "bold")
    c.text(4, 7.4, "A failed tool is left out, never scored as perfect. Not computed: ipTM / PAE (Boltz off), "
           "epitope dSASA, TAP, humanness.", 8.6, INK2)
    c.save("fig2_scoring_ensemble.png")


# ============================================================================
# Figure 3 - campaign strategy
# ============================================================================
def fig3():
    c = Canvas(150, 50)
    header(c, "Two-phase campaign strategy", "Map the landscape cheaply, then spend the heavy models on the best")

    top, bot = 37, 5
    cw = 62
    phases = [
        (4, BLUE, "A  Landscape mapping", "Cheap, broad",
         ["ESM-IF scan of every single mutation", "10k candidates per round", "ESM-IF + ProteinMPNN only"],
         "Many designs", "ESM-IF + ProteinMPNN scores"),
        (150 - 4 - cw, ORANGE, "B  Refinement", "Expensive, focused",
         ["Extend winners with beneficial singles", "Cross over the top designs", "Jump the queue (priority 1)"],
         "Full ensemble", "StaB-ddG, FoldX, ThermoMPNN, AbNatiV, ESM-2"),
    ]
    for x, col, title, pitch, chips, big, small in phases:
        c.card(x, bot, x + cw, top, accent=col)
        y = c.text(x + 3, top - 2.2, title, 12.5, INK, "bold")
        y = c.text(x + 3, y - 0.6, pitch, 9.6, INK2) - 1.8
        for ch in chips:
            y = chip(c, x + 3, y, ch, within=(x, bot, x + cw, top)) - 1.2
        c.text(x + cw - 3, bot + 7.6, big, 14, INK, "bold", ha="right", va="top")
        c.text(x + cw - 3, bot + 3.2, small, 8.8, INK2, ha="right", va="top")

    c.arrow((4 + cw + 0.6, 25), (150 - 4 - cw - 0.6, 25), lw=2.2, scale=18)
    c.text(75, 26.6, "winners seed", 9, INK2, ha="center", va="bottom")
    c.text(75, 23.4, "refinement", 9, INK2, ha="center", va="top")

    c.save("fig3_campaign_strategy.png")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
