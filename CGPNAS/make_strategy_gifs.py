"""
Builds animated GIFs that explain the CGP-NAS search: the original NSGA-II loop of the paper, and how each
proxy evaluation strategy of the project changes it (B: data subset, C: progressive epochs, D: threshold,
and strategy B run with MOEA/D). Each frame holds only the algorithm diagram (following the NSGA-II reference
figure) and a detail panel; it is drawn with matplotlib and the GIFs are written with Pillow to figures/gifs/.

Plotted points are illustrative (fixed seeds). The parameters shown (population, epochs, images, operators,
promotion and threshold rules) are those of the paper and of the project notebooks.

Usage, from the CGPNAS folder:  python make_strategy_gifs.py [original] [B] [C] [D] [moead] [--preview DIR]
With no names every GIF is built. --preview also saves the long-held frames as PNG files in DIR.
"""
import io
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
from PIL import Image

OUT_DIR = Path(__file__).resolve().parent / "figures" / "gifs"
W, H, DPI = 1280, 720, 100
TWEEN_MS = 75          # duration of one in-between frame
DIM = 0.28             # opacity of the diagram parts that are not active in a step

# Colors: reference palette of the project figures
SURFACE, CARD = "#fcfcfb", "#ffffff"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
RULE, GRID, AXIS = "#e2e1dc", "#eeede9", "#b5b4ae"
BLUE, ORANGE, AQUA, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e34948"
BLUE_LIGHT, ORANGE_LIGHT = "#cde2fb", "#fbd9c9"
STOPPED = "#c9c8c2"                                         # rejected or switched-off individuals
ADMITTED = "#4d7a1f"                                        # ring of individuals already in P_{t+1}
FRONT_COLORS = ["#6fbfd3", "#3a9fbd", "#1d7c9c", "#0f5068"]  # F1, F2, F3, Fn (light -> dark, as the figure)
GEN_RAMP = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]   # early -> late generation
FILLS = {"pop": "#d6eaf3", "mating": "#e3eedb", "dec_pt": "#f3d9dc", "dec_qt": "#fbe4d3",
         "s1": "#a9c47f", "s2": "#c8dba8", "s3": "#e6efda", "chip": "#f0efeb"}
ANCHORS = [SURFACE, CARD, INK, INK2, MUTED, RULE, GRID, AXIS, BLUE, ORANGE, AQUA, VIOLET, RED, BLUE_LIGHT,
           ORANGE_LIGHT, STOPPED, ADMITTED, *FRONT_COLORS, *GEN_RAMP, *FILLS.values(), "#4a4a48", "#ffffff"]

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Segoe UI", "mathtext.it": "Segoe UI:italic",
    "mathtext.bf": "Segoe UI:bold",
})


def nb(s):
    """Keep numbers and short formulas on one line ('40 000', '24 × 36 = 864', '1,8 M') when text is wrapped."""
    s = re.sub(r"(?<=\d) (?=\d{3}\b|M\b)", " ", s)
    s = re.sub(r"(?<=[\d)]) (?=[×=+])", " ", s)
    return re.sub(r"(?<=[×=+]) (?=[\d(])", " ", s)


def ease(t):
    return 0.5 - 0.5 * np.cos(np.pi * float(np.clip(t, 0.0, 1.0)))


def seg(t, a, b):
    """Progress (0 to 1) of the sub-interval [a, b] of an animation at time t."""
    return float(np.clip((t - a) / (b - a), 0.0, 1.0))


def blend(c1, c2, t):
    a, b = np.array(to_rgb(c1)), np.array(to_rgb(c2))
    return to_hex(a + (b - a) * float(np.clip(t, 0.0, 1.0)))


# ------------------------------------------------------------------------------------------- canvas and movie

class Canvas:
    """One 1280 x 720 frame with pixel coordinates (origin at the bottom left)."""

    def __init__(self):
        self.fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
        self.fig.patch.set_facecolor(SURFACE)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.axis("off")

    def rect(self, x, y, w, h, fc="none", ec="none", lw=1.0, r=6, alpha=1.0, z=2, ls="-"):
        r = min(r, abs(w) / 2, abs(h) / 2)
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                                         lw=lw, alpha=alpha, zorder=z, ls=ls))

    def text(self, x, y, s, size=11, color=INK, ha="left", va="center", weight="normal", alpha=1.0, z=6, **kw):
        return self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, alpha=alpha,
                            zorder=z, linespacing=1.3, **kw)

    def line(self, xs, ys, color=INK2, lw=1.2, alpha=1.0, z=3, ls="-"):
        self.ax.plot(xs, ys, color=color, lw=lw, alpha=alpha, zorder=z, ls=ls, solid_capstyle="round")

    def arrow(self, p0, p1, color=INK2, lw=1.3, alpha=1.0, z=4, scale=12, rad=0.0):
        self.ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=scale, color=color, lw=lw,
                                          alpha=alpha, zorder=z, shrinkA=0, shrinkB=0,
                                          connectionstyle=f"arc3,rad={rad}"))

    def circle(self, x, y, r, fc="none", ec=INK, lw=1.5, alpha=1.0, z=5):
        self.ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z))

    def marker(self, x, y, color, marker="o", size=60, z=7):
        self.ax.scatter([x], [y], s=size, marker=marker, color=color, edgecolor="white", lw=1.0, zorder=z)

    def inset(self, x, y, w, h):
        return self.fig.add_axes([x / W, y / H, w / W, h / H])

    def image(self):
        self.fig.canvas.draw()
        img = Image.fromarray(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(self.fig)
        return img


class Movie:
    """Collects frames with their durations and writes them as one looping GIF with a shared palette."""

    def __init__(self, filename, preview=None):
        self.path = OUT_DIR / filename
        self.preview = preview      # folder for PNG copies of long-held frames, or None
        self.frames = []            # (PNG bytes, duration in ms) per frame
        self.colors = []            # (packed RGB colors, pixel counts) per frame, for the shared palette

    def still(self, draw, ms):
        canvas = Canvas()
        draw(canvas)
        self._push(canvas.image(), ms)

    def tween(self, draw, n, hold_ms, step_ms=TWEEN_MS):
        """Add n frames of draw(canvas, t) with t eased from 1/n to 1; the last one is held hold_ms."""
        for i in range(1, n + 1):
            canvas = Canvas()
            draw(canvas, ease(i / n))
            self._push(canvas.image(), hold_ms if i == n else step_ms)

    def _push(self, img, ms):
        img = img.crop(DIAGRAM_ONLY)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        self.frames.append((buf.getvalue(), ms))
        rgb = np.asarray(img).astype(np.uint32)
        self.colors.append(np.unique((rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2], return_counts=True))
        if self.preview and ms >= 1500:
            img.save(Path(self.preview) / f"{self.path.stem}_{len(self.frames):03d}.png")

    def save(self):
        palette = shared_palette(self.colors)
        frames = [Image.open(io.BytesIO(png)).convert("RGB").quantize(palette=palette, dither=Image.Dither.NONE)
                  for png, _ in self.frames]
        frames[0].save(self.path, save_all=True, append_images=frames[1:], duration=[ms for _, ms in self.frames],
                       loop=0, optimize=False)
        seconds = sum(ms for _, ms in self.frames) / 1000
        print(f"{self.path.name}: {len(frames)} frames, {seconds:.0f} s, {self.path.stat().st_size / 1e6:.1f} MB")


def shared_palette(color_counts):
    """
    One 256-color palette for every frame of a GIF, so static parts never flicker.

    Args:
        color_counts: (packed colors, counts) of each frame.

    Returns:
        A "P" image holding the palette: the exact UI colors first, then a median cut of all frame colors.
    """
    packed = np.concatenate([c for c, _ in color_counts])
    counts = np.concatenate([n for _, n in color_counts])
    uniq, inverse = np.unique(packed, return_inverse=True)
    total = np.bincount(inverse, weights=counts)                       # pixels of each color over all frames
    reps = np.maximum(1, np.sqrt(total) / np.sqrt(total).sum() * 300_000).astype(int)   # rare colors keep weight
    sample = np.repeat(uniq, reps)
    rgb = np.stack([(sample >> 16) & 255, (sample >> 8) & 255, sample & 255], axis=-1).astype(np.uint8)
    fixed = [int(round(v * 255)) for h in dict.fromkeys(ANCHORS) for v in to_rgb(h)]
    n_free = 256 - len(fixed) // 3
    adaptive = Image.fromarray(rgb[None, :, :]).quantize(colors=n_free, method=Image.Quantize.MEDIANCUT)
    flat = (fixed + adaptive.getpalette()[:3 * n_free] + [0] * 768)[:768]
    palette = Image.new("P", (1, 1))
    palette.putpalette(flat)
    return palette


# ----------------------------------------------------------------------------------------------- page layout

PANEL = (660, 112, 596, 536)          # detail card on the right: x, y, w, h
DIAGRAM_ONLY = (0, 56, 1280, 624)     # image box kept in every GIF: the diagram and the panel, nothing else




def panel(c, title, subtitle=""):
    x, y, w, h = PANEL
    c.rect(x, y, w, h, fc=CARD, ec=RULE, lw=1.0, r=10, z=0.5)
    c.text(x + 20, y + h - 26, title, size=13, weight="bold")
    if subtitle:
        c.text(x + 20, y + h - 49, subtitle, size=10.5, color=INK2)






# ------------------------------------------------------------------------------------ multi-objective helpers

def dominates(a, b):
    return bool(np.all(a <= b) and np.any(a < b))


def nondominated_fronts(F):
    """Indices of each non-dominated front of F (minimization), best front first."""
    remaining = list(range(len(F)))
    fronts = []
    while remaining:
        front = [i for i in remaining if not any(dominates(F[j], F[i]) for j in remaining if j != i)]
        fronts.append(front)
        remaining = [i for i in remaining if i not in front]
    return fronts


def crowding_distance(F):
    """NSGA-II crowding distance of the members of one front (extremes get infinity)."""
    n = len(F)
    if n <= 2:
        return np.full(n, np.inf)
    dist = np.zeros(n)
    for k in range(F.shape[1]):
        order = np.argsort(F[:, k], kind="stable")     # members sorted by objective k
        span = F[order[-1], k] - F[order[0], k]        # objective range inside the front
        dist[order[0]] = dist[order[-1]] = np.inf
        dist[order[1:-1]] += (F[order[2:], k] - F[order[:-2], k]) / (span if span > 0 else 1.0)
    return dist


def nsga2_order(F):
    """Indices of F sorted as NSGA-II ranks them: by front, then by decreasing crowding distance."""
    order = []
    for front in nondominated_fronts(F):
        cd = crowding_distance(F[front])
        order += [front[i] for i in np.argsort(-cd, kind="stable")]
    return order


def toy_archs(rng, n, shift=0.0, noise=2.4):
    """Illustrative architectures: MACs log-uniform in 25-1300 M, error falling with log(MACs) plus noise."""
    log_macs = rng.uniform(np.log10(25), np.log10(1300), n)
    err = 31.0 - 7.0 * log_macs + shift + rng.normal(0.0, noise, n)
    return np.clip(err, 3.0, None), 10 ** log_macs


def nsga_case(n, seed=0):
    """
    Illustrative R_t = P_t U Q_t built as nested, well separated fronts, so that F1 and F2 fit whole in
    P_{t+1} and the third front has to be cut by crowding distance.

    Args:
        n: Population size N (12 or 24). P_t and Q_t have n individuals each; P_t comes first.
        seed: First random seed tried.
    """
    sizes = {24: [7, 9, 12, 8, 7, 5], 12: [4, 5, 6, 5, 4]}[n]     # designed size of each front
    designed = np.repeat(np.arange(len(sizes)), sizes)            # designed front of each point
    for s in range(seed, seed + 2000):
        rng = np.random.default_rng(s)
        err, logm = [], []
        for r, k in enumerate(sizes):
            u = np.sort(np.linspace(1.40, 2.75, k) + rng.uniform(-0.04, 0.04, k) + (r % 2) * 0.06)
            err.append(5.0 + 16.0 * np.exp(-1.7 * (u - 1.40)) + 3.2 * r + rng.normal(0, 0.15, k))
            logm.append(u + 0.11 * r)
        err, logm = np.concatenate(err), np.concatenate(logm)
        weights = np.exp(-0.45 * designed)                        # parents tend to sit on the better fronts
        parents = rng.choice(2 * n, n, replace=False, p=weights / weights.sum())
        order = np.r_[np.sort(parents), np.setdiff1d(np.arange(2 * n), parents)]   # P_t first, then Q_t
        err, logm = err[order], logm[order]
        F = np.column_stack([err, logm])
        fronts = nondominated_fronts(F)
        got = [len(f) for f in fronts]
        if got != sizes or not (any(i < n for i in fronts[0]) and any(i >= n for i in fronts[0])):
            continue
        return {"n": n, "err": err, "macs": 10 ** logm, "F": F, "fronts": fronts}
    raise RuntimeError("no illustrative case found")


def survival(case):
    """Survivors of R_t (whole fronts while they fit, then the largest crowding distances of the next front)."""
    n, F = case["n"], case["F"]
    chosen, split = [], None
    for k, front in enumerate(case["fronts"]):
        if len(chosen) + len(front) <= n:
            chosen += front
            continue
        cd = crowding_distance(F[front])
        order = np.argsort(-cd, kind="stable")
        room = n - len(chosen)                  # places left in P_{t+1}
        split = {"k": k, "front": front, "cd": cd, "keep": [front[i] for i in order[:room]]}
        chosen += split["keep"]
        break
    return chosen, split


def front_index(case):
    idx = np.empty(len(case["err"]), dtype=int)
    for r, front in enumerate(case["fronts"]):
        idx[front] = r
    return idx


# ------------------------------------------------------------------------------------------------ plot helpers

def style_axes(ax):
    ax.set_facecolor(CARD)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9, length=3)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def macs_axes(c, rect, xlim, ylim=(16, 2600), xlabel="Error de validación (%)"):
    """Error (x) vs MACs on a log scale (y), as the figures of the paper and the notebooks."""
    ax = c.inset(*rect)
    style_axes(ax)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([10, 30, 100, 300, 1000]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel, fontsize=10, color=INK2)
    ax.set_ylabel("MACs (millones, escala log)", fontsize=10, color=INK2)
    return ax


def dots(ax, x, y, color, marker="o", size=60, alpha=1.0, hollow=False, z=4, edge="white", lw=1.2):
    size = size * 0.7 if marker == "D" else size
    if hollow:
        ax.scatter(x, y, s=size, marker=marker, facecolor=CARD, edgecolor=color, lw=1.8, alpha=alpha, zorder=z)
    else:
        ax.scatter(x, y, s=size, marker=marker, color=color, edgecolor=edge, lw=lw, alpha=alpha, zorder=z)


def front_line(ax, err, macs, color, lw=2.0, alpha=1.0, z=3):
    order = np.argsort(err)
    ax.step(np.asarray(err)[order], np.asarray(macs)[order], where="post", color=color, lw=lw, alpha=alpha,
            zorder=z)


def gene_strip(c, x, y, values, colors, outline=None, reveal=1.0, cell=13, height=20):
    """Row of genes in groups of 5 (one CGP node); only the first `reveal` share is drawn."""
    shown = int(round(reveal * len(values)))
    for i in range(len(values)):
        gx = x + i * (cell + 2) + (i // 5) * 5          # left edge of gene i
        if i < shown:
            edge = INK if outline is not None and outline[i] else "none"
            c.rect(gx, y, cell, height, fc=colors[i], ec=edge, lw=1.8, r=2)
        else:
            c.rect(gx, y, cell, height, ec=RULE, lw=0.8, r=2)
    return x + len(values) * (cell + 2) + (len(values) // 5) * 5


def draw_budget(c, rect, done, total, colors, frac=1.0, ghost=None, marks=(), xticks=(0, 10), title=""):
    """
    One bar per individual: length = epochs trained, height = share of the search images used.
    The area of a bar is therefore proportional to the images processed.

    Args:
        c: Canvas.
        rect: (x, y, w, h) of the plotting area, in pixels.
        done: Epochs trained so far by each individual.
        total: Epochs at the right end of the axis.
        colors: Color of each bar.
        frac: Share of the search images used (bar height).
        ghost: Epochs of a dashed outline drawn behind each bar (a reference budget), or None.
        marks: (epoch, label) pairs drawn as dashed vertical lines.
        xticks: Epochs labelled on the axis.
        title: Text above the chart.
    """
    x, y, w, h = rect
    n = len(done)
    band = h / n                # height of one individual's row
    sx = w / total              # pixels per epoch
    if title:
        c.text(x, y + h + 30, title, size=10.5, weight="bold")
    for epoch, label in marks:
        c.line([x + epoch * sx] * 2, [y, y + h + 4], color=AXIS, lw=1.0, ls=(0, (3, 3)), z=1)
        c.text(x + epoch * sx, y + h + 12, label, size=9, color=INK2, ha="center")
    for i in range(n):
        bottom = y + h - (i + 1) * band + 1.5      # bottom of the bar of individual i
        if ghost is not None and ghost[i] > 0:
            c.rect(x, bottom, ghost[i] * sx, band - 3, ec=MUTED, lw=0.9, ls=(0, (3, 2)), r=1.5, z=1.5)
        if done[i] > 0:
            c.rect(x, bottom, done[i] * sx, (band - 3) * frac, fc=colors[i], r=1.5, z=2)
    c.line([x, x + w], [y, y], color=AXIS)
    for e in xticks:
        c.text(x + e * sx, y - 11, f"{e:g}", size=9, color=INK2, ha="center")
    c.text(x + w / 2, y - 28, "épocas", size=9.5, color=INK2, ha="center")


# ------------------------------------------------------------------------------------------- NSGA-II diagram

NSGA_FRAMES = [(28, 150, 494, 425), (134, 160, 88, 405), (240, 160, 104, 405), (362, 160, 80, 405)]
PNEXT = (548, 300, 84, 262)
NSGA_BOXES = {   # id: x, y, w, h, fill, label, font size
    "encode": (36, 592, 156, 48, FILLS["pop"], "Codificar población\ninicial", 10.5),
    "pt": (40, 372, 76, 186, FILLS["pop"], "$P_t$", 17),
    "mating": (40, 178, 76, 118, FILLS["mating"], "Mating\npool", 10.5),
    "pt2": (142, 362, 72, 194, FILLS["pop"], "$P_t$", 15),
    "qt": (142, 168, 72, 180, FILLS["mating"], "$Q_t$", 15),
    "dec_pt": (248, 362, 88, 194, FILLS["dec_pt"], "Decode\n($P_t$)", 11),
    "dec_qt": (248, 168, 88, 180, FILLS["dec_qt"], "Decode\n($Q_t$)", 11),
    "f1": (370, 496, 64, 58, FRONT_COLORS[0], "$F_1$", 14),
    "f2": (370, 412, 64, 74, FRONT_COLORS[1], "$F_2$", 14),
    "f3": (370, 292, 64, 110, FRONT_COLORS[2], "$F_3$", 14),
    "fn": (370, 168, 64, 114, FRONT_COLORS[3], "$F_n$", 14),
    "f3c": (456, 292, 56, 110, FRONT_COLORS[2], "$F_3$", 14),
    "s1": (556, 496, 68, 58, FILLS["s1"], "", 10),
    "s2": (556, 412, 68, 74, FILLS["s2"], "", 10),
    "s3": (556, 358, 68, 44, FILLS["s3"], "", 10),
}
NSGA_ARROWS = [   # start, end, ids that must be active for the arrow to be highlighted
    ((78, 592), (78, 559), ("encode", "pt")),
    ((116, 465), (141, 465), ("pt", "pt2")),
    ((78, 372), (78, 297), ("pt", "mating")),
    ((116, 237), (141, 237), ("mating", "qt")),
    ((222, 355), (239, 355), ("qt", "dec_qt")),
    ((344, 355), (361, 355), ("dec_qt", "f1")),
    ((434, 525), (555, 525), ("f1", "s1")),
    ((434, 449), (555, 449), ("f2", "s2")),
    ((434, 380), (455, 380), ("f3", "f3c")),
    ((512, 380), (555, 380), ("f3c", "s3")),
]


def draw_nsga_diagram(c, active=(), chip=None, survivors=3):
    """
    The NSGA-II generation diagram of the reference figure, with the parts of the current step highlighted.

    Args:
        c: Canvas.
        active: Ids of the highlighted boxes (empty: everything at full color). "loop" and "rej" highlight
            the generation loop and the rejected labels.
        chip: Short text on the Decode(Q_t) box describing how children are evaluated.
        survivors: How many of the three P_{t+1} boxes are drawn (they fill up during survival).
    """
    active = set(active)

    def on(*ids):
        return not active or all(i in active for i in ids)

    def alpha(*ids):
        return 1.0 if on(*ids) else DIM

    for x, y, w, h in NSGA_FRAMES:
        c.rect(x, y, w, h, ec=INK2, lw=1.0, r=4, alpha=0.55 if active else 0.9, z=1)
    pn = not active or bool(active & {"s1", "s2", "s3", "pnext"})
    px, py, pw, ph = PNEXT
    c.rect(px, py, pw, ph, ec=INK2, lw=1.0, r=4, alpha=0.9 if pn else DIM, z=1)
    c.text(px + pw / 2, py + 26, "$P_{t+1}$", size=14, ha="center", alpha=1.0 if pn else DIM)
    c.line([134, 516], [355, 355], color=INK2, lw=1.0, ls=(0, (4, 3)), alpha=0.8 if not active else 0.45)

    for key, (x, y, w, h, fill, label, size) in NSGA_BOXES.items():
        if key.startswith("s") and int(key[1]) > survivors:
            continue
        hot = key in active
        if hot:
            c.rect(x - 5, y - 5, w + 10, h + 10, fc=ORANGE, alpha=0.22, r=9, z=1.5)
        c.rect(x, y, w, h, fc=fill, ec=INK if hot else "#4a4a48", lw=2.0 if hot else 0.9, r=4, alpha=alpha(key),
               z=2)
        color = "white" if key in ("f3", "fn", "f3c") else INK
        if key == "dec_pt":
            c.text(x + w / 2, y + h / 2 + 18, label, size=size, ha="center", alpha=alpha(key))
            c.text(x + w / 2, y + 30, "ya evaluada", size=8.5, color=INK2, ha="center", alpha=alpha(key))
        elif key == "dec_qt":
            c.text(x + w / 2, y + h - 40, label, size=size, ha="center", alpha=alpha(key))
            c.text(x + w / 2, y + h - 80, "+ entrenar", size=9.5, color=INK2, ha="center", alpha=alpha(key))
            if chip:
                c.rect(x + 5, y + 8, w - 10, 44, fc=CARD, ec=ORANGE, lw=1.4, r=5, alpha=alpha(key), z=3)
                c.text(x + w / 2, y + 30, chip, size=8.5, ha="center", weight="bold", alpha=alpha(key),
                       multialignment="center")
        elif label:
            c.text(x + w / 2, y + h / 2, label, size=size, ha="center", color=color, alpha=alpha(key))

    for p0, p1, ids in NSGA_ARROWS:
        if ids[1].startswith("s") and int(ids[1][1]) > survivors:
            continue
        c.arrow(p0, p1, alpha=alpha(*ids), color=INK if active and on(*ids) else INK2)

    c.text(236, 616, "Población inicial", size=9.5, alpha=alpha("encode"))
    c.arrow((230, 616), (193, 616), alpha=alpha("encode"))
    c.text(402, 607, "Ordenamiento\nno dominado", size=9.5, ha="center", alpha=alpha("f1"))
    c.arrow((402, 587), (402, 567), alpha=alpha("f1"))
    c.text(592, 612, "Distancia de\ncrowding", size=9.5, ha="center", alpha=alpha("f3c"))
    c.arrow((566, 592), (500, 404), alpha=alpha("f3c"))
    c.text(482, 196, "Rechazadas", size=9.5, ha="center", color=INK2, alpha=alpha("rej"))
    c.arrow((450, 206), (437, 222), alpha=alpha("rej"))
    c.arrow((484, 210), (484, 291), alpha=alpha("rej"))

    loop_alpha = 1.0 if (not active or "loop" in active) else DIM
    loop_color = INK if "loop" in active else INK2
    c.line([590, 590, 16, 16], [300, 134, 134, 465], color=loop_color, lw=1.3, alpha=loop_alpha)
    c.arrow((16, 465), (39, 465), color=loop_color, alpha=loop_alpha)
    c.text(300, 121, "$t \\leftarrow t+1$  (se repite cada generación)", size=10, ha="center", color=loop_color,
           alpha=loop_alpha)


# -------------------------------------------------------------------------------------------- shared panels

def draw_encoding(c, t):
    """Chromosome -> CGP blocks -> CNN, revealed in that order as t goes from 0 to 1."""
    panel(c, "Codificación CGP", "Cromosoma  →  3 bloques CGP  →  red convolucional")
    rng = np.random.default_rng(3)
    x0 = 686
    genes = rng.random(30)                                     # 6 nodes x 5 genes
    c.text(x0, 562, "Cromosoma: genes reales en [0, 1)", size=11, weight="bold")
    end = gene_strip(c, x0, 524, genes, [blend(BLUE_LIGHT, BLUE, g) for g in genes], reveal=seg(t, 0.0, 0.3))
    c.text(end + 6, 534, "…", size=14, color=INK2)
    c.text(x0, 505, "5 genes por nodo: función · 2 entradas · kernel · canales  (41 nodos × 5 = 205 por bloque)",
           size=9.5, color=INK2)

    b = seg(t, 0.3, 0.68)
    c.text(x0, 472, "Decodificar: 3 bloques CGP de 10 × 4 nodos (level-back = 1)", size=11, weight="bold",
           alpha=0.25 + 0.75 * (b > 0))
    top, dy, dx = 448, 12.5, 24               # first row, row spacing, column spacing of a block
    block_x = [736, 892, 1048]                # left column of each block
    c.text(716, top - 4.5 * dy + 14, "imagen", size=8.5, color=INK2, ha="center")
    for k, bx in enumerate(block_x):
        active, edges = cgp_active_nodes(np.random.default_rng(10 + k))
        for col in range(4):
            for row in range(10):
                on = row in active[col] and b > 0.15 + 0.2 * col
                c.circle(bx + col * dx, top - row * dy, 3.6, fc=BLUE if on else "#e4e3de", ec="none", z=4)
        for (c0, r0), (c1, r1) in edges:
            if b > 0.15 + 0.2 * c1:
                c.line([bx + c0 * dx, bx + c1 * dx], [top - r0 * dy, top - r1 * dy], color=BLUE, lw=1.1, z=3)
        if b > 0.1:
            for r0 in active[0]:
                c.line([bx - 20, bx], [top - 4.5 * dy, top - r0 * dy], color=BLUE, lw=1.0, z=3)
            out_row = active[3][0]
            c.line([bx + 3 * dx, bx + 3 * dx + 22], [top - out_row * dy, top - 4.5 * dy], color=BLUE, lw=1.1)
        c.text(bx + 1.5 * dx, top - 10 * dy - 6, f"bloque {k + 1}", size=9, color=INK2, ha="center")
        if k < 2:
            c.text(bx + 3 * dx + 44, top - 4.5 * dy + 14, "pool", size=8.5, color=INK2, ha="center")

    d = seg(t, 0.68, 1.0)
    c.text(x0, 300, "Red resultante (CNN)", size=11, weight="bold", alpha=0.25 + 0.75 * (d > 0))
    layers = ["Imagen\n32×32", "Bloque 1", "Max-pool", "Bloque 2", "Max-pool", "Bloque 3", "GAP + FC\n10 clases"]
    fills = [CARD, BLUE_LIGHT, "#f0efeb", BLUE_LIGHT, "#f0efeb", BLUE_LIGHT, CARD]
    for i, (name, fill) in enumerate(zip(layers, fills)):
        if d >= (i + 1) / len(layers) - 1e-6:
            lx = x0 + i * 81                  # left edge of layer box i
            c.rect(lx, 226, 70, 50, fc=fill, ec=AXIS, lw=1.0, r=5)
            c.text(lx + 35, 251, name, size=9, ha="center")
            if i:
                c.arrow((lx - 11, 251), (lx - 1, 251), scale=9)
    if d >= 1.0:
        c.text(x0, 180, "Cada red se entrena y se evalúa  →  fitness = (error de validación, MACs)", size=11)
        c.text(x0, 150, "Población inicial: N cromosomas generados al azar", size=10.5, color=INK2)


def cgp_active_nodes(rng, rows=10, cols=4):
    """Active nodes per column and their links in one illustrative CGP block with level-back 1."""
    active = {cols - 1: [int(rng.integers(rows))]}
    edges = []
    for col in range(cols - 1, 0, -1):
        sources = set()
        for r in active[col]:
            for src in rng.choice(rows, size=int(rng.integers(1, 3)), replace=False):
                sources.add(int(src))
                edges.append(((col - 1, int(src)), (col, r)))
        active[col - 1] = sorted(sources)[:3]
    edges = [e for e in edges if e[0][1] in active[e[0][0]]]
    return active, edges






def plot_sorting(ax, case, k):
    """R_t with its first k fronts colored (k = 0: parents and children; k >= 4: every front)."""
    n, err, macs = case["n"], case["err"], case["macs"]
    fi = front_index(case)
    for i in range(len(err)):
        marker = "o" if i < n else "D"
        if k == 0:
            color = BLUE if i < n else ORANGE
        elif fi[i] < k or k >= 4:
            color = FRONT_COLORS[min(fi[i], 3)]
        else:
            color = STOPPED
        dots(ax, [err[i]], [macs[i]], color, marker=marker)
    for r, front in enumerate(case["fronts"]):
        if k and (r < min(k, 3) or k >= 4):
            front_line(ax, err[front], macs[front], FRONT_COLORS[min(r, 3)], lw=2.0 if r < 3 else 1.2,
                       alpha=1.0 if r < 3 else 0.55)
            if r < 3:
                last = front[int(np.argmax(err[front]))]        # right end of the front
                ax.text(err[last] + 0.5, macs[last] * 0.86, f"$F_{r + 1}$", fontsize=11, color=INK, zorder=6)
    if k >= 4:
        worst = [i for f in case["fronts"][3:] for i in f]
        j = worst[int(np.argmax(err[worst]))]
        ax.text(err[j] + 0.5, macs[j] * 0.86, "$F_4 … F_n$", fontsize=11, color=INK, zorder=6)


def plot_survival(ax, case, phase):
    """
    Survival into P_{t+1}: 0 F1 enters, 1 F2 enters, 2 crowding of the split front, 3 the split front is cut,
    4 the rest is rejected, 5 survivors become the new population.
    """
    n, err, macs, F = case["n"], case["err"], case["macs"], case["F"]
    fi = front_index(case)
    chosen, split = survival(case)
    sk = split["k"]                               # index of the front that does not fit
    for i in range(len(err)):
        marker = "o" if i < n else "D"
        r = fi[i]
        if phase >= 5:
            state = "in" if i in chosen else "out"
        elif r < sk:
            state = "in" if r <= phase else "wait"
        elif r == sk:
            state = "wait" if phase < 3 else ("in" if i in split["keep"] else "out")
        else:
            state = "out" if phase >= 4 else "wait"
        if state == "out":
            ax.scatter(err[i], macs[i], s=46, marker="X", color=STOPPED, edgecolor="white", lw=0.8, zorder=3)
        elif state == "wait":
            dots(ax, [err[i]], [macs[i]], FRONT_COLORS[min(r, 3)], marker=marker, alpha=0.3)
        elif phase >= 5:
            dots(ax, [err[i]], [macs[i]], BLUE, marker=marker)
        else:
            dots(ax, [err[i]], [macs[i]], FRONT_COLORS[min(r, 3)], marker=marker, size=80, edge=ADMITTED, lw=2.0)
    if phase in (2, 3):
        front = np.array(split["front"])
        order = front[np.argsort(err[front])]     # members of the split front sorted by error
        cd = dict(zip(split["front"], split["cd"]))
        for a, i, b in zip(order[:-2], order[1:-1], order[2:]):
            ax.add_patch(Rectangle((err[a], macs[b]), err[b] - err[a], macs[a] - macs[b], fc=FRONT_COLORS[2],
                                   ec=FRONT_COLORS[2], alpha=0.10 if phase == 2 else 0.05, lw=1.0, zorder=2))
        for i in order:
            keep = i in split["keep"]
            label = "∞" if np.isinf(cd[i]) else f"{cd[i]:.2f}".replace(".", ",")
            weight = "bold" if (phase == 3 and keep) else "normal"
            ax.text(err[i] + 0.35, macs[i] * 1.12, label, fontsize=8.5, color=INK, fontweight=weight, zorder=6)
        front_line(ax, err[front], macs[front], FRONT_COLORS[2], lw=1.4, alpha=0.8)


def survival_subtitle(case, phase):
    chosen, split = survival(case)
    sizes = [len(f) for f in case["fronts"]]
    n = case["n"]
    filled = [sizes[0], sizes[0] + sizes[1], sizes[0] + sizes[1], n, n, n][phase]
    texts = [f"$F_1$ entra completo ({sizes[0]} individuos, anillo verde)",
             f"$F_2$ también cabe completo ({sizes[1]} individuos)",
             f"Quedan {n - filled} lugares y $F_3$ tiene {sizes[2]}: se ordena por distancia de crowding",
             f"Pasan los {n - sizes[0] - sizes[1]} de mayor crowding (los extremos tienen ∞)",
             "El resto de los frentes se rechaza",
             f"$P_{{t+1}}$ completa: pasa a ser la población de la siguiente generación"]
    return f"$P_{{t+1}}$: {filled} / {n}   ·   " + texts[phase]


MARKER_LEGEND = "Círculos: padres ($P_t$)   ·   rombos: hijos ($Q_t$)"






# ------------------------------------------------------------------------------------------ original (paper)

def build_original(preview=None):
    movie = Movie("0_original_nsga2.gif", preview)
    case = nsga_case(24)                      # R_t of the illustration
    n, err, macs, F = case["n"], case["err"], case["macs"], case["F"]
    chip = "36\népocas"
    xlim = (err.min() - 1.5, err.max() + 3.0)
    budget_rect, scatter_rect = (700, 182, 200, 340), (985, 205, 250, 350)

    def encode(c, t):
        draw_nsga_diagram(c, active={"encode", "pt"}, chip=chip)
        draw_encoding(c, t)
    movie.tween(encode, 16, 6000)

    def eval_initial(c, t):
        k = t * n                              # individuals trained so far (fractional)
        done = np.clip(k - np.arange(n), 0, 1) * 36
        draw_nsga_diagram(c, active={"encode", "pt"}, chip=chip)
        panel(c, "Evaluar la población inicial", f"Entrenadas: {int(k + 1e-6)} / {n}   ·   {done.sum():.0f} épocas")
        draw_budget(c, budget_rect, done, 36, [BLUE] * n, xticks=(0, 12, 24, 36), title="Épocas por individuo")
        ax = macs_axes(c, scatter_rect, xlim)
        ready = done >= 36 - 1e-6
        dots(ax, err[:n][ready], macs[:n][ready], BLUE)
    movie.tween(eval_initial, 16, 4500)

    # ---- binary tournament
    rank = np.empty(n, dtype=int)             # front of each parent inside P_t
    crowd = np.empty(n)                       # crowding distance of each parent inside its front
    for r, front in enumerate(nondominated_fronts(F[:n])):
        rank[front] = r
        crowd[front] = crowding_distance(F[:n][front])
    pairs = [(a, b) for a in range(n) for b in range(n) if dominates(F[a], F[b])]   # (winner, loser) pairs
    dom_pair = min(pairs, key=lambda p: abs(err[p[1]] - err[p[0]] - 5) + 8 * abs(F[p[1], 1] - F[p[0], 1] - 0.5))
    same = max(nondominated_fronts(F[:n]), key=len)   # largest front of P_t: its middle members have finite crowding
    finite = [i for i in same if np.isfinite(crowd[i])]
    crowd_pair = (max(finite, key=lambda i: crowd[i]), min(finite, key=lambda i: crowd[i]))

    def tournament(c, stage, t=1.0):
        pairs = [dom_pair, crowd_pair]
        cur = pairs[min(stage // 2, 1)]       # pair of the tournament on screen
        filled = 0 if stage == 0 else 1 if stage in (1, 2) else 2 if stage == 3 else 2 + int(round(t * (n - 2)))
        draw_nsga_diagram(c, active={"pt", "mating"}, chip=chip)
        verdict = ["Torneo 1: dos padres al azar, A y B",
                   "A domina a B (menos error y menos MACs)  →  gana A",
                   "Torneo 2: C y D, ninguno domina al otro",
                   "Empate en dominancia  →  gana C, con mayor distancia de crowding",
                   f"Mating pool completo: {n} padres ({n // 2} parejas)"][stage]
        panel(c, "Selección de padres: torneo binario", verdict)
        ax = macs_axes(c, (735, 230, 495, 320), xlim)
        dots(ax, err[:n], macs[:n], BLUE, alpha=0.35 if stage < 4 else 1.0)
        if stage < 4:
            a, b = cur
            names = ("A", "B") if stage < 2 else ("C", "D")
            win = stage in (1, 3)
            dots(ax, [err[a]], [macs[a]], BLUE, size=90)
            dots(ax, [err[b]], [macs[b]], BLUE if not win else STOPPED, size=90)
            for i, name in zip((a, b), names):
                ax.scatter(err[i], macs[i], s=420, facecolor="none", edgecolor=INK if not win or i == a else AXIS,
                           lw=1.6, zorder=5)
                ax.text(err[i] - 0.6, macs[i] * 1.3, name, fontsize=12, fontweight="bold", ha="right", zorder=6)
            if stage == 1:
                ax.add_patch(Rectangle((err[a], macs[a]), 60, 1e5, fc=BLUE, alpha=0.08, zorder=1))
                ax.text(err[a] + 0.5, 1700, "región dominada por A", fontsize=8.5, color=INK2, zorder=6)
            if stage == 3:
                for i in (a, b):
                    ax.text(err[i] + 0.5, macs[i] * 0.78, f"crowding {crowd[i]:.2f}".replace(".", ","),
                            fontsize=8.5, color=INK2, zorder=6)
        c.text(684, 198, "Mating pool", size=10.5, weight="bold")
        for s in range(n):
            c.rect(684 + s * 22.5, 146, 18, 30, fc=BLUE if s < filled else CARD, ec=AXIS if s >= filled else "none",
                   lw=0.8, r=3)

    for stage, ms in enumerate([1800, 3200, 1800, 3600]):
        movie.still(lambda c, s=stage: tournament(c, s), ms)
    movie.tween(lambda c, t: tournament(c, 4, t), 8, 3000)

    # ---- crossover and mutation
    def variation(c, t):
        draw_nsga_diagram(c, active={"mating", "qt"}, chip=chip)
        draw_variation(c, t, n)
    movie.tween(variation, 18, 6000)

    # ---- evaluation of the children: the expensive step
    def eval_children(c, t):
        k = t * n
        done = np.clip(k - np.arange(n), 0, 1) * 36
        draw_nsga_diagram(c, active={"qt", "dec_qt"}, chip=chip)
        panel(c, "Evaluar los hijos ($Q_t$): el paso caro", f"Entrenados: {int(k + 1e-6)} / {n}   ·   "
                                                             f"{done.sum():.0f} épocas en esta generación")
        draw_budget(c, budget_rect, done, 36, [ORANGE] * n, xticks=(0, 12, 24, 36), title="Épocas por hijo")
        ax = macs_axes(c, scatter_rect, xlim)
        dots(ax, err[:n], macs[:n], BLUE, alpha=0.45)
        ready = done >= 36 - 1e-6
        dots(ax, err[n:][ready], macs[n:][ready], ORANGE, marker="D")
    movie.tween(eval_children, 16, 6000)

    # ---- non-dominated sorting
    def sorting(c, k):
        draw_nsga_diagram(c, active={"dec_pt", "dec_qt", "f1", "f2", "f3", "fn"}, chip=chip)
        sizes = [len(f) for f in case["fronts"]]
        sub = [MARKER_LEGEND, f"$F_1$:{sizes[0]} individuos no dominados",
               f"$F_2$: {sizes[1]} individuos", f"$F_3$: {sizes[2]} individuos",
               f"$F_4 … F_n$: los {sum(sizes[3:])} restantes, en {len(sizes) - 3} frentes más"][k]
        panel(c, "Ordenamiento no dominado de $R_t = P_t \\cup Q_t$", sub)
        plot_sorting(macs_axes(c, (735, 175, 495, 380), xlim), case, k)
    for k, ms in enumerate([2000, 2200, 1800, 1800, 3500]):
        movie.still(lambda c, k=k: sorting(c, k), ms)

    # ---- survival with crowding distance
    def surviving(c, phase):
        boxes = {0: {"f1", "s1", "pnext"}, 1: {"f2", "s2", "pnext"}, 2: {"f3", "f3c"}, 3: {"f3c", "s3", "pnext"},
                 4: {"fn", "f3c", "rej"}, 5: {"s1", "s2", "s3", "pnext", "loop"}}[phase]
        draw_nsga_diagram(c, active=boxes, chip=chip, survivors=[1, 2, 2, 3, 3, 3][phase])
        panel(c, "Supervivencia: los N mejores pasan a $P_{t+1}$", survival_subtitle(case, phase))
        plot_survival(macs_axes(c, (735, 175, 495, 380), xlim), case, phase)
    for phase, ms in enumerate([2200, 2000, 4000, 3200, 2200, 3500]):
        movie.still(lambda c, p=phase: surviving(c, p), ms)

    # ---- generations and final selection
    history = toy_history(np.random.default_rng(7), 24, 30)
    shown_gens = [1, 5, 10, 20, 30]

    def generations(c, t):
        g_now = max(1, int(round(t * 30)))   # last generation drawn
        draw_nsga_diagram(c, active={"loop", "pt", "s1", "s2", "s3", "pnext"}, chip=chip)
        panel(c, "Evolución del frente de Pareto", f"Generación {g_now} de 30   ·   {24 * g_now} arquitecturas "
                                                   "evaluadas")
        ax = macs_axes(c, (735, 175, 495, 380), (2, 30))
        plot_history(ax, history, g_now, shown_gens)
    movie.tween(generations, 18, 3500, step_ms=110)

    def final(c):
        draw_nsga_diagram(c, active={"s1", "s2", "s3", "pnext"}, chip=chip)
        panel(c, "Selección final: knee & boundary", "Sobre el frente de Pareto de todo lo evaluado")
        ax = macs_axes(c, (735, 175, 495, 380), (2, 30))
        plot_history(ax, history, 30, [30], faint=True)
        plot_knee_boundary(ax, history)
    movie.still(final, 6500)

    movie.save()


def draw_variation(c, t, n):
    """Two parents -> SBX children -> mutated children -> the offspring population Q_t."""
    panel(c, "Variación: cruza SBX + mutación polinomial", "Genes azules vienen del padre 1, naranjos del padre 2")
    rng = np.random.default_rng(21)
    g = 30
    p1, p2 = rng.random(g), rng.random(g)              # gene values of the two parents
    crossed = rng.random(g) < 0.5                       # genes crossed by SBX (prob_per_variable = 0.5)
    from_other = crossed & (rng.random(g) < 0.5)        # crossed genes whose child values were swapped
    jitter = rng.normal(0, 0.05, g) * crossed           # SBX spread; eta = 20 keeps children near the parents
    c1 = np.clip(np.where(from_other, p2, p1) + jitter, 0, 1)
    c2 = np.clip(np.where(from_other, p1, p2) - jitter, 0, 1)
    mut1, mut2 = rng.random(g) < 0.3, rng.random(g) < 0.3   # genes changed by polynomial mutation
    m1 = np.clip(c1 + rng.normal(0, 0.25, g) * mut1, 0, 1)
    m2 = np.clip(c2 + rng.normal(0, 0.25, g) * mut2, 0, 1)

    def tint(values, from_p2):
        return [blend(ORANGE_LIGHT, ORANGE, v) if o else blend(BLUE_LIGHT, BLUE, v) for v, o in zip(values, from_p2)]

    x0 = 772
    rows = [("Padre 1", 548, p1, np.zeros(g, bool), None, seg(t, 0.0, 0.2)),
            ("Padre 2", 520, p2, np.ones(g, bool), None, seg(t, 0.0, 0.2)),
            ("Hijo 1", 432, c1, from_other, None, seg(t, 0.25, 0.5)),
            ("Hijo 2", 404, c2, ~from_other, None, seg(t, 0.25, 0.5)),
            ("Hijo 1", 316, m1, from_other, mut1, seg(t, 0.55, 0.75)),
            ("Hijo 2", 288, m2, ~from_other, mut2, seg(t, 0.55, 0.75))]
    for name, y, values, origin, outline, reveal in rows:
        c.text(684, y + 10, name, size=10, color=INK2 if reveal > 0 else RULE)
        gene_strip(c, x0, y, values, tint(values, origin), outline=outline, reveal=reveal)
    c.text(772, 478, "SBX: cada gen se cruza con prob. 0,5; los hijos quedan cerca de los padres", size=10,
           alpha=1.0 if t >= 0.25 else 0.25)
    c.arrow((740, 506), (740, 458), alpha=1.0 if t >= 0.25 else 0.25)
    c.text(772, 362, "Mutación polinomial: los genes con borde negro cambian de valor", size=10,
           alpha=1.0 if t >= 0.55 else 0.25)
    c.arrow((740, 398), (740, 342), alpha=1.0 if t >= 0.55 else 0.25)
    q = seg(t, 0.8, 1.0)
    c.text(684, 240, f"Se repite con las {n // 2} parejas  →  $Q_t$: {n} hijos", size=11, weight="bold",
           alpha=1.0 if q > 0 else 0.25)
    for s in range(int(round(q * n))):
        c.marker(696 + s * 22.5, 200, ORANGE, marker="D", size=60)


def toy_history(rng, n, gens):
    """Illustrative evaluations of every generation; later generations are better on average."""
    rows = []
    for g in range(1, gens + 1):
        e, m = toy_archs(rng, n, shift=4.0 - 7.0 * (1 - np.exp(-g / 8)), noise=2.4)
        rows.append((np.full(n, g), e, m))
    gen, err, macs = (np.concatenate(v) for v in zip(*rows))
    return {"gen": gen, "err": err, "macs": macs}


def plot_history(ax, history, g_now, shown_gens, faint=False):
    """Points colored by generation and the accumulated Pareto front at some generations (paper figs. 13-15)."""
    gen, err, macs = history["gen"], history["err"], history["macs"]
    colors = [GEN_RAMP[min(int((g - 1) / 30 * len(GEN_RAMP)), len(GEN_RAMP) - 1)] for g in gen]
    upto = gen <= g_now
    ax.scatter(err[upto], macs[upto], s=14, c=np.array(colors)[upto], alpha=0.35 if faint else 0.7, lw=0, zorder=2)
    for k, g in enumerate(shown_gens):
        if g > g_now:
            continue
        sel = np.flatnonzero(gen <= g)
        front = sel[nondominated_fronts(np.column_stack([err[sel], np.log10(macs[sel])]))[0]]
        color = GEN_RAMP[min(int((g - 1) / 30 * len(GEN_RAMP)), len(GEN_RAMP) - 1)] if len(shown_gens) > 1 else INK2
        order = np.argsort(err[front])
        ax.step(err[front][order], macs[front][order], where="post", color=color, lw=2.0, zorder=3,
                label=f"frente en la generación {g}")
    if len(shown_gens) > 1 and g_now >= shown_gens[0]:
        ax.legend(loc="upper right", fontsize=8.5, frameon=False, labelcolor=INK2)


def plot_knee_boundary(ax, history):
    """Boundary heavy (least error), boundary light (fewest MACs) and the knee, as the notebooks select them."""
    err, macs = history["err"], history["macs"]
    front = np.array(nondominated_fronts(np.column_stack([err, np.log10(macs)]))[0])
    heavy, light = front[np.argmin(err[front])], front[np.argmin(macs[front])]
    e = (err[front] - err[front].min()) / np.ptp(err[front])           # error scaled to [0, 1] on the front
    m = (macs[front] - macs[front].min()) / np.ptp(macs[front])        # MACs scaled to [0, 1] on the front
    dist = np.hypot(e, m)
    dist[np.isin(front, [heavy, light])] = np.inf
    knee = front[np.argmin(dist)]
    for i, marker, name in [(heavy, "o", "boundary heavy\n(menor error)"), (knee, "s", "knee\n(codo)"),
                            (light, "^", "boundary light\n(menos MACs)")]:
        ax.scatter(err[i], macs[i], s=130, marker=marker, color=ORANGE, edgecolor="white", lw=1.5, zorder=6)
        ax.text(err[i] + 0.8, macs[i], name, fontsize=9, va="center", color=INK, zorder=7,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))


# ------------------------------------------------------------------------------------------ strategy B

def build_b(preview=None):
    movie = Movie("1_estrategia_B_subconjunto.gif", preview)
    chip = "10 épocas\n15k imágenes"

    rng = np.random.default_rng(4)
    subset = set(rng.choice(40, 15, replace=False).tolist())   # tiles of 1 000 images in the fixed subset

    def data(c, t):
        draw_nsga_diagram(c, active={"qt", "dec_qt"}, chip=chip)
        panel(c, "Datos de CIFAR-10 durante la búsqueda", "Cada cuadro = 1 000 imágenes")
        c.text(684, 568, nb("Entrenamiento de búsqueda: 40 000 imágenes"), size=11, weight="bold")
        order = sorted(subset)
        lit = set(order[:int(round(seg(t, 0.1, 0.9) * 15))])  # subset tiles already highlighted
        for k in range(40):
            x, y = 684 + (k % 10) * 54, 500 - (k // 10) * 50   # bottom-left corner of tile k
            c.rect(x, y, 48, 42, fc=BLUE if k in lit else "#ecebe7", r=4)
        c.text(684, 300, nb(f"Subconjunto B: {len(lit) * 1000:,} imágenes".replace(",", " ")), size=11,
               weight="bold", color=INK)
        c.text(684, 278, "fijo durante toda la búsqueda (37,5 %)", size=10.5, color=INK2)
        c.text(684, 232, nb("Validación: 10 000 imágenes (igual en B, C y D)"), size=11, weight="bold")
        for k in range(10):
            c.rect(684 + k * 54, 170, 48, 42, fc=AQUA, alpha=0.85, r=4)
        c.text(684, 142, nb("Entrenamiento final: las 50 000 imágenes de entrenamiento"), size=10.5, color=INK2)
    movie.tween(data, 14, 6000)

    case = nsga_case(12, seed=40)
    n, err, macs = case["n"], case["err"], case["macs"]
    xlim = (err.min() - 1.5, err.max() + 3.0)
    budget_rect, scatter_rect = (700, 182, 210, 340), (985, 205, 250, 350)

    def training(c, t):
        k = t * n
        done = np.clip(k - np.arange(n), 0, 1) * 10
        images = done.sum() * 15000 / 1e6
        draw_nsga_diagram(c, active={"qt", "dec_qt"}, chip=chip)
        panel(c, "Evaluar hijos: 10 épocas con 15 000 imágenes",
              f"Entrenados: {int(k + 1e-6)} / {n}   ·   {images:.2f} M imágenes".replace(".", ","))
        draw_budget(c, budget_rect, done, 10, [ORANGE] * n, frac=0.375, xticks=(0, 5, 10),
                    title="Épocas por hijo (alto = datos)")
        ax = macs_axes(c, scatter_rect, xlim)
        dots(ax, err[:n], macs[:n], BLUE, alpha=0.45)
        ready = done >= 10 - 1e-6
        dots(ax, err[n:][ready], macs[n:][ready], ORANGE, marker="D")
    movie.tween(training, 14, 5000)
    movie.save()


# ------------------------------------------------------------------------------------------ strategy C

def progressive_case(seed=11):
    """Illustrative children of one generation with their errors after 1, 3 and 10 epochs, and C's promotions."""
    rng = np.random.default_rng(seed)
    n = 12
    log_m = rng.uniform(np.log10(25), np.log10(1300), n)
    e10 = 31.0 - 7.0 * log_m + rng.normal(0, 2.4, n)        # error after 10 epochs
    e3 = e10 + 8.0 + rng.normal(0, 2.0, n)                  # error after 3 epochs
    e1 = e3 + 20.0 + rng.normal(0, 4.0, n)                  # error after 1 epoch
    order1 = nsga2_order(np.column_stack([e1, log_m]))      # NSGA-II ranking at E1
    alive2 = order1[:6]                                     # top 50 % of the generation
    order2 = [alive2[i] for i in nsga2_order(np.column_stack([e3[alive2], log_m[alive2]]))]
    alive3 = order2[:3]                                     # top 25 % of the generation
    return {"n": n, "macs": 10 ** log_m, "e": [e1, e3, e10], "order1": order1, "order2": order2,
            "alive2": alive2, "alive3": alive3}


def build_c(preview=None):
    """Strategy C: only the staged evaluation of one generation's children (E1, E2, E3), diagram and panel only."""
    movie = Movie("2_estrategia_C_progresiva.gif", preview)
    chip = "1 → 3 → 10\népocas"
    pc = progressive_case()
    n, macs = pc["n"], pc["macs"]
    e1, e3, e10 = pc["e"]
    marks = [(1, "E1"), (3, "E2"), (10, "E3")]
    budget_rect, scatter_rect = (700, 182, 210, 340), (985, 205, 250, 350)
    xlim = (min(e10) - 3, max(e1) + 4)

    def scene(c, sub, done, colors, positions, styles, ranks=None):
        draw_nsga_diagram(c, active={"qt", "dec_qt"}, chip=chip)
        panel(c, "Evaluar hijos por etapas (E1 = 1, E2 = 3, E3 = 10 épocas)", sub)
        draw_budget(c, budget_rect, done, 10, colors, marks=marks, xticks=(0, 1, 3, 10), title="Épocas por hijo")
        ax = macs_axes(c, scatter_rect, xlim)
        for i in range(n):
            style = styles[i]                  # "alive", "stopped" or None (not evaluated yet)
            if style is None:
                continue
            dots(ax, [positions[i]], [macs[i]], ORANGE if style == "alive" else MUTED, marker="D",
                 hollow=style == "stopped")
            if ranks is not None and ranks.get(i) is not None:
                ax.text(positions[i] + 1.0, macs[i] * 0.86, str(ranks[i]), fontsize=8, color=INK2, zorder=6)

    stage_of = np.zeros(n, dtype=int)         # last stage reached: 1, 2 or 3
    stage_of[pc["alive2"]] = 2
    stage_of[pc["alive3"]] = 3

    def e1_train(c, t):
        done = np.full(n, t * 1.0)
        scene(c, f"E1: {int(t * n + 1e-6)} / 12 hijos con 1 época", done, [ORANGE] * n, e1,
              ["alive" if t >= 1 - 1e-6 else None] * n)
    movie.tween(e1_train, 8, 3500)

    def cut(c, which):
        alive = pc["alive2"] if which == 1 else pc["alive3"]
        pool = range(n) if which == 1 else pc["alive2"]
        order = pc["order1"] if which == 1 else pc["order2"]
        pos = e1 if which == 1 else np.where(stage_of >= 2, e3, e1)
        done = np.where(stage_of >= 2, 3.0, 1.0) if which == 2 else np.ones(n)
        colors = [ORANGE if i in alive else STOPPED for i in range(n)]
        styles = ["alive" if i in alive else "stopped" for i in range(n)]
        ranks = {i: order.index(i) + 1 for i in pool}
        sub = ("Siguen 6 de 12 (50 %)" if which == 1 else "Siguen 3 de 6 (25 % del total)")
        scene(c, sub + "   ·   número = orden de NSGA-II   ·   ◇ = se detiene", done, colors, pos, styles, ranks)
    movie.still(lambda c: cut(c, 1), 5000)

    def e2_train(c, t):
        alive = np.isin(np.arange(n), pc["alive2"])
        done = np.where(alive, 1.0 + 2.0 * t, 1.0)
        pos = np.where(alive, e1 + (e3 - e1) * t, e1)
        scene(c, "E2: 6 hijos continúan de 1 a 3 épocas", done,
              [ORANGE if a else STOPPED for a in alive], pos, ["alive" if a else "stopped" for a in alive])
    movie.tween(e2_train, 12, 3500)
    movie.still(lambda c: cut(c, 2), 5000)

    def e3_train(c, t):
        a3 = np.isin(np.arange(n), pc["alive3"])
        done = np.where(a3, 3.0 + 7.0 * t, np.where(stage_of >= 2, 3.0, 1.0))
        pos = np.where(a3, e3 + (e10 - e3) * t, np.where(stage_of >= 2, e3, e1))
        scene(c, "E3: 3 hijos continúan de 3 a 10 épocas", done, [ORANGE if s == 3 else STOPPED for s in stage_of],
              pos, ["alive" if s == 3 else "stopped" for s in stage_of])
    movie.tween(e3_train, 14, 5000)
    movie.save()


# ------------------------------------------------------------------------------------------ strategy D

def threshold_case(seed=5):
    """
    Illustrative calibration of D's thresholds and one generation of children checked against them.
    Threshold at epoch e: error <= a_e + b_e * log10(MACs) + m_e, with m_e the 75th percentile of the residuals.
    """
    rng = np.random.default_rng(seed)
    cal_log = rng.uniform(np.log10(25), np.log10(1300), 360)       # MACs of the calibration networks (log10)
    cal_e1 = 66.0 - 9.0 * cal_log + rng.normal(0, 5.0, 360)        # their error at epoch 1
    cal_e3 = 46.0 - 8.0 * cal_log + rng.normal(0, 4.0, 360)        # their error at epoch 3
    thr = []
    for e in (cal_e1, cal_e3):
        b, a = np.polyfit(cal_log, e, 1)
        m = np.percentile(e - (a + b * cal_log), 75)
        thr.append((a, b, m))
    n = 12
    log_m = rng.uniform(np.log10(25), np.log10(1300), n)
    fail1 = rng.choice(n, 3, replace=False)                         # switched off at epoch 1
    alive2 = [i for i in range(n) if i not in fail1]
    fail3 = rng.choice(alive2, 2, replace=False)                    # switched off at epoch 3
    alive3 = [i for i in alive2 if i not in fail3]
    (a1, b1, m1), (a3, b3, m3) = thr
    r1 = np.where(np.isin(np.arange(n), fail1), m1 + rng.uniform(2, 8, n), rng.uniform(-9, m1 - 1.5, n))
    r3 = np.where(np.isin(np.arange(n), fail3), m3 + rng.uniform(2, 6, n), rng.uniform(-7, m3 - 1.5, n))
    e1 = a1 + b1 * log_m + r1
    e3 = np.minimum(a3 + b3 * log_m + r3, e1 - 6)
    e10 = e3 - 8.0 + rng.normal(0, 1.5, n)
    return {"n": n, "macs": 10 ** log_m, "e": [e1, e3, e10], "thr": thr, "alive2": alive2, "alive3": alive3,
            "cal": (10 ** cal_log, cal_e1)}


def threshold_x(thr, macs):
    a, b, m = thr
    return a + b * np.log10(macs) + m


def build_d(preview=None):
    movie = Movie("3_estrategia_D_umbral.gif", preview)
    chip = "umbral en\népocas 1 y 3"

    dc = threshold_case()
    n, macs = dc["n"], dc["macs"]
    e1, e3, e10 = dc["e"]
    (a1, b1, m1), (a3, b3, m3) = dc["thr"]
    xlim = (min(e10.min(), 10) - 3, 78)
    yy = np.array([16, 2600])                 # MACs range of the threshold lines

    def calibration(c, t):
        draw_nsga_diagram(c, active={"qt", "dec_qt"}, chip=chip)
        panel(c, "Umbral de la época 1", "Cada punto gris: una red de C medida tras 1 época")
        ax = macs_axes(c, (735, 200, 495, 350), xlim)
        cal_macs, cal_e1 = dc["cal"]
        ax.scatter(cal_e1, cal_macs, s=10, color=AXIS, alpha=0.8, lw=0, zorder=2)
        r = seg(t, 0.15, 0.5)
        if r > 0:
            ax.plot(a1 + b1 * np.log10(yy), yy, color=INK2, lw=1.4, ls=(0, (4, 3)), alpha=r, zorder=3)
            ax.text(a1 + b1 * np.log10(1800) - 1, 1800, "regresión", fontsize=8.5, color=INK2, ha="right", alpha=r)
        s = seg(t, 0.55, 1.0)
        if s > 0:
            x_thr = a1 + b1 * np.log10(yy) + m1 * s
            ax.plot(x_thr, yy, color=INK, lw=2.2, zorder=4)
            ax.fill_betweenx(yy, x_thr, [90, 90], color=RED, alpha=0.06 * s, zorder=1)
            if s >= 1:
                ax.text(a1 + b1 * np.log10(25) + m1 + 1.5, 22, "se apaga  →", fontsize=9, color=RED, zorder=6)
                ax.text(a1 + b1 * np.log10(25) + m1 - 1.5, 22, "←  sigue", fontsize=9, color=INK, ha="right",
                        zorder=6)
                ax.annotate("", xy=(a1 + b1 * np.log10(400) + m1, 400), xytext=(a1 + b1 * np.log10(400), 400),
                            arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2), zorder=6)
                ax.text(a1 + b1 * np.log10(400) + m1 / 2, 490, "+ m (P75)", fontsize=8.5, color=INK, ha="center",
                        zorder=6, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        c.text(684, 130, "Las redes ligeras empiezan peor: su umbral es más permisivo (la recta se inclina).",
               size=10, color=INK2)
    movie.tween(calibration, 14, 6500)

    def check(c, sub, done, pos, styles, thr_lines):
        draw_nsga_diagram(c, active={"qt", "dec_qt"}, chip=chip)
        panel(c, "Evaluar hijos con puntos de control (épocas 1, 3 y 10)", sub)
        colors = [ORANGE if s == "alive" else STOPPED for s in styles]
        draw_budget(c, (700, 182, 210, 340), done, 10, colors, marks=[(1, "1"), (3, "3"), (10, "10")],
                    xticks=(0, 1, 3, 10), title="Épocas por hijo")
        ax = macs_axes(c, (985, 205, 250, 350), xlim)
        for thr, alpha in thr_lines:
            x_thr = threshold_x(thr, yy)
            ax.plot(x_thr, yy, color=INK, lw=2.0, alpha=alpha, zorder=3)
            ax.fill_betweenx(yy, x_thr, [90, 90], color=RED, alpha=0.06 * alpha, zorder=1)
        for i in range(n):
            if styles[i] is None:
                continue
            if styles[i] == "off":
                ax.scatter(pos[i], macs[i], s=50, marker="X", color=MUTED, edgecolor="white", lw=0.8, zorder=5)
            else:
                dots(ax, [pos[i]], [macs[i]], ORANGE, marker="D")

    alive2 = np.isin(np.arange(n), dc["alive2"])
    alive3 = np.isin(np.arange(n), dc["alive3"])
    thr1, thr3 = dc["thr"]

    def epoch1(c, t):
        check(c, f"Época 1: {int(t * n + 1e-6)} / 12 hijos   ·   línea = umbral para sus MACs", np.full(n, t), e1,
              ["alive" if t >= 1 - 1e-6 else None] * n, [(thr1, 1.0)])
    movie.tween(epoch1, 8, 3000)
    movie.still(lambda c: check(
        c, f"Control 1: siguen {int(alive2.sum())} de 12, sin cupo   ·   × = apagada para siempre", np.ones(n), e1,
        ["alive" if a else "off" for a in alive2], [(thr1, 1.0)]), 5000)

    def epoch3(c, t):
        done = np.where(alive2, 1 + 2 * t, 1.0)
        pos = np.where(alive2, e1 + (e3 - e1) * t, e1)
        styles = ["alive" if a else "off" for a in alive2]
        check(c, "Época 3: 9 hijos continúan de 1 a 3 épocas", done, pos, styles, [(thr1, 1 - t), (thr3, t)])
    movie.tween(epoch3, 12, 2500)
    movie.still(lambda c: check(
        c, f"Control 2: siguen {int(alive3.sum())} de 9   ·   × = apagada para siempre", np.where(alive2, 3.0, 1.0),
        np.where(alive2, e3, e1), ["alive" if a else "off" for a in alive3], [(thr3, 1.0)]), 5000)

    def epoch10(c, t):
        done = np.where(alive3, 3 + 7 * t, np.where(alive2, 3.0, 1.0))
        pos = np.where(alive3, e3 + (e10 - e3) * t, np.where(alive2, e3, e1))
        styles = ["alive" if a else "off" for a in alive3]
        check(c, "Época 10: 7 hijos continúan de 3 a 10 épocas", done, pos, styles, [])
    movie.tween(epoch10, 12, 5000)
    movie.save()


# ------------------------------------------------------------------------------------------ strategy B with MOEA/D

MOEAD_BOXES = {   # id: x, y, w, h, fill, text
    "init": (36, 594, 576, 46, FILLS["pop"], "Inicio: 12 vectores de peso λ¹ … λ¹² (Das-Dennis) · vecindad B(i) = "
                                             "los 3 más cercanos"),
    "pop": (36, 532, 576, 46, FILLS["pop"], "Población: 1 solución xⁱ por subproblema · evaluar (B) · punto ideal "
                                            "z*"),
    "sel": (52, 400, 544, 50, FILLS["mating"], "1.  Padres: 2 de la vecindad B(i) (prob. 0,9) o de toda la población"),
    "var": (52, 338, 544, 50, FILLS["mating"], "2.  Cruza SBX + mutación polinomial  →  1 hijo y"),
    "eval": (52, 276, 544, 50, FILLS["dec_qt"], "3.  Evaluar y como en B"),
    "ideal": (52, 214, 544, 50, FILLS["pop"], "4.  Actualizar el punto ideal z* con f(y)"),
    "repl": (52, 152, 544, 50, FILLS["s3"], "5.  Reemplazar cada vecino j ∈ B(i) si g(y | λʲ, z*) < g(xʲ | λʲ, z*)"),
}


def draw_moead_diagram(c, active=()):
    """MOEA/D flow (pymoo's loop): weights and neighborhoods, then one child per subproblem in random order."""
    active = set(active)
    c.rect(28, 140, 592, 340, ec=INK2, lw=1.0, r=6, alpha=0.55 if active else 0.9, z=1)
    loop_on = not active or bool(active & {"sel", "var", "eval", "ideal", "repl"})
    c.text(44, 466, "Para cada subproblema i, en orden aleatorio", size=10.5, weight="bold",
           alpha=1.0 if loop_on else DIM)
    for key, (x, y, w, h, fill, label) in MOEAD_BOXES.items():
        hot = key in active
        a = 1.0 if (not active or hot) else DIM
        if hot:
            c.rect(x - 5, y - 5, w + 10, h + 10, fc=ORANGE, alpha=0.22, r=9, z=1.5)
        c.rect(x, y, w, h, fc=fill, ec=INK if hot else "#4a4a48", lw=2.0 if hot else 0.9, r=5, alpha=a, z=2)
        c.text(x + 14, y + h / 2, label, size=10.5, alpha=a)
        if key == "eval":
            c.rect(x + w - 150, y + 9, 138, h - 18, fc=CARD, ec=ORANGE, lw=1.4, r=5, alpha=a, z=3)
            c.text(x + w - 81, y + h / 2, "10 ép · 15k img", size=9, ha="center", weight="bold", alpha=a)
    c.arrow((324, 594), (324, 579), alpha=1.0 if not active or "pop" in active else DIM)
    c.arrow((324, 532), (324, 481), alpha=1.0 if loop_on else DIM)
    for y in (400, 338, 276, 214):
        c.arrow((324, y), (324, y - 11), alpha=1.0 if loop_on else DIM, scale=9)
    loop_alpha = 1.0 if (not active or "loop" in active) else DIM
    c.line([596, 610, 610, 596], [177, 177, 425, 425], color=INK if "loop" in active else INK2, alpha=loop_alpha)
    c.arrow((604, 425), (597, 425), color=INK if "loop" in active else INK2, alpha=loop_alpha, scale=9)
    c.text(324, 121, "12 hijos = 1 generación (12 evaluaciones) · se repite 10 generaciones", size=10, ha="center",
           color=INK if "loop" in active else INK2, alpha=loop_alpha)


def tcheby(f, lam, z):
    """Tchebycheff value max_k lam_k |f_k - z_k| (pymoo's Tchebicheff decomposition)."""
    return float(np.max(lam * np.abs(np.asarray(f) - z)))


def moead_case():
    """
    Illustrative MOEA/D state in the teammate's objective space f = (error / 100, log10(MACs) / 3).
    Subproblem j keeps a solution near its Tchebycheff direction, slightly behind a linear true front.
    """
    rng = np.random.default_rng(8)
    lam = np.array([[k / 11, 1 - k / 11] for k in range(12)])       # Das-Dennis weights, 2 objectives
    z = np.array([0.085, 0.45])                                     # ideal point
    dirs = 1 / np.maximum(lam, 1e-9)
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)        # Tchebycheff search directions from z
    pop = []
    for j in range(12):
        c = 0.31 + rng.uniform(0.008, 0.03)                          # front line f1 + 0.21 f2 = c, plus a gap
        s = (c - z[0] - 0.21 * z[1]) / (dirs[j, 0] + 0.21 * dirs[j, 1])
        pop.append(z + s * dirs[j])
    pop = np.array(pop)
    neighbors = np.argsort(np.linalg.norm(lam[:, None] - lam[None], axis=2), axis=1, kind="stable")[:, :3]
    i = 6                                                           # subproblem shown in detail
    hood = list(neighbors[i])
    parents = [j for j in hood if j != i][:2]
    child = None
    for s_scale in np.linspace(0.97, 0.75, 23):                     # look for a child that beats 2 of 3 neighbors
        for off in np.linspace(-0.03, 0.03, 13):
            cand = z + s_scale * (pop[i] - z) + off * np.array([1.0, -1.0])
            wins = [tcheby(cand, lam[j], z) < tcheby(pop[j], lam[j], z) for j in hood]
            if sum(wins) == 2 and wins[hood.index(i)] and np.all(cand > z):
                child = cand
                break
        if child is not None:
            break
    return {"lam": lam, "z": z, "dirs": dirs, "pop": pop, "neighbors": neighbors, "i": i, "hood": hood,
            "parents": parents, "child": child}


def moead_generation(case, seed=3):
    """Toy continuation of one MOEA/D generation in objective space, with real Tchebycheff replacement."""
    rng = np.random.default_rng(seed)
    lam, neighbors = case["lam"], case["neighbors"]
    pop = case["pop"].copy()
    z = case["z"].copy()
    for j in case["hood"]:                                          # the detailed child first
        if tcheby(case["child"], lam[j], z) < tcheby(pop[j], lam[j], z):
            pop[j] = case["child"]
    states = []
    for k in [k for k in rng.permutation(12) if k != case["i"]]:
        hood = neighbors[k] if rng.random() < 0.9 else rng.choice(12, 3, replace=False)
        a, b = pop[rng.choice(hood, 2, replace=False)]
        child = (a + b) / 2 + rng.normal(0, 0.012, 2) - 0.012 * (pop[k] - z) / np.linalg.norm(pop[k] - z)
        child = np.maximum(child, z - 0.004)
        z = np.minimum(z, child)
        replaced = [j for j in neighbors[k] if tcheby(child, lam[j], z) < tcheby(pop[j], lam[j], z)]
        pop[replaced] = child
        states.append({"k": k, "child": child, "pop": pop.copy(), "z": z.copy(), "replaced": replaced})
    return states


def moead_axes(c, rect):
    ax = c.inset(*rect)
    style_axes(ax)
    ax.set_xlim(0.05, 0.36)
    ax.set_ylim(0.40, 1.12)
    ax.set_xlabel("f₁ = error / 100", fontsize=10, color=INK2)
    ax.set_ylabel("f₂ = log10(MACs) / 3", fontsize=10, color=INK2)
    return ax


def plot_moead(ax, case, pop=None, z=None, highlight=(), rays_alpha=0.5):
    """Weight directions from z*, the solution of each subproblem and the ideal point."""
    pop = case["pop"] if pop is None else pop
    z = case["z"] if z is None else z
    for j, d in enumerate(case["dirs"]):
        hot = j in highlight
        ax.plot([z[0], z[0] + d[0]], [z[1], z[1] + d[1]], color=ORANGE if hot else AXIS,
                lw=1.8 if hot else 1.0, alpha=1.0 if hot else rays_alpha, zorder=2)
    dots(ax, pop[:, 0], pop[:, 1], BLUE, size=55)
    ax.scatter([z[0]], [z[1]], s=90, marker="*", color=INK, zorder=6)
    ax.text(z[0] + 0.004, z[1] - 0.025, "z*", fontsize=10, color=INK, zorder=6)


def build_moead(preview=None):
    movie = Movie("4_estrategia_B_moead.gif", preview)
    mc = moead_case()
    lam, z, pop, i, hood = mc["lam"], mc["z"], mc["pop"], mc["i"], mc["hood"]
    sup = "¹²³⁴⁵⁶⁷⁸⁹"

    def sup_num(k):
        return "".join(sup[int(d) - 1] if d != "0" else "⁰" for d in str(k))

    def overview(c):
        draw_moead_diagram(c)
        panel(c, "12 subproblemas en el espacio de objetivos",
              "Cada línea: dirección de un peso λʲ desde z*   ·   "
              r"$g(x|\lambda,z^*)=\mathrm{max}_k\,\lambda_k\,|f_k(x)-z^*_k|$")
        plot_moead(moead_axes(c, (735, 175, 495, 380)), mc)
    movie.still(overview, 6500)

    def neighborhood(c):
        draw_moead_diagram(c, active={"init", "pop"})
        names = ", ".join(f"λ{sup_num(j + 1)}" for j in sorted(hood))
        panel(c, f"Subproblema i = {i + 1} y su vecindad", f"B({i + 1}) = {{{names}}}")
        ax = moead_axes(c, (735, 175, 495, 380))
        plot_moead(ax, mc, highlight=hood, rays_alpha=0.35)
        for j in hood:
            ax.text(pop[j, 0] + 0.006, pop[j, 1] + 0.012, f"x{sup_num(j + 1)}", fontsize=10, color=INK, zorder=7)
    movie.still(neighborhood, 6000)

    def mating(c, t):
        draw_moead_diagram(c, active={"sel", "var"})
        a, b = mc["parents"]
        panel(c, "Elegir padres en la vecindad", f"Padres: x{sup_num(a + 1)} y x{sup_num(b + 1)}  →  hijo y")
        ax = moead_axes(c, (735, 175, 495, 380))
        plot_moead(ax, mc, highlight=hood, rays_alpha=0.35)
        for j in (a, b):
            ax.scatter(pop[j, 0], pop[j, 1], s=380, facecolor="none", edgecolor=INK, lw=1.6, zorder=7)
        if t > 0.5:
            mid = (pop[a] + pop[b]) / 2
            ax.annotate("", xy=mid, xytext=pop[a], arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0), zorder=7)
            ax.annotate("", xy=mid, xytext=pop[b], arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0), zorder=7)
            ax.text(mid[0] + 0.004, mid[1] + 0.02, "y = ?", fontsize=10, color=INK, zorder=7)
    movie.tween(mating, 8, 5000)

    def evaluate(c, t):
        draw_moead_diagram(c, active={"eval", "ideal"})
        panel(c, "Evaluar el hijo y", f"{t * 10:.0f} / 10 épocas con 15 000 imágenes".replace(" 000", " 000"))
        draw_budget(c, (700, 520, 520, 26), [10 * t], 10, [ORANGE], frac=0.375, xticks=())
        ax = moead_axes(c, (735, 175, 495, 300))
        plot_moead(ax, mc, highlight=hood, rays_alpha=0.35)
        if t >= 1:
            dots(ax, [mc["child"][0]], [mc["child"][1]], ORANGE, marker="D", size=80)
            ax.text(mc["child"][0] - 0.006, mc["child"][1] - 0.035, "y", fontsize=11, color=INK, zorder=7,
                    fontweight="bold")
    movie.tween(evaluate, 10, 4500)

    y_child = mc["child"]

    def replacement(c, step):
        js = sorted(hood)
        j = js[min(step, 2)]                   # neighbor compared in this frame
        draw_moead_diagram(c, active={"repl"})
        ax = moead_axes(c, (735, 175, 495, 380))
        replaced = [k for k in js[:step + 1] if tcheby(y_child, lam[k], z) < tcheby(pop[k], lam[k], z)]
        cur = pop.copy()
        if step >= 3:
            for k in js:
                if tcheby(y_child, lam[k], z) < tcheby(pop[k], lam[k], z):
                    cur[k] = y_child
        plot_moead(ax, mc, pop=cur, highlight=hood if step < 3 else (), rays_alpha=0.35)
        dots(ax, [y_child[0]], [y_child[1]], ORANGE, marker="D", size=80)
        if step < 3:
            g = tcheby(pop[j], lam[j], z)
            corner = z + g / np.maximum(lam[j], 1e-9)
            win = tcheby(y_child, lam[j], z) < g
            ax.add_patch(Rectangle(z, corner[0] - z[0], corner[1] - z[1], fc=AQUA if win else RED, alpha=0.10,
                                   ec=AQUA if win else RED, lw=1.4, zorder=1))
            ax.scatter(pop[j, 0], pop[j, 1], s=380, facecolor="none", edgecolor=INK, lw=1.6, zorder=7)
            verdict = "y mejora  →  reemplaza" if win else "y no mejora  →  se queda"
            sub = f"Vecino x{sup_num(j + 1)}: {verdict}   ·   rectángulo = zona que mejora a x{sup_num(j + 1)}"
        else:
            names = " y ".join(f"x{sup_num(k + 1)}" for k in replaced)
            sub = f"y reemplazó a {len(replaced)} de los 3 vecinos ({names}; × = solución anterior)"
        for k in replaced:
            ax.scatter(pop[k, 0], pop[k, 1], s=60, marker="X", color=MUTED, zorder=8)
        panel(c, "Reemplazo con Tchebycheff", sub)
    for step, ms in enumerate([3800, 3800, 3800, 4500]):
        movie.still(lambda c, s=step: replacement(c, s), ms)

    states = moead_generation(mc)

    def rest(c, t):
        k = int(round(t * len(states)))       # children of this generation already processed (besides i)
        st = states[k - 1] if k else None
        draw_moead_diagram(c, active={"loop", "sel", "var", "eval", "ideal", "repl"})
        cur = mc["pop"] if st is None else st["pop"]
        distinct = len(np.unique(np.round(cur, 6), axis=0))   # different solutions held by the 12 subproblems
        panel(c, "Una generación completa", f"Hijos evaluados: {k + 1} / 12   ·   soluciones distintas: "
                                            f"{distinct} de 12")
        ax = moead_axes(c, (735, 175, 495, 380))
        if st is None:
            plot_moead(ax, mc, rays_alpha=0.35)
        else:
            plot_moead(ax, mc, pop=st["pop"], z=st["z"], highlight=[st["k"]], rays_alpha=0.35)
            for s in states[:k]:
                ax.scatter(s["child"][0], s["child"][1], s=26, marker="D", color=ORANGE, alpha=0.45, lw=0, zorder=3)
    movie.tween(rest, 11, 4500, step_ms=380)
    movie.save()


BUILDERS = {"original": build_original, "B": build_b, "C": build_c, "D": build_d, "moead": build_moead}

if __name__ == "__main__":
    args = sys.argv[1:]
    preview = None
    if "--preview" in args:
        k = args.index("--preview")
        preview = Path(args[k + 1])
        preview.mkdir(parents=True, exist_ok=True)
        args = args[:k] + args[k + 2:]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in args or list(BUILDERS):
        BUILDERS[name](preview)
