"""
All four VADW axes of a dataset in one figure.

The figure has one row per axis (V, A, D, W) on a shared 0-1 scale. Inside a
row every class has its own line, and the shape on the line shows where the
texts of that class lie: the higher the shape, the more texts have that score.
Every shape has the same area, so classes of different size can be compared;
heights are comparable inside a row, not between rows. The vertical mark with a
number is the --pl percentile of the class (0.5 = median).

Classes are the same as in vadwdist.py (in Muñoz class 1 is smishing only).
With --orig the original labels are used, up to 4 classes, for example
true / mostly-true / false / pants-fire in LIAR.

With --overlay the classes share one line per axis: the shapes are translucent
and lie on top of each other, so the overlap is visible. Each class has its own
color and line style, and its percentile is marked in the same color and style.

Figures are saved as figures/vadw-axes/{data}.png. --orig adds ".orig" and
--overlay adds ".overlay" to the name, e.g. liar.orig.overlay.png.

Usage (from src/, venv active):
    python v8/vadwaxes.py --data spam
    python v8/vadwaxes.py --data munoz-original          # 3 classes
    python v8/vadwaxes.py --data liar --orig             # 4 classes
    python v8/vadwaxes.py --data spam --overlay          # classes on one line
    python v8/vadwaxes.py --data spam,isot --pl 0.9
    python v8/vadwaxes.py                                # every dataset
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from vadwdist import (
    CLASS_COLORS, DATASETS, MANUAL_SCORES, PARAM_NAMES, PARAMS, SCORE_DIRS, load, parse_list, score_path,
)

OUT_DIR = Path(__file__).resolve().parents[3] / "figures" / "vadw-axes"
COLORS = [CLASS_COLORS[0], CLASS_COLORS[1], CLASS_COLORS[2], "#8a4fbf"]
STYLES = ["-", (0, (5, 1.6)), (0, (6, 1.5, 1.2, 1.5)), (0, (1.3, 1.1))]  # --overlay: not by color alone
MAX_CLASSES = len(COLORS)
# Muñoz with 3 classes: smishing keeps the red it has in the 2-class figure, spam is orange
MUNOZ_COLORS = {"ham": CLASS_COLORS[0], "spam": "#f2a12e", "smishing": CLASS_COLORS[1]}
# order of the original labels, from the negative to the positive class
ORIG_ORDER = {
    "davidson": ("neither", "offensive", "hate"),
    "munoz": ("ham", "spam", "smishing"),
    "munoz-original": ("ham", "spam", "smishing"),
    "hatexplain": ("normal", "offensive", "hatespeech"),
    "munoz-claude": ("ham", "spam", "smishing"),
    "munoz-original-claude": ("ham", "spam", "smishing"),
    "davidson-claude": ("neither", "offensive", "hate"),
    "hatexplain-claude": ("normal", "offensive", "hatespeech"),
    "liar": ("true", "mostly-true", "false", "pants-fire"),
    "liar-claude": ("true", "mostly-true", "false", "pants-fire"),
}
GRID = 400  # points along the 0-1 scale
SMOOTH = 0.012  # width of the smoothing, in score units
SMOOTH_STEPS = 0.025  # the same for Claude's scores, which are mostly in 0.05 steps
INK, RULE = "#222222", "#c8c8c8"
FONT, FONT_BIG = 27, 30  # print sizes: numbers and ticks / axis and class names
LEVEL = 0.32  # --overlay: height of one percentile label, the tallest shape is 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--data", default="all", help=f"comma-separated: {','.join(DATASETS)} (default all)")
    parser.add_argument("--percentile", "--pl", dest="pl", type=float, default=0.5,
                        help="percentile as a fraction 0-1 (default 0.5, the median)")
    parser.add_argument("--orig", action="store_true", help="use the original labels (up to 4 classes)")
    parser.add_argument("--overlay", action="store_true", help="draw the classes of an axis on one line")
    parser.add_argument("-m", "--model", choices=tuple(SCORE_DIRS), default="xlmroberta")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help=f"folder for the figures (default {OUT_DIR})")
    args = parser.parse_args()
    if not 0.0 <= args.pl <= 1.0:
        raise SystemExit(f"--pl must be between 0 and 1, got {args.pl}")
    args.datasets = parse_list(args.data, DATASETS, "dataset")
    return args


def load_classes(name: str, args: argparse.Namespace) -> list[tuple[str, pd.DataFrame]]:
    """(class name, V/A/D/W scores) for every class, in display order."""
    if not args.orig:
        frame, names = load(name, args.model)
        groups = [(names[label], frame.loc[frame["label"] == label]) for label in names]
    else:
        path = score_path(name, args.model)
        if not path.exists():
            raise SystemExit(f"VADW CSV not found: {path}")
        frame = pd.read_csv(path, dtype={"label_name": str, "orig_label": str})
        orig = frame["orig_label"].str.strip().str.lower()
        # datasets without a fixed order: negative class first
        order = ORIG_ORDER.get(name) or tuple(orig.groupby(orig).apply(
            lambda part: frame.loc[part.index, "label"].mean()).sort_values().index)
        unknown = sorted(set(orig.dropna()) - set(order))
        if unknown:
            raise SystemExit(f"{name}: unexpected original labels {', '.join(unknown)}")
        groups = [(label, frame.loc[orig == label]) for label in order]
    groups = [(label, part[list(PARAMS)]) for label, part in groups if len(part)]
    if not groups:
        raise SystemExit(f"{name}: no rows")
    if len(groups) > MAX_CLASSES:
        raise SystemExit(f"{name}: {len(groups)} classes, at most {MAX_CLASSES} are supported")
    return groups


def density(values: np.ndarray, smooth: float) -> np.ndarray:
    """Smoothed histogram on the 0-1 scale, area 1. Nothing leaks past 0 or 1."""
    counts, _ = np.histogram(values, bins=GRID, range=(0.0, 1.0), density=True)
    return gaussian_filter1d(counts, smooth * GRID, mode="reflect")


def class_color(names: list[str], i: int) -> str:
    return MUNOZ_COLORS[names[i]] if set(names) == set(MUNOZ_COLORS) else COLORS[i]


def draw_separate(ax, centers, values, shapes, names, pl: float) -> None:
    """One line per class, the first class on top."""
    n = len(names)
    for i, (v, shape) in enumerate(zip(values, shapes)):
        base = n - 1 - i  # first class on top
        color = class_color(names, i)
        height = shape * 0.58
        ax.axhline(base, color=RULE, linewidth=0.8, zorder=1)
        ax.fill_between(centers, base, base + height, color=color, alpha=0.4, linewidth=0, zorder=2)
        inside = (centers >= v.min()) & (centers <= v.max())  # outline from min to max
        ax.plot(centers[inside], base + height[inside], color=color, linewidth=2.2, zorder=3)
        q = float(np.quantile(v, pl))
        ax.plot([q, q], [base, base + 0.9], color=INK, linewidth=2.4, zorder=4)
        right = q < 0.85
        ax.annotate(f"{q:.2f}", (q, base + 0.92), xytext=(6 if right else -6, 0), textcoords="offset points",
                    ha="left" if right else "right", va="top", fontsize=FONT, color=INK, zorder=5)
    ax.set_yticks([n - 1 - i + 0.3 for i in range(n)], names, fontsize=FONT_BIG, color=INK)
    ax.set_ylim(-0.06, n)


def draw_overlay(ax, centers, values, shapes, names, pl: float) -> None:
    """All classes on one line. Percentile values are stacked above the shapes, one level per class."""
    n = len(names)
    level = LEVEL
    marks = [float(np.quantile(v, pl)) for v in values]
    # lowest percentile on the highest level, so a label never crosses the line of another class
    rank = {i: place for place, i in enumerate(sorted(range(n), key=lambda i: marks[i]))}
    ax.axhline(0, color=RULE, linewidth=0.8, zorder=1)
    for i, (v, shape) in enumerate(zip(values, shapes)):
        color, style = class_color(names, i), STYLES[i]
        ax.fill_between(centers, 0, shape, color=color, alpha=0.28, linewidth=0, zorder=2)
        # outline from min to max, and wherever smoothing leaves a visible fill
        inside = ((centers >= v.min()) & (centers <= v.max())) | (shape > 0.004)
        ax.plot(centers[inside], shape[inside], color=color, linestyle=style, linewidth=2.6, zorder=3)
        q = marks[i]
        y = 1.08 + level * (n - 1 - rank[i]) + level / 2
        ax.plot([q, q], [0, y], color=color, linestyle=style, linewidth=2.2, zorder=4)
        ax.plot([q], [y], marker="o", markersize=9, color=color, markeredgecolor="white", zorder=5)
        right = q < 0.85
        ax.annotate(f"{q:.2f}", (q, y), xytext=(9 if right else -9, 0), textcoords="offset points",
                    ha="left" if right else "right", va="center", fontsize=FONT, color=INK, zorder=6,
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 0.4})
    ax.set_yticks([])
    ax.set_ylim(-0.03, 1.1 + level * n)


def plot(name: str, groups: list[tuple[str, pd.DataFrame]], args: argparse.Namespace) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    smooth = SMOOTH_STEPS if name in MANUAL_SCORES else SMOOTH
    centers = (np.arange(GRID) + 0.5) / GRID
    n = len(groups)

    row = 0.75 + (1.35 * (1.13 + LEVEL * n) if args.overlay else 1.08 * n)
    fig, axes = plt.subplots(len(PARAMS), 1, sharex=True, figsize=(9, (1.6 if args.overlay and n > 3 else 1.1) + len(PARAMS) * row))
    for ax, param in zip(axes, PARAMS):
        values = [part[param].dropna().to_numpy(dtype=np.float64) for _, part in groups]
        shapes = [density(v, smooth) for v in values]
        top = max(shape.max() for shape in shapes)
        draw = draw_overlay if args.overlay else draw_separate
        draw(ax, centers, values, [shape / top for shape in shapes], [label for label, _ in groups], args.pl)
        ax.set_xlim(0, 1)
        ax.tick_params(axis="both", length=0)
        ax.grid(axis="x", color="#ececec", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"{param}  ({PARAM_NAMES[param]})", loc="left", fontsize=FONT_BIG, fontweight="bold", color=INK, pad=6)
    ticks = np.round(np.linspace(0, 1, 6), 1)
    axes[-1].set_xticks(ticks, [f"{t:g}" for t in ticks], fontsize=FONT, color=INK)

    header = 0.0
    if args.overlay:  # class names, centered; in the other mode they stand at the lines
        from matplotlib.patches import Patch

        header = 1.2 if n > 3 else 0.7  # four names take two lines
        names = [label for label, _ in groups]
        handles = [Patch(facecolor=class_color(names, i) + "47", edgecolor=class_color(names, i), linestyle=STYLES[i], linewidth=2.4,
                         label=label) for i, (label, _) in enumerate(groups)]
        size = FONT_BIG
        while True:  # long names: shrink until the line fits the figure
            legend = fig.legend(handles=handles, loc="upper center", ncols=n if n < 4 else 2, frameon=False,
                                bbox_to_anchor=(0.5, 1 - 0.12 / fig.get_figheight()), fontsize=size, labelcolor=INK,
                                handlelength=1.4, handletextpad=0.4, borderaxespad=0, columnspacing=1.2,
                                labelspacing=0.25)
            if legend.get_window_extent(fig.canvas.get_renderer()).width <= fig.bbox.width * 0.98 or size <= 18:
                break
            legend.remove()
            size -= 1
    fig.tight_layout(rect=(0, 0, 1, 1 - header / fig.get_figheight()), h_pad=1.0)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dest = args.out_dir / f"{name}{'.orig' if args.orig else ''}{'.overlay' if args.overlay else ''}.png"
    fig.savefig(dest, dpi=200, facecolor="white")
    plt.close(fig)
    return dest


def main() -> None:
    args = parse_args()
    for name in args.datasets:
        groups = load_classes(name, args)
        print(f"{name}  ·  percentile {args.pl:g}")
        for label, part in groups:
            marks = "  ".join(f"{p} {part[p].quantile(args.pl):.3f}" for p in PARAMS)
            print(f"  {label:<12} n={len(part):<6} {marks}")
        print(f"  saved {plot(name, groups, args)}\n")


if __name__ == "__main__":
    main()
