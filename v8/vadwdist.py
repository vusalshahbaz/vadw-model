"""
Distribution of the VADW scores by dataset and class. Prints a table and saves a histogram.

For each dataset, score and class the table gives n, mean, std, min, the
quartiles, max, the value at the chosen percentile (--pl) and the share of
texts whose score is at or above --pl. One figure is saved per dataset and
score, as figures/vadw-distributions/{data}.{param}.{class}.png, where class
is 0, 1, both, or all for a 3-class dataset. Each figure has one histogram per class and a dashed line
at each class's --pl percentile.

Classes: 0 is the negative class (ham, normal, nothate, real, true) and
1 the positive class (spam, abusive, hate, fake, false). In Muñoz class 1 is
smishing only: rows whose original label is spam are left out. munoz-original
keeps the three original classes: 0 ham, 1 spam, 2 smishing.

Usage (from src/, venv active):
    python v8/vadwdist.py
    python v8/vadwdist.py --param V,A --data munoz,spam
    python v8/vadwdist.py --data liar --pl 0.9
    python v8/vadwdist.py --data liar,liar-claude   # liar-claude = hand-annotated VADW
    python v8/vadwdist.py --data munoz-original   # 3 classes: ham, spam, smishing
    python v8/vadwdist.py --data spam --class 1
    python v8/vadwdist.py --data all --no-plot
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SCORE_DIRS = {
    "bert": HERE / "outputs",
    "bert2": HERE / "outputs2",
    "bert-large": HERE / "outputs3",
    "xlmroberta": HERE / "outputs4",
}
PARAMS = ("V", "A", "D", "W")
PARAM_NAMES = {"V": "valence", "A": "arousal", "D": "dominance", "W": "warmth"}
DATASETS = ("spam", "davidson", "munoz", "munoz-original", "hatexplain", "dynahate", "isot", "liar", "liar-claude",
            "spam-claude", "munoz-claude", "munoz-original-claude", "davidson-claude", "hatexplain-claude")
# VADW annotated by Claude (independent of -m): dataset -> file. liar-claude is the whole set,
# the others are the 1,000-text samples from dataset-creation/claude-sonnet5.5-extra
MANUAL_SCORES = {
    "liar-claude": HERE / "outputs4" / "liar-claude_vadw.txt",
    "spam-claude": HERE / "outputs4" / "spam-claude_vadw.csv",
    "munoz-claude": HERE / "outputs4" / "munoz-claude_vadw.csv",
    "munoz-original-claude": HERE / "outputs4" / "munoz-original-claude_vadw.csv",
    "davidson-claude": HERE / "outputs4" / "davidson-claude_vadw.csv",
    "hatexplain-claude": HERE / "outputs4" / "hatexplain-claude_vadw.csv",
}


def score_path(name: str, model: str) -> Path:
    return MANUAL_SCORES.get(name, SCORE_DIRS[model] / f"{name}_vadw.csv")
# class 1 of these datasets keeps only this original label; the other positives are dropped
POSITIVE_ONLY = {"munoz": "smishing", "munoz-claude": "smishing"}
# datasets with more than the two classes 0 and 1
DATASET_CLASSES = {"munoz-original": (0, 1, 2), "munoz-original-claude": (0, 1, 2)}
CLASS_COLORS = {0: "#2a78b5", 1: "#d0542c", 2: "#3a9a5b"}
OUT_DIR = HERE.parents[2] / "figures" / "vadw-distributions"


def parse_list(value: str, known: tuple[str, ...], what: str, upper: bool = False) -> list[str]:
    if value.strip().lower() == "all":
        return list(known)
    names = []
    for part in value.split(","):
        name = part.strip()
        name = name.upper() if upper else name.lower()
        if not name or name in names:
            continue
        if name not in known:
            raise SystemExit(f"unknown {what} {name!r}. Choose from: {', '.join(known)}, all")
        names.append(name)
    if not names:
        raise SystemExit(f"pass at least one {what}")
    return names


def dataset_classes(name: str) -> tuple[int, ...]:
    return DATASET_CLASSES.get(name, (0, 1))


def parse_classes(value: str) -> list[int] | None:
    """Chosen classes, or None for every class of each dataset."""
    if value.strip().lower() in ("all", "both"):
        return None
    classes = []
    for part in value.split(","):
        part = part.strip()
        if part not in ("0", "1", "2"):
            raise SystemExit(f"--class takes 0, 1, 2 or both/all, got {part!r}")
        if int(part) not in classes:
            classes.append(int(part))
    return classes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--param", default="all", help="comma-separated: V,A,D,W (default all)")
    parser.add_argument("--data", default="all", help=f"comma-separated: {','.join(DATASETS)} (default all)")
    parser.add_argument("--percentile", "--pl", dest="pl", type=float, default=0.5,
                        help="percentile as a fraction 0-1 (default 0.5, the median)")
    parser.add_argument("--class", dest="cls", default="both", help="0, 1, 2 (munoz-original only) or both/all (default: every class)")
    parser.add_argument("-m", "--model", choices=tuple(SCORE_DIRS), default="xlmroberta")
    parser.add_argument("--bins", type=int, default=40)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR,
                        help=f"folder for the figures (default {OUT_DIR})")
    parser.add_argument("--no-plot", action="store_true", help="print the table only")
    args = parser.parse_args()
    if not 0.0 <= args.pl <= 1.0:
        raise SystemExit(f"--pl must be between 0 and 1, got {args.pl}")
    args.params = parse_list(args.param, PARAMS, "param", upper=True)
    args.datasets = parse_list(args.data, DATASETS, "dataset")
    chosen = parse_classes(args.cls)
    args.classes = {}
    for name in args.datasets:
        known = dataset_classes(name)
        args.classes[name] = list(known) if chosen is None else chosen
        unknown = [label for label in args.classes[name] if label not in known]
        if unknown:
            raise SystemExit(f"{name} has no class {unknown[0]}")
    return args


def load(name: str, model: str) -> tuple[pd.DataFrame, dict[int, str]]:
    path = score_path(name, model)
    if not path.exists():
        raise SystemExit(f"VADW CSV not found: {path}")
    frame = pd.read_csv(path, dtype={"label_name": str, "orig_label": str})
    missing = [col for col in ("label", *PARAMS) if col not in frame.columns]
    if missing:
        raise SystemExit(f"{path.name}: missing columns {', '.join(missing)}")
    frame["label"] = pd.to_numeric(frame["label"], errors="raise").astype(int)
    if name in POSITIVE_ONLY:
        # keep only one original label in class 1, e.g. smishing in Muñoz
        keep = POSITIVE_ONLY[name]
        orig = frame["orig_label"].astype(str).str.strip().str.lower()
        frame = frame.loc[(frame["label"] == 0) | (orig == keep)].copy()
        frame["label_name"] = np.where(frame["label"] == 1, keep, frame["label_name"])
    names = {label: str(label) for label in dataset_classes(name)}
    if "label_name" in frame.columns:
        for label in names:
            mode = frame.loc[frame["label"] == label, "label_name"].astype(str).mode()
            if len(mode):
                names[label] = str(mode.iloc[0])
    return frame, names


def num(value: float) -> str:
    return f"{value:.3f}".replace(".", ",")


def summarize(values: np.ndarray, pl: float) -> dict[str, str]:
    if len(values) == 0:
        return {"n": "0"}
    q1, med, q3, qp = np.quantile(values, [0.25, 0.5, 0.75, pl])
    return {
        "n": str(len(values)),
        "mean": num(values.mean()),
        "std": num(values.std(ddof=1)) if len(values) > 1 else "-",
        "min": num(values.min()),
        "q25": num(q1),
        "median": num(med),
        "q75": num(q3),
        "max": num(values.max()),
        f"p{pl:g}": num(qp),
        f">={pl:g}": f"{(values >= pl).mean() * 100:.1f}%".replace(".", ","),
    }


def print_table(args, frames) -> None:
    rows = []
    for name in args.datasets:
        frame, names = frames[name]
        for param in args.params:
            for label in args.classes[name]:
                values = frame.loc[frame["label"] == label, param].dropna().to_numpy(dtype=np.float64)
                row = {"data": name, "param": param, "class": f"{label} {names[label]}"}
                row.update(summarize(values, args.pl))
                rows.append(row)
    table = pd.DataFrame(rows).fillna("-")
    print(f"VADW distribution  ·  {args.model}  ·  percentile {args.pl:g}")
    print()
    previous = None
    lines = table.to_string(index=False).splitlines()
    print(lines[0])
    for line, (_, row) in zip(lines[1:], table.iterrows()):
        key = (row["data"], row["param"])
        if previous is not None and key[0] != previous[0]:
            print()
        previous = key
        print(line)


def plot(args, frames) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 16,
        "axes.labelsize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 12,
    })
    edges = np.linspace(0.0, 1.0, args.bins + 1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for name in args.datasets:
        frame, names = frames[name]
        classes = args.classes[name]
        if classes == list(dataset_classes(name)):
            class_part = "both" if len(classes) == 2 else "all"
        else:
            class_part = "".join(map(str, classes))
        scores = frame[list(args.params)].to_numpy(dtype=np.float64)
        scores = scores[~np.isnan(scores)]
        # discrete 0.05-step scores (hand annotation): one bar per grid value, centred on it
        on_grid = np.allclose(np.round(scores * 20), scores * 20)
        bins = np.arange(-0.025, 1.026, 0.05) if on_grid else edges
        for param in args.params:
            fig, ax = plt.subplots(figsize=(6, 4.2))
            for label in classes:
                values = frame.loc[frame["label"] == label, param].dropna().to_numpy(dtype=np.float64)
                if len(values) == 0:
                    continue
                color = CLASS_COLORS[label]
                ax.hist(values, bins=bins, density=False, alpha=0.45, color=color,
                        label=names[label])
                ax.axvline(np.quantile(values, args.pl), color=color, linestyle="--", linewidth=1.2)
            ax.set_xlim(0, 1)
            ticks = [0, 0.2, 0.4, 0.5, 0.6, 0.8, 1]
            ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
            ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
            ax.grid(axis="y", alpha=0.3)
            ax.set_title(f"{param} ({PARAM_NAMES[param]})")
            ax.set_xlabel("score")
            ax.set_ylabel("count")
            ax.legend(loc="upper right", frameon=False)
            fig.tight_layout()
            dest = args.out_dir / f"{name}.{param}.{class_part}.png"
            fig.savefig(dest, dpi=150)
            plt.close(fig)
            saved.append(dest)
    return saved


def main() -> None:
    args = parse_args()
    frames = {name: load(name, args.model) for name in args.datasets}
    print_table(args, frames)
    if not args.no_plot:
        saved = plot(args, frames)
        print()
        print(f"figures: {len(saved)} saved to {args.out_dir}")
        for dest in saved:
            print(f"  {dest.name}")


if __name__ == "__main__":
    main()
