# Confidence-score distributions of correct vs incorrect predictions for every (correct set, failure set) pair of the
# ID and shifted (DS) test sets: histogram + Gaussian KDE, dashed line = mean, AUROC of separating the two groups.
# Writes results/figures/{csf}_kde_{shift}_grid.png.
# Usage: python scripts/analysis/plot_csf_kde.py [--csfs MSR RMD] [--shift modality_clin] [--model dermlip_vitb16] [--tag frozen]
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from dermsc.eval import auroc_blocks

OK_C, ERR_C, INK, INK_2, GRID = "#008300", "#e34948", "#0b0b0b", "#52514e", "#dededa"
PANELS = [("shift", "shift"), ("id", "shift"), ("shift", "id"), ("id", "id")]  # (set of correct, set of incorrect)
NAMES = {"id": "ID", "shift": "DS"}
UPPER = {"MSR": 1.0}  # bounded scores: the KDE is reflected at the upper bound
FONT = {"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman"], "mathtext.fontset": "stix",
        "axes.unicode_minus": True}


def density(v: np.ndarray, grid: np.ndarray, upper: float | None) -> np.ndarray:
    k = gaussian_kde(v)
    return k(grid) + (0 if upper is None else k(2 * upper - grid))


def panel(ax: plt.Axes, csf: str, ok: np.ndarray, err: np.ndarray, names: tuple[str, str], auroc: float,
          lim: tuple[float, float]) -> None:
    grid, bins, peak = np.linspace(*lim, 400), np.linspace(*lim, 31), 0.0
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for v, c in ((ok, OK_C), (err, ERR_C)):
        h, _ = np.histogram(v, bins)
        h = h / (len(v) * np.diff(bins))
        ax.stairs(h, bins, fill=True, color=c, alpha=0.25, lw=0)
        ax.plot(grid, density(v, grid, UPPER.get(csf)), color=c, lw=2.2)
        peak = max(peak, h.max())
    ax.set_xlim(lim)
    ax.set_ylim(0, 1.3 * peak)  # headroom for the labels
    left_first = ok.mean() < err.mean()
    for v, c, name, left in ((ok, OK_C, f"correct {names[0]}", left_first), (err, ERR_C, f"incorrect {names[1]}", not left_first)):
        ax.axvline(v.mean(), color=c, lw=1.8, ls=(0, (4, 2)))
        num = f"{v.mean():.3f}" if csf in UPPER else f"{v.mean():.2f}".replace("-", "\u2212")
        ax.annotate(f"{name}\n{num}", (v.mean(), 0.97), xycoords=("data", "axes fraction"), xytext=(-5 if left else 5, 0),
                    textcoords="offset points", ha="right" if left else "left", va="top", color=c, fontsize=15, linespacing=1.05)
    ax.text(0.015, 0.97, f"AUROC = {auroc:.3f}", transform=ax.transAxes, va="top", fontsize=15, color=INK)
    ax.set_title(f"correct {names[0]} vs incorrect {names[1]}", fontsize=18, color=INK, pad=10)
    ax.set_xlabel(csf, fontsize=17, color=INK)
    ax.set_ylabel("Density", fontsize=17, color=INK)
    ax.tick_params(colors=INK_2, labelsize=17)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)


@plt.rc_context(FONT)
def figure(d: pd.DataFrame, csf: str, path: Path) -> None:
    s, ok, sh = d[csf].to_numpy(), d["correct"].to_numpy(bool), (d["set"] == "test_shift").to_numpy()
    blocks, sets = auroc_blocks(s, ok, sh), {"id": ~sh, "shift": sh}
    lim = (np.floor(10 * s.min()) / 10, UPPER[csf]) if csf in UPPER else tuple(np.percentile(s, [0.5, 99.5]))
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.8))
    for ax, letter, (a, b) in zip(axes.flat, "abcd", PANELS):
        panel(ax, csf, s[sets[a] & ok], s[sets[b] & ~ok], (NAMES[a], NAMES[b]), blocks[(a, b)][1], lim)
        ax.text(-0.15, 1.1, f"{letter}.", transform=ax.transAxes, va="top", fontsize=20, fontweight="bold", color=INK)
        print(f"{csf} {letter}: correct {NAMES[a]} mean {s[sets[a] & ok].mean():.3f}, incorrect {NAMES[b]} mean "
              f"{s[sets[b] & ~ok].mean():.3f}, AUROC {blocks[(a, b)][1]:.3f}")
    fig.tight_layout(h_pad=2.5, w_pad=2.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    print(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csfs", nargs="+", default=["MSR", "RMD"])
    ap.add_argument("--shift", default="modality_clin")
    ap.add_argument("--model", default="dermlip_vitb16")
    ap.add_argument("--tag", default="frozen")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--space", default="raw_balanced")
    ap.add_argument("--sc-root", type=Path, default=Path("outputs/sc"))
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    a = ap.parse_args()
    run = a.sc_root / a.shift / a.model / f"seed{a.seed}" / a.tag / a.space
    d = pd.concat([pd.read_csv(run / f"scores_{n}.csv") for n in ("test_id", "test_shift")], ignore_index=True)
    for csf in a.csfs:
        figure(d, csf, a.out / f"{csf.lower().replace('++', 'pp')}_kde_{a.shift}_grid.png")


if __name__ == "__main__":
    main()
