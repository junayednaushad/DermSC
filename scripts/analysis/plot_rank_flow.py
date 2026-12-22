# Rank-flow (bump) diagrams of the raw CSFs across shifted-set weights alpha (sc_modality_rank_table.py CSVs): one
# column per alpha with the CSFs ordered by mean rank (top = best), arrows following each CSF to the next alpha.
# Ties at 2 decimals are ordered by the unrounded mean rank; * = winner significantly better than each other CSF (Holm).
# One figure per shift x backbone group -> results/figures/rank_flow_{shift}[_{eval group}]_{group}.png/.pdf
# (--group easy / hard for newclass, from sc_modality_rank_table.py --group)
# Usage: python scripts/analysis/plot_rank_flow.py [--weights 0 25 50 75 100]
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MPath

from sc_latex_table import CSFS
from sc_significance import ALPHA

COLORS = dict(zip(CSFS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
INK, MUTED = "#0b0b0b", "#52514e"
SHIFTS = {"modality_derm": r"Derm $\to$ Clin", "modality_clin": r"Clin $\to$ Derm", "subclass": "Sub-class",
          "newclass": "New-class", "population_fitz": r"F17k $\to$ DCI", "population_dcon": r"DCI $\to$ F17k"}
GROUPS = {"frozen": "snowflake", "finetuned": "fire"}  # icon next to the title, as \faSnowflake / \faFire in the tables
ICON_COLORS = {"snowflake": (0.0, 0.7, 0.7), "fire": (0.9, 0.45, 0.0)}  # xcolor cyan!70!black, orange!90!black
BW, BH = 0.56, 0.68  # box width / height in data units (alpha step = 1, slot step = 1)


def orderings(csv_dir: Path, metric: str, weights: list[int], shift: str, group: str,
              eval_group: str | None = None) -> list[pd.DataFrame]:
    """Per alpha: CSFs sorted by mean rank with columns csf, rank, star."""
    out = []
    for w in weights:
        name = shift.split("_")[0] + (f"_{eval_group}" if eval_group else "")  # sc_modality_rank_table.py prefix
        d = pd.read_csv(csv_dir / f"{name}_{metric}_rank_frozen_ft_w{w}.csv")
        d = d[(d["shift"] == shift) & (d["group"] == group)]
        best = d["best"].iloc[0]
        r = pd.DataFrame({"csf": [best, *d["other"]], "rank": [d["rank_best"].iloc[0], *d["rank_other"]]})
        r["star"] = (r["csf"] == best) & bool((d["p_holm"] < ALPHA).all())
        out.append(r.sort_values("rank", ignore_index=True))
    return out


def flame(scale: float = 1.0, dy: float = 0.0) -> MPath:
    v = np.array([(0, -0.5), (-0.32, -0.5), (-0.42, -0.2), (-0.3, 0.05), (-0.25, 0.25), (0.0, 0.3), (0.05, 0.5),
                  (0.25, 0.3), (0.42, 0.1), (0.36, -0.12), (0.32, -0.38), (0.18, -0.5), (0, -0.5)])
    return MPath(v * scale + (0, dy), [MPath.MOVETO] + [MPath.CURVE4] * 12)


def draw_icon(ax: plt.Axes, kind: str) -> None:
    """Snowflake or flame centred at (0, 0) in a unit square."""
    color = ICON_COLORS[kind]
    if kind == "fire":
        ax.add_patch(PathPatch(flame(), fc=color, ec="none"))
        ax.add_patch(PathPatch(flame(0.45, -0.25), fc="white", ec="none"))
        return
    for a in np.deg2rad([90, 150, 210, 270, 330, 30]):
        d = np.array([np.cos(a), np.sin(a)])
        ax.plot([0, 0.48 * d[0]], [0, 0.48 * d[1]], color=color, lw=1.8, solid_capstyle="round")
        for side in (-1, 1):  # V-shaped branch on each arm
            b = a + side * np.deg2rad(40)
            ax.plot([0.28 * d[0], 0.28 * d[0] + 0.15 * np.cos(b)], [0.28 * d[1], 0.28 * d[1] + 0.15 * np.sin(b)],
                    color=color, lw=1.4, solid_capstyle="round")


def plot(cols: list[pd.DataFrame], weights: list[int], title: str, icon: str, out: Path) -> None:
    n = len(cols[0])
    fig, ax = plt.subplots(figsize=(1.55 * len(weights) + 0.6, 0.62 * n + 0.9))
    pos = [{c: i for i, c in enumerate(col["csf"])} for col in cols]
    for j in range(len(cols) - 1):  # arrows first, boxes on top
        for c, i in pos[j].items():
            k = pos[j + 1][c]
            ax.add_patch(FancyArrowPatch((j + BW / 2, i), (j + 1 - BW / 2, k), arrowstyle="-|>", mutation_scale=11,
                                         lw=1.8, color=COLORS[c], alpha=0.85, shrinkA=1, shrinkB=1, zorder=1))
    for j, col in enumerate(cols):
        for i, row in col.iterrows():
            ax.add_patch(FancyBboxPatch((j - BW / 2, i - BH / 2), BW, BH, boxstyle="round,pad=0,rounding_size=0.08",
                                        fc=COLORS[row.csf], alpha=0.28, ec="none", zorder=2))
            ax.add_patch(FancyBboxPatch((j - BW / 2, i - BH / 2), BW, BH, boxstyle="round,pad=0,rounding_size=0.08",
                                        fc="none", ec=COLORS[row.csf], lw=1.2, zorder=3))
            ax.text(j, i - 0.1, row.csf + ("*" if row.star else ""), ha="center", va="center", fontsize=10,
                    fontweight="bold", color=INK, zorder=4)
            ax.text(j, i + 0.2, f"{row['rank']:.2f}", ha="center", va="center", fontsize=7.5, color=MUTED, zorder=4)
    ax.set_xlim(-0.55, len(cols) - 0.45)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks(range(len(cols)), [rf"$\alpha_{{\mathrm{{DS}}}}$ = {w / 100:g}" + {0: " (ID only)", 100: " (DS only)"}.get(w, "")
                                     for w in weights])
    ax.set_yticks(range(n), [f"{i + 1}." for i in range(n)])
    ax.tick_params(length=0, labelsize=9, colors=INK)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    t = fig.text(0.5, 0.965, title, ha="center", va="center", fontsize=12, color=INK)
    fig.canvas.draw()
    bb = t.get_window_extent().transformed(fig.transFigure.inverted())
    h = 0.05  # icon height in figure fraction; width matched to keep it square
    w = h * fig.get_figheight() / fig.get_figwidth()
    iax = fig.add_axes((bb.x1 + 0.006, 0.965 - h / 2, w, h))
    iax.set_xlim(-0.5, 0.5), iax.set_ylim(-0.5, 0.5), iax.axis("off")
    draw_icon(iax, icon)
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="bal_augrc")
    ap.add_argument("--weights", nargs="+", type=int, default=[0, 25, 50, 75, 100])
    ap.add_argument("--shifts", nargs="+", default=["modality_derm", "modality_clin"])
    ap.add_argument("--backbones", nargs="+", default=list(GROUPS), choices=list(GROUPS))
    ap.add_argument("--group", default=None)  # shifted-set group (newclass easy / hard)
    ap.add_argument("--csv-dir", type=Path, default=Path("results/bootstrap"))
    a = ap.parse_args()
    for sh in a.shifts:
        for g in a.backbones:
            gname = GROUPS[g]
            cols = orderings(a.csv_dir, a.metric, a.weights, sh, g, a.group)
            out = Path(f"results/figures/rank_flow_{sh}{'_' + a.group if a.group else ''}_{g}.png")
            out.parent.mkdir(parents=True, exist_ok=True)
            plot(cols, a.weights, SHIFTS.get(sh, sh) + (f" ({a.group})" if a.group else ""), gname, out)
            print(out, *(" > ".join(col["csf"] + col["star"].map({True: "*", False: ""})) for col in cols), sep="\n  ")


if __name__ == "__main__":
    main()
