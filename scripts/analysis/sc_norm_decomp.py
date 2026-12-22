# Where does the raw -> ++ AUGRC reduction come from? With weights w (normalised) the trapezoidal AUGRC is exactly
#   AUGRC = E^2 / 2 + (1 - E) E (1 - U),   E = sum w (1 - correct) = 1 - weighted accuracy,  U = weighted AUROC_f,
# so per (run, seed, draw) the % reduction r = 100 (G_raw - G_++) / G_raw splits exactly into (Shapley, both orders)
#   prevention = 100 [ (f(E0,U0) - f(E1,U0)) + (f(E0,U1) - f(E1,U1)) ] / (2 G_raw)   (accuracy of the probe)
#   detection  = 100 [ (f(E0,U0) - f(E0,U1)) + (f(E1,U0) - f(E1,U1)) ] / (2 G_raw)   (ranking of the CSF)
# E is shared by every CSF of a space (one probe per space). U per draw follows from the stored bootstrap AUGRC and E.
# Pooling and tests: seed/draw mean per backbone, then mean over the frozen / finetuned backbones (two-sided two-way
# bootstrap, Holm over the CSFs per component). Per-draw E is cached in
# outputs/bootstrap/{shift}/{metric}_err.npz.
# Writes results/tables/norm_decomp_{metric}_{frozen,finetuned}.tex, results/figures/norm_decomp_{metric}.png and
# results/bootstrap/norm_decomp_{metric}.csv.
# Usage: python scripts/analysis/sc_norm_decomp.py [--metric bal_augrc]
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from bootstrap_sc import METRICS, SPACES, boot_values, draw_rows, group_masks, load_scores, shift_groups, unit_rows
from dermsc.eval import eval_weights
from sc_latex_table import CSFS, IND, MODELS, TABCOLSEP, columns
from sc_modality_rank_table import GROUPS
from sc_significance import ALPHA, hierarchical, holm, p_less
from sc_val_select_table import BLOCKS, SUPER

PARTS = {"prev": "#2a78d6", "det": "#eb6834"}  # categorical slots 1, 2 of the dataviz reference palette
SURFACE, INK, INK_2, GRID = "#ffffff", "#0b0b0b", "#52514e", "#dededa"
HEADS = {r"D $\to$ C": r"Derm $\rightarrow$ Clin", r"C $\to$ D": r"Clin $\rightarrow$ Derm",
         r"F $\to$ D": r"Fitz $\rightarrow$ DCI", r"D $\to$ F": r"DCI $\rightarrow$ Fitz"}  # figure column titles
# Times New Roman, falling back to Nimbus Roman (metric-compatible clone) where it is not installed
FONT = {"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman"], "mathtext.fontset": "stix",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": True}


def augrc_from(e, u):
    return e ** 2 / 2 + (1 - e) * e * (1 - u)


def errors(sc_root: Path, boot_root: Path, shift: str, model: str, tag: str, seeds, evals: list[str],
           metric: str) -> dict[str, np.ndarray]:
    """{"{space}|{ev}": (n_seeds, B)} weighted error rate per bootstrap draw (cached)."""
    path = boot_root / shift / f"{metric}_err.npz"
    cache = dict(np.load(path)) if path.exists() else {}
    z = dict(np.load(Path(f"results/bootstrap/{shift}_draws.npz")))
    key = lambda sp, s, ev: f"{model}|{tag}|{s}|{sp}|{ev}"
    for sp in SPACES:
        for s in seeds:
            if all(key(sp, s, ev) in cache for ev in evals):
                continue
            d = load_scores(sc_root, shift, model, tag, s, sp)
            if not np.array_equal(d["_img"].to_numpy(str), z["image_id"]):
                raise SystemExit(f"{shift}/{model}/{tag}/seed{s}/{sp}: image set differs from the draws")
            y, wrong, sh = d["label"].to_numpy(), ~d["correct"].to_numpy(bool), (d["set"] == "test_shift").to_numpy()
            rows, masks = unit_rows(d), group_masks(d, shift_groups(shift))
            out = {ev: np.empty(len(z["seeds"])) for ev in evals}
            for b in range(len(z["seeds"])):
                ix = draw_rows(z, rows, masks, b)
                for ev in evals:
                    w = eval_weights(y[ix[ev]], METRICS[metric], None if ev == "id" else sh[ix[ev]])
                    out[ev][b] = np.sum(w * wrong[ix[ev]]) / w.sum()
            cache |= {key(sp, s, ev): v for ev, v in out.items()}
            np.savez_compressed(path, **cache)
    return {f"{sp}|{ev}": np.stack([cache[key(sp, s, ev)] for s in seeds]) for sp in SPACES for ev in evals}


def decompose(g0, g1, e0, e1) -> dict[str, np.ndarray]:
    """% of the raw AUGRC; g* (n_seeds, B, n_csfs), e* (n_seeds, B)."""
    e0, e1 = e0[..., None], e1[..., None]
    u0, u1 = 1 - (g0 - e0 ** 2 / 2) / ((1 - e0) * e0), 1 - (g1 - e1 ** 2 / 2) / ((1 - e1) * e1)
    f = augrc_from
    return {"prev": 50 * (g0 - f(e1, u0) + f(e0, u1) - g1) / g0, "det": 50 * (g0 - f(e0, u1) + f(e1, u0) - g1) / g0,
            "total": 100 * (g0 - g1) / g0, "dauroc": 100 * (u1 - u0), "dbacc": 100 * (e0 - e1)[..., 0]}


def p_two(d: np.ndarray) -> float:
    return min(1.0, 2 * (1 + min(np.sum(d <= 0), np.sum(d >= 0))) / (1 + len(d)))


@plt.rc_context(FONT)
def figure(cells: dict, path: Path) -> None:
    heads = [h for *_, h in BLOCKS]
    fig, axes = plt.subplots(len(GROUPS), len(heads), figsize=(2.3 * len(heads) + 0.8, 3.4 * len(GROUPS) + 0.7),
                             sharey=True, facecolor=SURFACE)
    x, bw = np.arange(len(CSFS)), 0.72
    for r, g in enumerate(GROUPS):
        for c, h in enumerate(heads):
            ax, v = axes[r, c], cells[(h, g)]
            for sign in (1, -1):  # positive parts stack up, negative parts down
                base = np.zeros(len(CSFS))
                for part, colour in PARTS.items():
                    val = np.where(np.sign(v[part]) == sign, v[part], 0)
                    ax.bar(x, val, bw, bottom=base, color=colour, edgecolor=SURFACE, linewidth=1, zorder=2)
                    base += val
            ax.scatter(x, v["total"], s=20, color=INK, zorder=3, edgecolors=SURFACE, linewidths=1)
            top = np.maximum(np.clip(v["prev"], 0, None) + np.clip(v["det"], 0, None), v["total"])
            for i in np.flatnonzero(v["reduced"]):
                ax.text(x[i], top[i] + 0.1, "*", ha="center", va="bottom", fontsize=18, color=INK, zorder=4)
            ax.axhline(0, color=INK_2, lw=0.8, zorder=1)
            ax.set_xticks(x, CSFS, rotation=90, fontsize=16, color=INK_2)
            ax.tick_params(colors=INK_2, labelsize=16, length=2)
            ax.yaxis.set_major_locator(MultipleLocator(2))
            ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
            ax.set_axisbelow(True)
            ax.set_facecolor(SURFACE)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(GRID)
            if r == 0:
                ax.set_title(HEADS.get(h, h), fontsize=19, color=INK)
            if c == 0:
                ax.set_ylabel("% reduction in AUGRC", fontsize=16, color=INK_2)
                ax.text(-0.5, 0.5, g.capitalize(), transform=ax.transAxes, ha="center", va="center", rotation=90,
                        fontsize=20, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=PARTS["prev"], label="prevention (weighted Balanced Accuracy)"),
               plt.Rectangle((0, 0), 1, 1, color=PARTS["det"], label="detection (weighted AUROC)"),
               plt.Line2D([], [], marker="o", ls="", color=INK, markersize=4, label="total"),
               plt.Line2D([], [], marker="$*$", ls="", color=INK, markersize=7, label="significant reduction")]
    fig.legend(handles=handles, loc="lower center", ncols=4, frameon=False, fontsize=18, labelcolor=INK_2)
    peak = max(np.maximum(np.clip(v["prev"], 0, None) + np.clip(v["det"], 0, None), v["total"]).max() for v in cells.values())
    axes[0, 0].set_ylim(top=peak + 1.2)  # room for the * above the tallest bar (shared y)
    fig.tight_layout(rect=(0.03, 0.06, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    fig.savefig(path.with_suffix(".pdf"), facecolor=SURFACE)
    print(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="bal_augrc")
    ap.add_argument("--sc-root", type=Path, default=Path("outputs/sc"))
    ap.add_argument("--boot-root", type=Path, default=Path("outputs/bootstrap"))
    ap.add_argument("--embed-root", type=Path, default=Path("outputs/embeddings"))
    a = ap.parse_args()
    raw_sp, pp_sp = SPACES

    cells, recs = {}, []
    for shift, ev, head in BLOCKS:
        seed_draws = np.load(Path(f"results/bootstrap/{shift}_draws.npz"))["seeds"]
        evals = [e for s, e, _ in BLOCKS if s == shift]
        per = []
        for _, m, t, seeds in columns(a.embed_root, shift, [x for _, x, _ in MODELS]):
            e = errors(a.sc_root, a.boot_root, shift, m, t, seeds, evals, a.metric)
            g = {sfx: np.stack([boot_values(a.boot_root, shift, m, t, seeds, c + sfx, ev, a.metric) for c in CSFS], -1) / 100
                 for sfx in ("", "++")}
            per.append((t, decompose(g[""], g["++"], e[f"{raw_sp}|{ev}"], e[f"{pp_sp}|{ev}"])))
        for grp in GROUPS:
            sub = [v for t, v in per if (t == "frozen") == (grp == "frozen")]
            cell = {}
            for k in ("prev", "det", "total", "dauroc", "dbacc"):
                m = np.atleast_1d(np.mean([v[k].mean((0, 1)) for v in sub], axis=0))
                h = np.mean([hierarchical(v[k] if v[k].ndim == 3 else v[k][..., None], seed_draws) for v in sub], axis=0)
                p = np.array([p_two(h[:, i]) for i in range(h.shape[1])])
                cell[k], cell[f"{k}_sig"] = m, holm(p) < ALPHA
                recs += [{"shift": shift, "eval": ev, "group": grp, "csf": c if k != "dbacc" else "all", "part": k,
                          "mean": m[i], "ci_lo": np.percentile(h[:, i], 2.5),
                          "ci_hi": np.percentile(h[:, i], 97.5), "p": p[i], "p_holm": holm(p)[i]}
                         for i, c in enumerate(CSFS[: h.shape[1]])]
                if k == "total":  # reduction > 0, one-sided
                    p1 = np.array([p_less(-h[:, i]) for i in range(h.shape[1])])
                    cell["reduced"] = holm(p1) < ALPHA
                    recs += [{"shift": shift, "eval": ev, "group": grp, "csf": c, "part": "total_one_sided",
                              "mean": m[i], "ci_lo": np.percentile(h[:, i], 2.5), "ci_hi": np.percentile(h[:, i], 97.5),
                              "p": p1[i], "p_holm": holm(p1)[i]} for i, c in enumerate(CSFS)]
            cells[(head, grp)] = cell

    heads = [h for *_, h in BLOCKS]
    met = {"bal_augrc": "balanced AUGRC", "augrc": "AUGRC"}.get(a.metric, a.metric.replace("_", r"\_"))
    acc = {"bal_augrc": "balanced accuracy", "augrc": "accuracy"}.get(a.metric, "accuracy")
    fmt = lambda v, s: f"${v + 0.0:+.1f}" .replace("-0.0", "+0.0") + ("^{*}" if s else "") + "$"
    for grp in GROUPS:
        sup, j = [], 2
        for name, k in SUPER:
            sup.append((rf"\multicolumn{{{2 * k}}}{{c}}{{{name}}}", rf"\cmidrule(lr){{{j}-{j + 2 * k - 1}}}"))
            j += 2 * k
        body = [" & " + " & ".join(x for x, _ in sup) + r" \\", " ".join(c for _, c in sup),
                " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{h}}}" for h in heads) + r" \\",
                "CSF & " + " & ".join(["P & D"] * len(heads)) + r" \\", r"\midrule",
                rf"$\Delta$ {acc} (pp) & " + " & ".join(
                    rf"\multicolumn{{2}}{{c{'|' if i < len(heads) - 1 else ''}}}"
                    rf"{{{fmt(cells[(h, grp)]['dbacc'][0], cells[(h, grp)]['dbacc_sig'][0])}}}"
                    for i, h in enumerate(heads)) + r" \\", r"\midrule"]
        for i, c in enumerate(CSFS):
            body.append(f"{c}/++ & " + " & ".join(
                f"{fmt(cells[(h, grp)]['prev'][i], cells[(h, grp)]['prev_sig'][i])} & "
                f"{fmt(cells[(h, grp)]['det'][i], cells[(h, grp)]['det_sig'][i])}" for h in heads) + r" \\")
        caption = (rf"Decomposition of the percent reduction in {met} from each raw CSF to its normalised variant, "
                   rf"{GROUPS[grp]} {grp} backbones. With $E = 1 -$ {acc} and $U$ = weighted AUROC$_f$ (same weights), "
                   r"$\mathrm{AUGRC} = f(E, U) = E^2/2 + (1-E)\,E\,(1-U)$ exactly, so the reduction "
                   r"$100\,(f(E_0,U_0) - f(E_1,U_1))/f(E_0,U_0)$ (0 = raw, 1 = $^{++}$) splits into "
                   r"P (prevention) $= 50\,[f(E_0,U_0) - f(E_1,U_0) + f(E_0,U_1) - f(E_1,U_1)]/f(E_0,U_0)$ and "
                   r"D (detection) $= 50\,[f(E_0,U_0) - f(E_0,U_1) + f(E_1,U_0) - f(E_1,U_1)]/f(E_0,U_0)$; "
                   r"P + D is the total reduction. P comes from the probe refit on L2-normalised embeddings (its "
                   rf"{acc} is shared by all CSFs; top row: its change in percentage points), D from the CSF's ranking. "
                   r"Per backbone, seed and bootstrap draw (B = 2000), averaged over seeds and draws, then over "
                   r"backbones. Columns: iid + shifted test sets, each weight 0.5. $^{*}$: $\neq 0$ (two-sided two-way "
                   rf"bootstrap over seeds and draws, backbones fixed, Holm over the {len(CSFS)} CSFs per component, $p<0.05$).")
        L = ["% needs \\frozen and \\finetuned (fontawesome5 icons) defined in the preamble", r"\begin{table}[htbp]", IND + r"\centering",
             IND + rf"\setlength{{\tabcolsep}}{{{TABCOLSEP}}}", IND + r"\resizebox{\linewidth}{!}{%",
             2 * IND + r"\begin{tabular}{l|" + "|".join(["cc"] * len(heads)) + "}", *(3 * IND + x for x in body),
             2 * IND + r"\end{tabular}", IND + "}", IND + rf"\caption{{{caption}}}", r"\end{table}"]
        path = Path(f"results/tables/norm_decomp_{a.metric}_{grp}.tex")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(L) + "\n")
        print(path)

    figure(cells, Path(f"results/figures/norm_decomp_{a.metric}.png"))
    df = pd.DataFrame(recs)
    csv = Path("results/bootstrap") / f"norm_decomp_{a.metric}.csv"
    df.to_csv(csv, index=False)
    print(csv)
    pd.set_option("display.width", 250)
    for k in ("total", "prev", "det", "dauroc"):
        print(f"\n{k}:\n" + df[df.part == k].pivot(index="csf", columns=["eval", "shift", "group"], values="mean")
              .loc[CSFS].round(2).to_string())
    print("\ndbacc (pp):\n" + df[df.part == "dbacc"].pivot(index="group", columns=["shift", "eval"], values="mean")
          .round(2).to_string())


if __name__ == "__main__":
    main()
