# How good is picking the CSF on validation data? Per run (backbone x seed) the candidate CSF with the lowest val
# metric (SC `val` row: ID validation set, train/val-only evidence) is selected and scored on the combined test eval
# (per-set 0.5 weighting) of every bootstrap draw (bootstrap_sc.py), next to always using one fixed CSF.
#   rank table:   rank of the pick among the candidates per (backbone, seed, draw), averaged over seeds and draws per
#                 backbone, then over backbones (each configuration counts once, frozen ones too).
#   regret table: test metric of the pick minus that of the run's oracle CSF (lowest bootstrap-mean test metric of the
#                 run, fixed across draws), x100 = AUGRC points; --relative divides by the oracle's metric (%).
#                 A "Random" row gives the expected regret of a uniformly random candidate.
# * = lowest row below each other row (one-sided two-way bootstrap over seeds and draws, backbones fixed, Holm).
# --split: frozen (linear-probe) and finetuned backbones in separate sub-columns (_frozen_ft; needs \frozen and \finetuned in the preamble).
# --no-avg: drop the Avg column (_noavg).
# Writes results/tables/val_select_{metric}[_frozen_ft]_{rank,regret[_rel]}.tex and results/csf_selection/val_select_*.csv.
# Usage: python scripts/analysis/sc_val_select_table.py [--metric bal_augrc] [--csfs MSR MLS ...] [--relative] [--split]
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from sc_latex_table import CSFS, IND, MODELS, TABCOLSEP, columns
from sc_modality_rank_table import GROUPS
from sc_significance import ALPHA, ROWS, hierarchical, holm, load, p_less

BLOCKS = [("modality_derm", "combined", r"D $\to$ C"), ("modality_clin", "combined", r"C $\to$ D"),
          ("subclass", "combined", "Sub"), ("newclass", "combined_easy", "Easy"), ("newclass", "combined_hard", "Hard"),
          ("population_fitz", "combined", r"F $\to$ D"), ("population_dcon", "combined", r"D $\to$ F")]
SUPER = [("Modality", 2), ("Sub-class", 1), ("New-class", 2), ("Population", 2)]  # header row above BLOCKS
VAL = "Val-selected"


def val_metric(sc_root: Path, shift: str, model: str, tag: str, seed: int, csfs: list[str], metric: str) -> np.ndarray:
    out = []
    for space in ("raw_balanced", "l2_balanced"):
        if not any(c.endswith("++") == (space == "l2_balanced") for c in csfs):
            continue
        m = pd.read_csv(sc_root / shift / model / f"seed{seed}" / tag / space / "metrics.csv")
        out.append(m[m["eval"] == "val"].set_index("csf")[metric])
    v = pd.concat(out)
    missing = [c for c in csfs if c not in v.index]
    if missing:
        raise SystemExit(f"no val row for {missing} in {shift}/{model}/seed{seed}/{tag}")
    return v.loc[csfs].to_numpy()


def config_values(sc_root: Path, boot_root: Path, shift: str, ev: str, model: str, tag: str, seeds, csfs: list[str],
                  metric: str, relative: bool) -> dict:
    """Per (seed, draw) rank and regret of every row (fixed CSFs, Random, Val-selected), each (n_seeds, B, n_rows)."""
    a = load(boot_root, shift, model, tag, seeds, ev, metric)[..., [ROWS.index(c) for c in csfs]]
    pick = np.array([np.argmin(val_metric(sc_root, shift, model, tag, s, csfs, metric)) for s in seeds])
    oracle = a.mean(1).argmin(-1)  # per seed
    si = np.arange(len(seeds))
    o = a[si, :, oracle][..., None]
    reg = (a - o) / o * 100 if relative else a - o
    rank = rankdata(a, axis=-1)
    rows = lambda x: np.concatenate([x, x.mean(-1, keepdims=True), x[si, :, pick][..., None]], axis=-1)
    return {"rank": rows(rank), "regret": rows(reg), "pick": [csfs[i] for i in pick], "oracle": [csfs[i] for i in oracle]}


def table(cells: dict, rows: list[str], kind: str, caption: str, path: Path, show: list[str], groups: list[str],
          avg: bool = True) -> None:
    def fmt(m, star, i):
        lo = sorted(set(np.round(m[[rows.index(r) for r in show]], 6)))[:2]
        v = f"{m[i]:.2f}"
        v = (rf"\textbf{{{v}}}" if round(m[i], 6) == lo[0] else rf"\underline{{{v}}}" if round(m[i], 6) == lo[1] else v)
        return v + (r"$^{*}$" if star == rows[i] else "")

    heads, g = [h for *_, h in BLOCKS] + (["Avg"] if avg else []), len(groups)
    sup, j = [], 2
    for name, k in SUPER + ([("", 1)] if avg else []):
        sup.append((rf"\multicolumn{{{k * g}}}{{c}}{{{name}}}", rf"\cmidrule(lr){{{j}-{j + k * g - 1}}}" if name else ""))
        j += k * g
    body = [" & " + " & ".join(x for x, _ in sup) + r" \\", " ".join(c for _, c in sup if c)]
    if g == 1:
        body.append("CSF & " + " & ".join(heads) + r" \\")
    else:
        body += [" & " + " & ".join(rf"\multicolumn{{{g}}}{{c}}{{{h}}}" for h in heads) + r" \\",
                 "CSF & " + " & ".join([" & ".join(GROUPS[x] for x in groups)] * len(heads)) + r" \\"]
    body.append(r"\midrule")
    for r in show:
        if r in ("Random", VAL) and body[-1] != r"\midrule":
            body.append(r"\midrule")
        i = rows.index(r)
        name = rf"\textit{{{r}}}" if r in ("Random", VAL) else r
        body.append(f"{name} & " + " & ".join(fmt(*cells[(h, x, kind)], i) for h in heads for x in groups) + r" \\")
    L = [r"\begin{table}[htbp]", IND + r"\centering", IND + rf"\setlength{{\tabcolsep}}{{{TABCOLSEP}}}",
         IND + r"\begin{tabular}{l|" + "|".join(["c" * g] * len(heads)) + "}", *(2 * IND + x for x in body),
         IND + r"\end{tabular}", IND + rf"\caption{{{caption}}}", r"\end{table}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")
    print(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="bal_augrc")
    ap.add_argument("--csfs", nargs="+", default=CSFS)  # candidates; add e.g. MSR++ for the l2 variants
    ap.add_argument("--relative", action="store_true")  # regret in % of the oracle's metric
    ap.add_argument("--sc-root", type=Path, default=Path("outputs/sc"))
    ap.add_argument("--boot-root", type=Path, default=Path("outputs/bootstrap"))
    ap.add_argument("--embed-root", type=Path, default=Path("outputs/embeddings"))
    ap.add_argument("--suffix", default="")
    ap.add_argument("--split", action="store_true")  # frozen / finetuned sub-columns
    ap.add_argument("--no-avg", action="store_true")
    a = ap.parse_args()
    rows = a.csfs + ["Random", VAL]
    groups = list(GROUPS) if a.split else ["all"]
    keep = {"all": lambda t: True, "frozen": lambda t: t == "frozen", "finetuned": lambda t: t != "frozen"}

    cells, recs, picks = {}, [], []
    hier = {(g, k): [] for g in groups for k in ("rank", "regret")}  # per block: (B, n_rows) averaged over backbones
    for shift, ev, head in BLOCKS:
        seed_draws = np.load(Path(f"results/bootstrap/{shift}_draws.npz"))["seeds"]
        per = [(m, t, s, config_values(a.sc_root, a.boot_root, shift, ev, m, t, s, a.csfs, a.metric, a.relative))
               for _, m, t, s in columns(a.embed_root, shift, [x for _, x, _ in MODELS])]
        for (g, kind), hs in hier.items():
            sub = [v for _, t, _, v in per if keep[g](t)]
            mean = np.mean([v[kind].mean((0, 1)) for v in sub], axis=0)
            h = np.mean([hierarchical(v[kind], seed_draws) for v in sub], axis=0)
            hs.append(h)
            cells[(head, g, kind)] = mean, h
            recs += [{"shift": shift, "eval": ev, "group": g, "kind": kind, "row": r, "mean": mean[i],
                      "ci_lo": np.percentile(h[:, i], 2.5), "ci_hi": np.percentile(h[:, i], 97.5)}
                     for i, r in enumerate(rows)]
        picks += [{"shift": shift, "eval": ev, "model": m, "tag": t, "seed": s, "pick": p, "oracle": o}
                  for m, t, seeds, v in per for s, p, o in zip(seeds, v["pick"], v["oracle"])]
    for (g, kind), hs in hier.items():  # Avg column: mean over the blocks, draw-wise
        h = np.mean(hs, axis=0)
        cells[("Avg", g, kind)] = np.mean([cells[(hd, g, kind)][0] for *_, hd in BLOCKS], axis=0), h
        recs += [{"shift": "all", "eval": "avg", "group": g, "kind": kind, "row": r, "mean": cells[("Avg", g, kind)][0][i],
                  "ci_lo": np.percentile(h[:, i], 2.5), "ci_hi": np.percentile(h[:, i], 97.5)} for i, r in enumerate(rows)]

    def star(kind, show):
        for key in [k for k in cells if k[2] == kind]:
            m, h = cells[key]
            idx = [rows.index(r) for r in show]
            best = min(idx, key=lambda i: m[i])
            p = holm(np.array([p_less(h[:, best] - h[:, i]) for i in idx if i != best]))
            cells[key] = m, rows[best] if np.all(p < ALPHA) else None
        return cells

    rank_rows = a.csfs + [VAL]
    star("rank", rank_rows)
    star("regret", rows)
    n = len(a.csfs)
    tag = "" if a.csfs == CSFS else "_all" if a.csfs == ROWS else "_" + "_".join(c.replace("++", "pp") for c in a.csfs)
    stem = f"val_select_{a.metric}{tag}{'_frozen_ft' if a.split else ''}{'_noavg' if a.no_avg else ''}{a.suffix}"
    met = {"bal_augrc": "balanced AUGRC", "augrc": "AUGRC"}.get(a.metric, a.metric.replace("_", r"\_"))
    cols = (r"Columns: modality D $\to$ C = dermoscopic $\to$ clinical (C $\to$ D the reverse), sub-class, new-class "
            r"easy and hard groups, population F $\to$ D = Fitzpatrick17k $\to$ DermaCon-IN (D $\to$ F the reverse); "
            r"each on the iid + shifted test sets (each set weight 0.5)" + ("." if a.no_avg else "; Avg = mean over the 7 columns."))
    pool = (rf"Per backbone, seed and patient / lesion / subject-level bootstrap draw of the test sets (B = 2000), "
            rf"averaged over seeds and draws per backbone, then over the backbone configurations"
            + (rf" of each group. {GROUPS['frozen']}: frozen backbones (linear probe on DINOv3, MedSigLIP, DermLIP); "
               rf"{GROUPS['finetuned']}: finetuned backbones (ViT, ResNet50, DINOv3, MedSigLIP, DermLIP; 5 seeds each)."
               if a.split else " (5 finetuned, 5 seeds each; 3 frozen with a linear probe)."))
    sel = rf"\textit{{{VAL}}}: per run, the CSF with the lowest {met} on the iid validation set."
    sig = lambda k: (rf"$^{{*}}$: lowest row significantly below each of the other {k} (one-sided two-way bootstrap "
                     rf"over seeds and draws, backbones fixed, Holm, $p<0.05$).")
    table(cells, rows, "rank",
          rf"Mean rank of the selected CSF among the {n} CSFs by {met} on the test sets (lower is better): always using "
          rf"one CSF vs. selecting it on validation data. {sel} {pool} {cols} {sig(n)}",
          Path(f"results/tables/{stem}_rank.tex"), rank_rows, groups, not a.no_avg)
    unit = (r"\% of the oracle CSF's " + met if a.relative else rf"{met} $\times 100$")
    table(cells, rows, "regret",
          rf"Regret of CSF selection ({unit}; lower is better): test {met} of the selected CSF minus that of the "
          rf"oracle CSF, the CSF with the lowest bootstrap-mean test {met} of the run (fixed across draws). "
          rf"{sel} \textit{{Random}}: expected regret of a uniformly random CSF. {pool} {cols} {sig(n + 1)}",
          Path(f"results/tables/{stem}_regret{'_rel' if a.relative else ''}.tex"), rows, groups, not a.no_avg)

    out = Path("results/csf_selection")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(recs)
    df.to_csv(out / f"{stem}{'_rel' if a.relative else ''}.csv", index=False)
    pk = pd.DataFrame(picks)
    pk.to_csv(out / f"{stem}_picks.csv", index=False)
    pd.set_option("display.width", 250)
    for kind in hier:
        print(f"\n{kind}:\n" + df[(df.kind == kind[1]) & (df.group == kind[0])]
              .pivot(index="row", columns=["shift", "eval"], values="mean").loc[rows].round(2).to_string())
    print(f"\npick == oracle: {(pk.pick == pk.oracle).mean():.2f}\n"
          f"{pk.assign(hit=pk.pick == pk.oracle).groupby(['shift', 'eval'], sort=False)['hit'].mean().round(2).to_string()}")


if __name__ == "__main__":
    main()
