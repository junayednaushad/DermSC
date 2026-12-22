# LaTeX table of the mean rank of the raw CSFs per shift (default: both modality directions), frozen (linear-probe) vs finetuned backbones.
# Ranks are taken among the CSFs per (backbone, seed, bootstrap draw) and averaged over all of them (bootstrap_sc.py
# output). The lowest mean rank gets a * when it beats every other CSF: per draw, rank averaged over the draw's seed
# resample and over backbones (two-way bootstrap, backbones fixed), one-sided p, Holm over the other CSFs.
# Needs \frozen and \finetuned defined in the preamble.
# --eval: id (shifted-set weight 0), combined (0.5) or combined_wNN (NN/100; bootstrap_sc.py --shift-fracs).
# Shifts with shifted.groups (newclass) get one column block per group: combined evals become combined_g[_wNN];
# --group g ... keeps only those groups and output names get _g (several groups: _g1_g2).
# Several shift families add a family header row; all six shifts -> all_shifts_*.
# --pool-regimes: one column per block over all 8 backbone configurations (frozen and finetuned, each weighted
# equally), output *_rank_pooled*; for an appendix next to the frozen / finetuned table.
# A row "CSF/++" (e.g. MSR/++) is resolved per cell to whichever of CSF / CSF++ has the lower head-to-head mean rank in
# that (shift, eval, regime) cell (oracle choice on test); cells where the raw variant wins get a dagger.
# Usage: python scripts/analysis/sc_modality_rank_table.py [--eval combined] [--metric bal_augrc]
#        python scripts/analysis/sc_modality_rank_table.py --shifts all   # one table over every shift
import argparse
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import rankdata

from bootstrap_sc import shift_frac
from sc_latex_table import CSFS, IND, MODELS, columns
from sc_significance import ALPHA, hierarchical, holm, load, p_less

HEADS = {"modality_derm": r"Derm $\to$ Clin", "modality_clin": r"Clin $\to$ Derm", "subclass": "Sub-class",
         "newclass": "New-class", "population_fitz": r"F17k $\to$ DCI", "population_dcon": r"DCI $\to$ F17k"}
FAMILIES = {"modality": "Modality", "subclass": "Sub-class", "newclass": "New-class", "population": "Population"}
RANK_HEADS = {"modality_derm": r"Derm$\to$Clin", "modality_clin": r"Clin$\to$Derm", "subclass": "Sub",
              "population_fitz": r"Fitz$\to$DCI", "population_dcon": r"DCI$\to$Fitz"}  # column headers of these tables
GROUPS = {"frozen": r"\frozen", "finetuned": r"\finetuned"}  # macros defined in the paper preamble


def label(c: str) -> str:
    """Row name: ++ as a superscript, CSF/++ as CSF$^{(++)}$."""
    return c.replace("/++", r"$^{(++)}$").replace("++", r"$^{++}$")


def group_ranks(boot_root: Path, embed_root: Path, shift: str, ev: str, metric: str, frozen: bool | None,
                rows: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Mean rank per CSF over (backbone, seed, draw), and per draw the rank averaged over the draw's seed resample
    and over backbones, shape (B, len(rows))."""
    seed_draws = np.load(Path(f"results/bootstrap/{shift}_draws.npz"))["seeds"]
    cols = [c for c in columns(embed_root, shift, [m for _, m, _ in MODELS]) if frozen is None or (c[2] == "frozen") == frozen]
    ranks = [rankdata(load(boot_root, shift, m, t, s, ev, metric, rows), axis=-1) for _, m, t, s in cols]
    return np.mean([r.mean((0, 1)) for r in ranks], axis=0), np.mean([hierarchical(r, seed_draws) for r in ranks], axis=0)


def shift_groups(shift: str, only: list[str] | None) -> list[str | None]:
    g = OmegaConf.load(Path("configs/shift") / f"{shift}.yaml").shifted.get("groups") or {}
    return [x for x in g if only is None or x in only] or [None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shifts", nargs="+", default=["modality_derm", "modality_clin"])
    ap.add_argument("--eval", default="combined")
    ap.add_argument("--metric", default="bal_augrc")
    ap.add_argument("--boot-root", type=Path, default=Path("outputs/bootstrap"))
    ap.add_argument("--embed-root", type=Path, default=Path("outputs/embeddings"))
    ap.add_argument("--group", nargs="+", default=None)  # shifted.groups names, e.g. easy hard for newclass
    ap.add_argument("--weight-suffix", action="store_true")  # name the combined (0.5) table _w50 as well
    ap.add_argument("--arraystretch", type=float, default=1.2)  # row height factor (0 = LaTeX default)
    ap.add_argument("--tabcolsep", default="3.0pt")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--csf-list", nargs="+", default=CSFS)  # rows, e.g. MSR++ or MSR/++
    ap.add_argument("--suffix", default="")  # appended to the output name, e.g. _norm
    ap.add_argument("--pool-regimes", action="store_true")  # one column over frozen + finetuned backbones
    a = ap.parse_args()
    groups = {"all": "All"} if a.pool_regimes else GROUPS
    if a.shifts == ["all"]:
        a.shifts = list(HEADS)
    frac = 0.0 if a.eval == "id" else shift_frac(a.eval)
    # column blocks: (shift, group, eval, header)
    family = {sh.split("_")[0] for sh in a.shifts}  # modality_derm + modality_clin -> modality
    multi = len(family) > 1
    blocks = [(sh, g, a.eval if not g else a.eval.replace("combined", f"combined_{g}", 1),
               HEADS.get(sh, sh) if not g else g.capitalize() if len(a.shifts) == 1 or multi
               else f"{HEADS.get(sh, sh)} {g}")
              for sh in a.shifts for g in ([None] if a.eval == "id" else shift_groups(sh, a.group))]
    name = (family.pop() if not multi else "all_shifts" if set(a.shifts) == set(HEADS) else "_".join(a.shifts)) + (
        "".join(f"_{g}" for g in a.group) if a.group else "")
    stem = f"{name}_{a.metric}_rank_{'pooled' if a.pool_regimes else 'frozen_ft'}" + ("" if a.eval == "combined" and not a.weight_suffix
                                                     else f"_w{round(100 * frac)}") + a.suffix
    out = a.out or Path(f"results/tables/{stem}.tex")

    rows, cells, stats = list(a.csf_list), {}, []
    for sh, eg, ev_b, _ in blocks:
        for g in groups:
            fz = None if g == "all" else g == "frozen"
            used = [c.removesuffix("/++") + ("++" if group_ranks(a.boot_root, a.embed_root, sh, ev_b, a.metric, fz, [
                c.removesuffix("/++"), c.removesuffix("/++") + "++"])[0].argmin() else "") if c.endswith("/++") else c
                    for c in rows]
            m, h = group_ranks(a.boot_root, a.embed_root, sh, ev_b, a.metric, fz, used)
            best = int(np.argmin(m))
            rest = [i for i in range(len(rows)) if i != best]
            p = np.array([p_less(h[:, best] - h[:, i]) for i in rest])
            ph = holm(p)
            stats += [{"shift": sh, "eval": ev_b, "group": g, "best": used[best], "other": used[i], "rank_best": m[best],
                       "rank_other": m[i], "diff": m[best] - m[i], "p": pi, "p_holm": phi}
                      for i, pi, phi in zip(rest, p, ph)]
            cells[(sh, eg, g)] = (m, rows[best] if np.all(ph < ALPHA) else None, used)

    def fmt(key, i):
        m, star, used = cells[key]
        lo = sorted(set(np.round(m, 6)))[:2]
        v = f"{m[i]:.2f}"
        v = rf"\textbf{{{v}}}" if round(m[i], 6) == lo[0] else rf"\underline{{{v}}}" if round(m[i], 6) == lo[1] else v
        raw = rows[i].endswith("/++") and not used[i].endswith("++")
        return v + (r"$^{*}$" if star == rows[i] else "") + (r"$^{\dagger}$" if raw else "")

    n = len(blocks)
    fams = [(f, len(list(b))) for f, b in groupby(sh.split("_")[0] for sh, *_ in blocks)]
    starts = np.cumsum([0] + [k for _, k in fams])
    ends = set(starts[1:] - 1)  # last block of each family: closes with a rule
    body = [] if not multi else [
        " & " + " & ".join(rf"\multicolumn{{{len(groups) * k}}}{{c|}}{{{FAMILIES.get(f, f)}}}" for f, k in fams) + r" \\",
        " ".join(rf"\cmidrule(lr){{{len(groups) * s + 2}-{len(groups) * (s + k) + 1}}}" for s, (_, k) in zip(starts, fams))]
    body += [" & " + " & ".join(rf"\multicolumn{{{len(groups)}}}{{c{'|' if j in ends else ''}}}{{{RANK_HEADS.get(sh, head) if not g else head}}}"
                               for j, (sh, g, _, head) in enumerate(blocks)) + r" \\",
             "CSF & " + " & ".join([" & ".join(groups.values())] * n) + r" \\", r"\midrule"]
    body += [f"{label(c)} & " + " & ".join(fmt((sh, eg, g), i) for sh, eg, *_ in blocks for g in groups) + r" \\"
             for i, c in enumerate(rows)]
    met = {"bal_augrc": r"AUGRC\textsubscript{w}", "augrc": "AUGRC"}.get(a.metric, a.metric.replace("_", r"\_"))
    ev = "" if frac == 0.5 else " (iid test set)" if frac == 0 else " (shifted test set)" if frac == 1 else \
        f" (shifted-set weight {frac:g})"
    caption = (f"Mean rank of the CSFs by {met}{ev}; lower is better. "
               rf"$^{{*}}$: lowest rank significantly below each of the other "
               rf"{len(rows) - 1} (one-sided two-way bootstrap over seeds and draws, backbones fixed, Holm, $p<0.05$).")
    if a.pool_regimes:
        caption += " All: the 8 backbone configurations pooled, each weighted equally."
    if any(c.endswith("/++") for c in rows):
        caption += (r" CSF$^{(++)}$: per column, whichever of the raw CSF and CSF$^{++}$"
                    r" has the lower head-to-head mean rank; $^{\dagger}$: the raw variant.")
    if any(c.endswith("++") and not c.endswith("/++") for c in rows):
        caption += (r" $^{++}$: CSF computed on L2-normalised embeddings (probe refit on them).")
    L = ["% needs \\frozen and \\finetuned (fontawesome5 icons) defined in the preamble", r"\begin{table}[htbp]",
         IND + r"\centering", IND + rf"\setlength{{\tabcolsep}}{{{a.tabcolsep}}}",
         *([IND + rf"\renewcommand{{\arraystretch}}{{{a.arraystretch:g}}}"] if a.arraystretch else []),
         IND + rf"\caption{{{caption}}}",
         IND + r"\begin{tabular}{l|" + "|".join(["c" * len(groups)] * n) + "|}", *(2 * IND + x for x in body),
         IND + r"\end{tabular}", r"\end{table}"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    csv = Path("results/bootstrap") / f"{stem}.csv"
    pd.DataFrame(stats).to_csv(csv, index=False)
    print(out, csv, sep="\n")
    print(pd.DataFrame(stats).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
