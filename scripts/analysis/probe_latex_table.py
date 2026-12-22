# LaTeX tables (one per shift type) of probe balanced accuracy per backbone (rows) on every iid test set and the full shifted set
# (no iid samples); mean ± std over seeds, best per column bold.
# Usage: python scripts/analysis/probe_latex_table.py [--metric balanced_acc] [--space raw_balanced]
import argparse
import json
from pathlib import Path

import numpy as np

from sc_latex_table import IND, MODELS, TABCOLSEP, columns

# (group header, [(shift, set, column header)])
GROUPS = [
    ("Modality", [("modality_derm", "test_id", r"iid$_{D}$"), ("modality_derm", "test_shift", r"D$\to$C"),
                  ("modality_clin", "test_id", r"iid$_{C}$"), ("modality_clin", "test_shift", r"C$\to$D")]),
    ("Sub-class", [("subclass", "test_id", "iid"), ("subclass", "test_shift", "sub")]),
    ("New-class", [("newclass", "test_id", "iid")]),
    ("Population", [("population_fitz", "test_id", r"iid$_{Fitz}$"), ("population_fitz", "test_shift", r"Fitz$\to$DCI"),
                    ("population_dcon", "test_id", r"iid$_{DCI}$"), ("population_dcon", "test_shift", r"DCI$\to$Fitz")]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="balanced_acc")
    ap.add_argument("--space", default="raw_balanced")
    ap.add_argument("--probe-root", type=Path, default=Path("outputs/probes"))
    ap.add_argument("--embed-root", type=Path, default=Path("outputs/embeddings"))
    ap.add_argument("--out", type=Path, default=None)  # directory, default results/tables
    ap.add_argument("--font", default=None)
    ap.add_argument("--tabcolsep", default=TABCOLSEP)
    ap.add_argument("--no-std", action="store_true")
    a = ap.parse_args()
    for g, subs in GROUPS:
        out = (a.out or Path("results/tables")) / f"probe_{a.metric}_{a.space}_{g.lower().replace('-', '')}.tex"
        cols = {sh: columns(a.embed_root, sh, [m for _, m, _ in MODELS]) for sh in {s for s, _, _ in subs}}
        heads = [h for h, *_ in cols[subs[0][0]]]
        vals = {}  # (row, col) -> per-seed values x100
        for i, h in enumerate(heads):
            for j, (sh, st, _) in enumerate(subs):
                hh, m, t, seeds = cols[sh][i]
                assert hh == h, (sh, hh, h)
                vals[i, j] = np.array([json.loads((a.probe_root / sh / m / f"seed{s}" / t / a.space / "metrics.json")
                                                  .read_text())["sets"][st][a.metric] for s in seeds]) * 100
        best = {j: max(round(vals[i, j].mean(), 2) for i in range(len(heads))) for j in range(len(subs))}

        def fmt(i, j):
            v = vals[i, j]
            s = f"{v.mean():.2f}"
            s = rf"\textbf{{{s}}}" if round(v.mean(), 2) == best[j] else s
            return s + (rf" $\pm$ {v.std(ddof=1):.2f}" if len(v) > 1 and not a.no_std else "")

        body = ["Backbone & " + " & ".join(h for _, _, h in subs) + r" \\", r"\midrule"]
        body += [h + " & " + " & ".join(fmt(i, j) for j in range(len(subs))) + r" \\" for i, h in enumerate(heads)]
        name = {"balanced_acc": "Balanced accuracy", "macro_f1": "Macro F1", "acc": "Accuracy"}.get(a.metric, a.metric)
        caption = (f"{g} shift: {name} (\\%) of the linear probe per backbone"
                   + (" on the iid test set" if len(subs) == 1 else
                      (" on each iid test set" if len(subs) > 2 else " on the iid test set") + " and on the full shifted test set (no iid samples)")
                   + "; mean $\\pm$ std over 5 seeds for finetuned (ft) backbones, single run for linear probes on "
                     "frozen (lp) backbones."
                   + (" Shifted sets are omitted (0 by construction)." if g == "New-class" else ""))
        L = [r"\begin{table}[htbp]", IND + r"\centering",
             *([IND + rf"\{a.font}"] if a.font else []),
             *([IND + rf"\setlength{{\tabcolsep}}{{{a.tabcolsep}}}"] if a.tabcolsep else []),
             IND + rf"\begin{{tabular}}{{l|{'c' * len(subs)}}}", *(2 * IND + line for line in body),
             IND + r"\end{tabular}", IND + rf"\caption{{{caption}}}", r"\end{table}"]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(L) + "\n")
        print(out)

if __name__ == "__main__":
    main()
