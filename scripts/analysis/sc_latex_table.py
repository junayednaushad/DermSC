# LaTeX table of mean balanced AUGRC per CSF, one column group (default iid / shifted) per run configuration;
# best per column bold, runner-up underlined.
# Finetuning tags are read off outputs/embeddings, so the same call works for either shift direction.
# Usage: python scripts/analysis/sc_latex_table.py --shift modality_derm [--models vit_b16 ...]
#          [--name full_table|compact] [--suffix _a] [--evals combined --name combined]
#        several --shift values give one sub-column per shift (x eval) under each run configuration
#        --bootstrap: per-seed values are bootstrap means (scripts/analysis/bootstrap_sc.py), --rank ranks per (seed, draw),
#        and a best value that beats every other CSF (hierarchical bootstrap, Holm; sc_significance.py) gets a *
#        --grouped (one shift, one eval): lp / ft columns under one backbone header as \frozen / \finetuned
#          (define both macros in the paper preamble), short caption + label, no \tabcolsep
import argparse
from pathlib import Path

import pandas as pd

MODELS = [  # (header, model dir, has a frozen (linear-probe) column)
    ("ViT", "vit_b16", False),
    ("ResNet50", "resnet50", False),
    ("DINOv3", "dinov3_vitb16", True),
    ("MedSigLIP", "medsiglip_448", True),
    ("DermLIP", "dermlip_vitb16", True),
]
CSFS = ["MSR", "MLS", "PE", "TS", "MD", "RMD"]
EVALS = ("id", "shift")
# shift -> (label of the shifted column, caption)
SHIFTS = {"modality_derm": ("mod", "dermoscopic -> clinical"),
          "modality_clin": ("mod", "clinical -> dermoscopic"),
          "subclass": ("sub", "sub-class (held-out labels)"),
          "newclass": ("new", "new-class (held-out labels)"),
          "population_fitz": ("pop", r"Fitzpatrick17k $\to$ DermaCon-IN"),
          "population_dcon": ("pop", r"DermaCon-IN $\to$ Fitzpatrick17k")}
SHORT = {"modality_derm": r"d$\to$c", "modality_clin": r"c$\to$d", "subclass": "sub", "newclass": "new",
         "population_fitz": r"f$\to$d", "population_dcon": r"d$\to$f"}  # sub-column headers
IND = " " * 4
TABCOLSEP = "3.5pt"  # default column padding of every generated table (LaTeX default 6pt)


def finetune_tag(embed_root: Path, shift: str, model: str) -> str:
    tags = sorted(p.name for p in (embed_root / shift / model / "seed0").iterdir()
                  if p.is_dir() and p.name != "frozen")
    if len(tags) != 1:
        raise SystemExit(f"expected one finetuned tag for {shift}/{model}, found {tags}")
    return tags[0]


def columns(embed_root: Path, shift: str, keep: list[str]) -> list[tuple[str, str, str, tuple[int, ...]]]:
    """(header, model dir, tag, seeds); frozen backbones get an extra linear-probe column."""
    out = []
    for header, model, frozen in (m for m in MODELS if m[1] in keep):
        if frozen and (embed_root / shift / model / "seed0" / "frozen").is_dir():
            out.append((f"{header}$_{{lp}}$", model, "frozen", (0,)))
        out.append((f"{header}$_{{ft}}$" if frozen else header,
                    model, finetune_tag(embed_root, shift, model), (0, 1, 2, 3, 4)))
    return out


def seed_values(sc_root: Path, shift: str, model: str, tag: str, seeds, csf: str, ev: str, metric: str,
                boot_root: Path | None = None) -> list[float]:
    if boot_root is not None:
        from bootstrap_sc import boot_values
        return list(boot_values(boot_root, shift, model, tag, seeds, csf, ev, metric).mean(1))
    space = ("l2" if csf.endswith("++") else "raw") + "_balanced"
    vals = []
    for s in seeds:
        p = sc_root / shift / model / f"seed{s}" / tag / space / "metrics.csv"
        d = pd.read_csv(p)
        v = d[(d.csf == csf) & (d["eval"] == ev)][metric]
        if not len(v):
            raise SystemExit(f"missing {csf}/{ev} in {p}")
        vals.append(float(v.iloc[0]) * 100)
    return vals


def mean(sc_root: Path, shift: str, model: str, tag: str, seeds, csf: str, ev: str, metric: str,
         boot_root: Path | None = None) -> float:
    vals = seed_values(sc_root, shift, model, tag, seeds, csf, ev, metric, boot_root)
    return sum(vals) / len(vals)


def seed_rank(sc_root: Path, shift: str, model: str, tag: str, seeds, rows: list[str], ev: str, metric: str,
              boot_root: Path | None = None) -> pd.Series:
    """Rank of each CSF within every seed (1 = lowest metric), averaged over seeds; with `boot_root` within every
    (seed, bootstrap draw)."""
    if boot_root is not None:
        from bootstrap_sc import boot_values
        vals = pd.DataFrame({c: boot_values(boot_root, shift, model, tag, seeds, c, ev, metric).ravel() for c in rows}).T
        return vals.rank(method="average").mean(axis=1)
    vals = pd.DataFrame({csf: seed_values(sc_root, shift, model, tag, seeds, csf, ev, metric) for csf in rows}).T
    return vals.rank(method="average").mean(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shift", nargs="+", default=["modality_derm"])
    ap.add_argument("--metric", default="bal_augrc")
    ap.add_argument("--sc-root", type=Path, default=Path("outputs/sc"))
    ap.add_argument("--embed-root", type=Path, default=Path("outputs/embeddings"))
    ap.add_argument("--models", nargs="+", default=[m for _, m, _ in MODELS])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--name", default="full_table")  # full_table | compact, part of the filename
    ap.add_argument("--suffix", default="")  # e.g. _a, to split a wide table across two files
    ap.add_argument("--evals", nargs="+", default=list(EVALS))  # eval rows of metrics.csv, one column each per run
    ap.add_argument("--font", default=None)  # e.g. footnotesize, scriptsize
    ap.add_argument("--tabcolsep", default=TABCOLSEP)  # column padding; "" = LaTeX default 6pt
    ap.add_argument("--fit", action="store_true")  # shrink to \linewidth only if still too wide (needs graphicx)
    ap.add_argument("--rank", action="store_true")  # cell = rank among the CSFs per seed, averaged over seeds
    ap.add_argument("--bootstrap", action="store_true")  # bootstrap means / ranks, * = best significantly better than all
    ap.add_argument("--boot-root", type=Path, default=Path("outputs/bootstrap"))
    ap.add_argument("--csfs", choices=["all", "raw", "l2"], default="all")  # rows: both variants, raw only or ++ only
    ap.add_argument("--grouped", action="store_true")
    ap.add_argument("--csf-list", nargs="+", default=CSFS)  # raw CSF names of the rows (++ variants added per --csfs)
    a = ap.parse_args()
    if a.grouped and (len(a.shift) > 1 or len(a.evals) > 1):
        raise SystemExit("--grouped needs one --shift and one --evals value")
    boot = a.boot_root if a.bootstrap else None
    unknown = set(a.models) - {m for _, m, _ in MODELS}
    if unknown:
        raise SystemExit(f"unknown models: {sorted(unknown)}")
    stem = a.shift[0] if len(a.shift) == 1 else "both"
    out = a.out or Path(f"results/tables/{stem}_{a.metric}{'_rank' if a.rank else ''}{'_boot' if a.bootstrap else ''}{'' if a.csfs == 'all' else '_' + a.csfs}{'' if a.csf_list == CSFS else '_custom'}_{a.name}{a.suffix}.tex")

    cols = {sh: columns(a.embed_root, sh, a.models) for sh in a.shift}  # same headers, per-shift finetuning tags
    heads = [h for h, *_ in cols[a.shift[0]]]
    subs = [(sh, ev) for sh in a.shift for ev in a.evals]
    blocks = [b for b, k in ((a.csf_list, "raw"), ([c + "++" for c in a.csf_list], "l2")) if a.csfs in ("all", k)]
    rows = [c for b in blocks for c in b]
    if a.rank:
        vals = {(csf, j, sub): v for sub in subs for j, (_, m, t, s) in enumerate(cols[sub[0]])
                for csf, v in seed_rank(a.sc_root, sub[0], m, t, s, rows, sub[1], a.metric, boot).items()}
    else:
        vals = {(csf, j, sub): mean(a.sc_root, sub[0], m, t, s, csf, sub[1], a.metric, boot)
                for csf in rows for sub in subs for j, (_, m, t, s) in enumerate(cols[sub[0]])}
    best = {(j, sub): sorted({round(vals[(c, j, sub)], 6) for c in rows})[:2]  # lowest two distinct values (ties)
            for j in range(len(heads)) for sub in subs}
    star, design = set(), {}  # star: (csf, j, sub) significantly better than every other row CSF
    if a.bootstrap:
        import numpy as np
        from bootstrap_sc import draws_info
        from sc_significance import best_result
        best_rows = []
        for sub in subs:
            z = dict(np.load(Path(f"results/bootstrap/{sub[0]}_draws.npz")))
            design[sub[0]] = draws_info(z)
            for j, (h, m, t, s) in enumerate(cols[sub[0]]):
                r = best_result(a.boot_root, sub[0], m, t, s, sub[1], a.metric, z["seeds"], rows)
                best_rows.append({"shift": sub[0], "config": h, "model": m, "tag": t, "eval": sub[1], **r})
                if r["beats_all"]:
                    star.add((r["best"], j, sub))
        csv = Path("results/bootstrap") / f"{out.stem}_best.csv"
        csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(best_rows).to_csv(csv, index=False)
        print(csv)

    def fmt(csf, j, sub):
        v = round(vals[(csf, j, sub)], 6)
        mark = r"$^{*}$" if (csf, j, sub) in star else ""
        if v == best[(j, sub)][0]:
            return rf"\textbf{{{v:.2f}}}" + mark
        return (rf"\underline{{{v:.2f}}}" if v == best[(j, sub)][1] else f"{v:.2f}") + mark

    def label(sub):
        sh, ev = sub
        mod = SHIFTS.get(sh, ("shift",))[0]
        ev = {"id": "iid", "shift": mod, "combined": mod}.get(ev, ev.removeprefix("combined_"))
        if len(a.shift) == 1:
            return ev
        return SHORT.get(sh, sh) + (f" {ev}" if len(a.evals) > 1 else "")

    n, e = len(heads), len(subs)
    caption = SHIFTS.get(a.shift[0], ("", a.shift[0]))[1] if len(a.shift) == 1 else "both modality directions"
    if a.evals[-1].startswith("combined"):
        names = ([label(s) for s in subs if s[1].startswith("combined")] if len(a.shift) == 1
                 else [SHIFTS.get(a.shift[0], ("shift",))[0]])
        caption += f"; {'/'.join(names)} = iid + shifted test sets"
    elif len(a.evals) == 1 and a.evals[0] not in ("id", "shift"):
        caption += f" ({a.evals[0]})"
    if a.rank:
        name = {"bal_augrc": "balanced AUGRC", "augrc": "AUGRC"}.get(a.metric, a.metric.replace("_", r"\_"))
        caption = (f"Average rank over seeds (per-seed ranking of the {len(rows)} CSFs by {name}); "
                   f"lower is better. {caption[0].upper()}{caption[1:]}")
    if a.bootstrap:
        caption += (f". Mean over {'seeds and ' if not a.rank else ''}bootstrap draws of the test sets "
                    f"({'; '.join(sorted(set(design.values())))})"
                    + ("; rank per (seed, draw)" if a.rank else "")
                    + rf"; $^{{*}}$: CSF significantly better than each of the other {len(rows) - 1} (lowest bootstrap "
                      r"mean; one-sided hierarchical bootstrap over seeds and draws, Holm, $p<0.05$)")
    if a.grouped:
        fams = [h.split("$_{")[0] for h in heads]
        kinds = [{"lp": r"\frozen", "ft": r"\finetuned"}[h.split("$_{")[1][:2]] if "$_{" in h else h for h in heads]
        spans = [(f, sum(1 for g in fams if g == f)) for f in dict.fromkeys(fams)]
        top, rules, c = [], [], 2
        for f, k in spans:
            top.append(rf"\multicolumn{{{k}}}{{c}}{{{f}}}" if k > 1 else "")
            if k > 1:
                rules.append(rf"\cmidrule(lr){{{c}-{c + k - 1}}}")
            c += k
        body = [" & " + " & ".join(top) + r" \\", " ".join(rules), "CSF & " + " & ".join(kinds) + r" \\", r"\midrule"]
        ev = a.evals[0].removeprefix("combined").lstrip("_")
        metric = {"bal_augrc": "Balanced AUGRC", "augrc": "AUGRC"}.get(a.metric, a.metric.replace("_", r"\_"))
        caption = (f"{metric} ($\\downarrow$) for "
                   + SHIFTS.get(a.shift[0], ("", a.shift[0]))[1].replace("->", r"$\rightarrow$")
                   + (f", {ev}" if ev else ""))
    elif e == 1:
        body = ["CSF & " + " & ".join(heads) + r" \\", r"\midrule"]
    else:
        body = [
            " & " + " & ".join(rf"\multicolumn{{{e}}}{{c{'|' if j < n - 1 else ''}}}{{{h}}}"
                               for j, h in enumerate(heads)) + r" \\",
            " ".join(rf"\cmidrule(lr){{{e * j + 2}-{e * j + e + 1}}}" for j in range(n)),
            "CSF & " + " & ".join([" & ".join(label(sub) for sub in subs)] * n) + r" \\",
            r"\midrule",
        ]
    for block, names in enumerate(blocks):
        if block:
            body.append(r"\midrule")
        for csf in names:
            body.append(csf.replace("++", r"$^{++}$") + " & "
                        + " & ".join(fmt(csf, j, sub) for j in range(n) for sub in subs) + r" \\")

    sep = "" if a.grouped else "|"
    tabular = [r"\begin{tabular}{l|" + sep.join(["c" * e] * n) + "}", *(IND + line for line in body), r"\end{tabular}"]
    if a.fit:
        tabular = [r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
                   *(IND + line for line in tabular), "}"]
    L = [r"\begin{table}[htbp]", IND + r"\centering",
         *([IND + rf"\{a.font}"] if a.font else []),
         *([IND + rf"\setlength{{\tabcolsep}}{{{a.tabcolsep}}}"] if a.tabcolsep and not a.grouped else []),
         *(IND + line for line in tabular),
         IND + rf"\caption{{{caption}}}",
         *([IND + rf"\label{{tab:{out.stem}}}"] if a.grouped else []), r"\end{table}"]

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print(out)


if __name__ == "__main__":
    main()
