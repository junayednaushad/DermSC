# Significance of CSF differences from the patient-level bootstrap of bootstrap_sc.py. Per configuration and eval:
#   - paper-style (Traub et al. 2024): one-sided Wilcoxon signed-rank over draws of the seed-mean metric, Holm over all
#     directed CSF pairs. Its p-value shrinks with B, so it is reported, not used for conclusions;
#   - hierarchical bootstrap (primary): draw b uses its test resample and a resample of the seeds (stored with the draws),
#     so the difference distribution covers both seed and test-set noise; one-sided p = (1 + #{d >= 0}) / (1 + B);
#   - k / n seeds in which A beats B (per-seed bootstrap means).
# Frozen backbones have one seed (and a deterministic probe), so only test-set noise applies there.
# Writes results/bootstrap/{shift}_{metric}_pairs.csv, results/tables/{shift}_{metric}_{ts,norm}_sig.tex and, with --maps,
# results/figures/sig_map_{shift}_{metric}_{eval}.png.
# Usage: python scripts/analysis/sc_significance.py --shift subclass [--metric bal_augrc] [--evals id combined] [--maps]
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from bootstrap_sc import boot_values
from sc_latex_table import CSFS, IND, MODELS, SHIFTS, columns

ROWS = CSFS + [c + "++" for c in CSFS]
ALPHA = 0.05


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    o = np.argsort(p)
    adj = np.minimum(1.0, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    out = np.empty_like(adj)
    out[o] = adj
    return out


def load(boot_root: Path, shift: str, model: str, tag: str, seeds, ev: str, metric: str,
         rows: list[str] | None = None) -> np.ndarray:
    """(n_seeds, B, n_csfs) x100, CSFs in `rows` order (default ROWS)."""
    return np.stack([boot_values(boot_root, shift, model, tag, seeds, c, ev, metric) for c in rows or ROWS], axis=-1)


def hierarchical(a: np.ndarray, seed_draws: np.ndarray) -> np.ndarray:
    """(B, n_csfs): per draw, mean over the resampled seeds of that draw's values."""
    if a.shape[0] == 1:
        return a[0]
    s = seed_draws[: a.shape[1], : a.shape[0]]
    return a[s, np.arange(a.shape[1])[:, None], :].mean(1)


def p_less(d: np.ndarray) -> float:
    """One-sided bootstrap p for 'A < B' from draws of d = A - B."""
    return (1 + np.sum(d >= 0)) / (1 + len(d))


def pairs(a: np.ndarray, seed_draws: np.ndarray) -> pd.DataFrame:
    """Every directed pair (A, B): is A's metric lower (better) than B's."""
    m, h, per_seed = a.mean(0), hierarchical(a, seed_draws), a.mean(1)
    rows = []
    for i, ca in enumerate(ROWS):
        for j, cb in enumerate(ROWS):
            if i == j:
                continue
            dm, dh = m[:, i] - m[:, j], h[:, i] - h[:, j]
            rows.append({"A": ca, "B": cb, "diff": dm.mean(), "ci_lo": np.percentile(dh, 2.5), "ci_hi": np.percentile(dh, 97.5),
                         "p_hier": p_less(dh), "p_wilcoxon": p_wilcoxon(dm),
                         "seeds_better": int(np.sum(per_seed[:, i] < per_seed[:, j])), "n_seeds": a.shape[0]})
    df = pd.DataFrame(rows)
    df["p_hier_holm"], df["p_wilcoxon_holm"] = holm(df["p_hier"]), holm(df["p_wilcoxon"])
    return df


def best_vs_rest(a: np.ndarray, seed_draws: np.ndarray, cands: list[str], rest: list[str]) -> dict:
    """Best of `cands` (lowest bootstrap mean) against each of `rest`, Holm over `rest`."""
    m, h, per_seed = a.mean(0), hierarchical(a, seed_draws), a.mean(1)
    idx = {c: ROWS.index(c) for c in ROWS}
    best = min(cands, key=lambda c: m[:, idx[c]].mean())
    p = np.array([p_less(h[:, idx[best]] - h[:, idx[c]]) for c in rest])
    pw = np.array([p_wilcoxon(m[:, idx[best]] - m[:, idx[c]]) for c in rest])
    ph, pwh = holm(p), holm(pw)
    k = int(np.argmin([m[:, idx[c]].mean() for c in rest]))  # strongest competitor
    d = h[:, idx[best]] - h[:, idx[rest[k]]]
    return {"best": best, "comp": rest[k], "diff": (m[:, idx[best]] - m[:, idx[rest[k]]]).mean(),
            "ci_lo": np.percentile(d, 2.5), "ci_hi": np.percentile(d, 97.5), "p_hier_holm": ph[k], "p_wilcoxon_holm": pwh[k],
            "max_p": ph.max(), "beats_all": bool(np.all(ph < ALPHA)), "n_beaten": int(np.sum(ph < ALPHA)), "n_rest": len(rest),
            "seeds_better": int(np.sum(per_seed[:, idx[best]] < per_seed[:, idx[rest[k]]])), "n_seeds": a.shape[0]}


def norm_effect(a: np.ndarray, seed_draws: np.ndarray) -> pd.DataFrame:
    """++ minus raw per CSF: mean difference, two-sided hierarchical p, Holm over the CSFs."""
    m, h = a.mean(0), hierarchical(a, seed_draws)
    rows = []
    for c in CSFS:
        i, j = ROWS.index(c + "++"), ROWS.index(c)
        d = h[:, i] - h[:, j]
        p = min(1.0, 2 * min(p_less(d), p_less(-d)))
        rows.append({"csf": c, "diff": (m[:, i] - m[:, j]).mean(), "ci_lo": np.percentile(d, 2.5),
                     "ci_hi": np.percentile(d, 97.5), "p_two_sided": p})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p_two_sided"])
    return df


def best_result(boot_root: Path, shift: str, model: str, tag: str, seeds, ev: str, metric: str,
                seed_draws: np.ndarray, rows: list[str] = ROWS) -> dict:
    """`best_vs_rest` for the CSF of `rows` with the lowest bootstrap mean against the other CSFs of `rows`."""
    a = load(boot_root, shift, model, tag, seeds, ev, metric)
    best = min(rows, key=lambda c: a[..., ROWS.index(c)].mean())
    return best_vs_rest(a, seed_draws, [best], [c for c in rows if c != best])


def significant_best(boot_root: Path, shift: str, model: str, tag: str, seeds, ev: str, metric: str,
                     seed_draws: np.ndarray, rows: list[str] = ROWS) -> str | None:
    """The CSF of `rows` with the lowest bootstrap mean if it beats every other CSF of `rows` (hierarchical bootstrap,
    Holm over len(rows) - 1 one-sided tests), else None."""
    r = best_result(boot_root, shift, model, tag, seeds, ev, metric, seed_draws, rows)
    return r["best"] if r["beats_all"] else None


def p_wilcoxon(d: np.ndarray) -> float:
    return 1.0 if not np.any(d) else float(wilcoxon(d, alternative="less").pvalue)


def fmt_p(p: float) -> str:
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shift", default="subclass")
    ap.add_argument("--metric", default="bal_augrc")
    ap.add_argument("--evals", nargs="+", default=["id", "combined"])
    ap.add_argument("--boot-root", type=Path, default=Path("outputs/bootstrap"))
    ap.add_argument("--draws", type=Path, default=None)  # default results/bootstrap/{shift}_draws.npz
    ap.add_argument("--embed-root", type=Path, default=Path("outputs/embeddings"))
    ap.add_argument("--models", nargs="+", default=[m for _, m, _ in MODELS])
    ap.add_argument("--maps", action="store_true")
    a = ap.parse_args()
    seed_draws = np.load(a.draws or Path(f"results/bootstrap/{a.shift}_draws.npz"))["seeds"]
    cols = columns(a.embed_root, a.shift, a.models)
    ts, non_ts = ["TS", "TS++"], [c for c in ROWS if c.removesuffix("++") != "TS"]
    mod = SHIFTS.get(a.shift, ("shift",))[0]
    label = {"id": "iid", "combined": mod}

    all_pairs, ts_rows, norm_rows, conv = [], [], [], []
    for head, model, tag, seeds in cols:
        for ev in a.evals:
            arr = load(a.boot_root, a.shift, model, tag, seeds, ev, a.metric)
            all_pairs.append(pairs(arr, seed_draws).assign(config=head, model=model, tag=tag, eval=ev))
            ts_rows.append({"config": head, "eval": ev, **best_vs_rest(arr, seed_draws, ts, non_ts)})
            norm_rows.append(norm_effect(arr, seed_draws).assign(config=head, eval=ev))
            for n in (500, 1000, arr.shape[1]):
                r = best_vs_rest(arr[:, :n], seed_draws, ts, non_ts)
                conv.append({"config": head, "eval": ev, "B": n, "best": r["best"], "diff": r["diff"],
                             "p_hier_holm": r["p_hier_holm"], "beats_all": r["beats_all"], "n_beaten": r["n_beaten"]})

    out = Path("results/bootstrap")
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(all_pairs, ignore_index=True).to_csv(out / f"{a.shift}_{a.metric}_pairs.csv", index=False)
    ts_df, norm_df, conv_df = pd.DataFrame(ts_rows), pd.concat(norm_rows, ignore_index=True), pd.DataFrame(conv)
    ts_df.to_csv(out / f"{a.shift}_{a.metric}_ts.csv", index=False)
    norm_df.to_csv(out / f"{a.shift}_{a.metric}_norm.csv", index=False)
    pd.set_option("display.width", 200)
    print("TS family vs strongest non-TS CSF (x100; hierarchical p Holm over 10 non-TS CSFs):")
    print(ts_df.round(4).to_string(index=False))
    print("\n++ minus raw (x100; two-sided hierarchical p, Holm over 6 CSFs):")
    print(norm_df.pivot(index="csf", columns=["config", "eval"], values="diff").round(2).to_string())
    print("significant (Holm < 0.05):", int((norm_df["p_holm"] < ALPHA).sum()), "/", len(norm_df),
          "| ++ better & significant:", int(((norm_df["p_holm"] < ALPHA) & (norm_df["diff"] < 0)).sum()))
    print("\nconvergence (first B draws):")
    print(conv_df.pivot(index=["config", "eval"], columns="B", values=["diff", "p_hier_holm", "n_beaten"]).round(4).to_string())

    # TS table
    tables = Path("results/tables")
    name = {"bal_augrc": "balanced AUGRC", "augrc": "AUGRC"}.get(a.metric, a.metric.replace("_", r"\_"))
    body = [r"Backbone & eval & best TS & strongest other & $\Delta$ [95\% CI] & $p_{\mathrm{hier}}$ & seeds & "
            r"$p_{\mathrm{W}}$ & beaten \\", r"\midrule"]
    for r in ts_rows:
        body.append(" & ".join([r["config"], label.get(r["eval"], r["eval"]), r["best"].replace("++", r"$^{++}$"),
                                r["comp"].replace("++", r"$^{++}$"),
                                f"{r['diff']:.2f} [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]",
                                (r"\textbf{%s}" if r["p_hier_holm"] < ALPHA else "%s") % fmt_p(r["p_hier_holm"]),
                                f"{r['seeds_better']}/{r['n_seeds']}", fmt_p(r["p_wilcoxon_holm"]),
                                f"{r['n_beaten']}/{r['n_rest']}"]) + r" \\")
    caption = (f"Best TS variant vs the strongest non-TS CSF by bootstrap-mean {name} (x100, {SHIFTS.get(a.shift, ('', a.shift))[1]}). "
               r"$\Delta<0$: TS better. CI and $p_{\mathrm{hier}}$ from a hierarchical bootstrap over seeds and test patients "
               r"(Holm over the 10 non-TS CSFs); seeds = seeds in which TS is better; $p_{\mathrm{W}}$ = one-sided Wilcoxon over "
               r"draws (Holm), which shrinks with the number of draws; beaten = non-TS CSFs significantly worse. "
               r"Linear-probe rows have one seed (test-set noise only).")
    L = [r"\begin{table}[htbp]", IND + r"\centering", IND + r"\footnotesize", IND + r"\resizebox{\linewidth}{!}{%",
         2 * IND + r"\begin{tabular}{ll|ll|rrrrr}", *(3 * IND + x for x in body), 2 * IND + r"\end{tabular}", IND + "}",
         IND + rf"\caption{{{caption}}}", r"\end{table}"]
    (tables / f"{a.shift}_{a.metric}_ts_sig.tex").write_text("\n".join(L) + "\n")

    # ++ vs raw table
    heads = [h for h, *_ in cols]
    e = len(a.evals)
    body = [" & " + " & ".join(rf"\multicolumn{{{e}}}{{c{'|' if j < len(heads) - 1 else ''}}}{{{h}}}"
                               for j, h in enumerate(heads)) + r" \\",
            " ".join(rf"\cmidrule(lr){{{e * j + 2}-{e * j + e + 1}}}" for j in range(len(heads))),
            "CSF & " + " & ".join([" & ".join(label.get(ev, ev) for ev in a.evals)] * len(heads)) + r" \\", r"\midrule"]
    idx = norm_df.set_index(["csf", "config", "eval"])
    for c in CSFS:
        cells = []
        for h in heads:
            for ev in a.evals:
                r = idx.loc[(c, h, ev)]
                cells.append(f"${r['diff']:+.2f}" + ("^{*}" if r["p_holm"] < ALPHA else "") + "$")
        body.append(f"{c} & " + " & ".join(cells) + r" \\")
    caption = (f"Normalised minus raw CSF ({name} x100, bootstrap mean; negative = $^{{++}}$ better), "
               f"{SHIFTS.get(a.shift, ('', a.shift))[1]}. $^*$: two-sided hierarchical bootstrap $p<0.05$ after Holm over the "
               f"{len(CSFS)} CSFs. The raw and $^{{++}}$ variants use different probes (raw vs L2-normalised embeddings).")
    L = [r"\begin{table}[htbp]", IND + r"\centering", IND + r"\footnotesize", IND + r"\setlength{\tabcolsep}{3pt}",
         IND + r"\resizebox{\linewidth}{!}{%", 2 * IND + r"\begin{tabular}{l|" + "|".join(["c" * e] * len(heads)) + "}",
         *(3 * IND + x for x in body), 2 * IND + r"\end{tabular}", IND + "}", IND + rf"\caption{{{caption}}}", r"\end{table}"]
    (tables / f"{a.shift}_{a.metric}_norm_sig.tex").write_text("\n".join(L) + "\n")
    print("\nwrote", tables / f"{a.shift}_{a.metric}_ts_sig.tex", tables / f"{a.shift}_{a.metric}_norm_sig.tex")

    if a.maps:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pairs_df = pd.concat(all_pairs, ignore_index=True)
        for ev in a.evals:
            fig, axes = plt.subplots(2, (len(heads) + 1) // 2, figsize=(3.2 * ((len(heads) + 1) // 2), 6.8))
            for ax, h in zip(axes.flat, heads):
                d = pairs_df[(pairs_df["config"] == h) & (pairs_df["eval"] == ev)]
                order = list(d.groupby("A")["diff"].mean().sort_values().index)  # best first
                sig = np.zeros((len(order), len(order)))
                for _, r in d.iterrows():
                    sig[order.index(r["A"]), order.index(r["B"])] = r["p_hier_holm"] < ALPHA
                ax.imshow(sig, cmap="Blues", vmin=0, vmax=1.4)
                ax.set_xticks(range(len(order)), order, rotation=90, fontsize=6)
                ax.set_yticks(range(len(order)), order, fontsize=6)
                ax.set_title(h.replace("$_{lp}$", " lp").replace("$_{ft}$", " ft"), fontsize=8)
            for ax in list(axes.flat)[len(heads):]:
                ax.axis("off")
            fig.suptitle(f"{a.shift} {label.get(ev, ev)}: row CSF significantly better than column "
                         f"({a.metric}, hierarchical bootstrap, Holm)", fontsize=9)
            fig.tight_layout()
            p = Path(f"results/figures/sig_map_{a.shift}_{a.metric}_{ev}.png")
            fig.savefig(p, dpi=200)
            print("wrote", p)


if __name__ == "__main__":
    main()
