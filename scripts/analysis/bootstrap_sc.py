# Unit-level bootstrap of selective-classification metrics. The unit is the patient / subject / lesion (patient_id, subject_id,
# lesion_id; the image where the id is missing, e.g. Fitzpatrick17k). Draw b resamples the units of the ID test set and,
# independently, of the shifted test set (with replacement, all images of a drawn unit); with --paired (modality: both
# sets hold the same lesions) one draw is used for both, so a drawn lesion brings both of its images. The id eval uses the
# ID draw, combined (combined_{group} with shift.shifted.groups) adds the shifted draw (restricted to the group's
# fine labels), with the same class weighting as selective_classification.py (recomputed per draw). Draws are generated once
# from --boot-seed, saved to results/bootstrap/{shift}_draws.npz and reused by every run, space and CSF. A (B, n_seeds)
# seed resample for the hierarchical test (sc_significance.py) is stored alongside.
# Output: outputs/bootstrap/{shift}/{metric}.npz, one (B,) array per "model|tag|seed|eval|csf".
# --check compares the stored metrics.csv (right-Riemann AUGRC) with the trapezoidal full-set value before SC is rerun.
# Usage: python scripts/analysis/bootstrap_sc.py --shift subclass [--n-boot 2000] [--jobs 8] [--paired] [--check]
import argparse
import re
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from omegaconf import OmegaConf

from dermsc.eval import augrc, eval_weights
from dermsc.scorers import CSF_NAMES
from sc_latex_table import MODELS, columns

SETS = ("test_id", "test_shift")
SPACES = {"raw_balanced": "", "l2_balanced": "++"}
METRICS = {"bal_augrc": "balanced", "augrc": None}  # metric -> weighting
IMAGE_COLS, UNIT_COLS = ("image_id", "isic_id"), ("patient_id", "subject_id", "lesion_id")


def load_scores(sc_root: Path, shift: str, model: str, tag: str, seed: int, space: str) -> pd.DataFrame:
    """Scores of both test sets, sorted by (set, image); `_img` = image id, `_unit` = resampling unit."""
    d = pd.concat([pd.read_csv(sc_root / shift / model / f"seed{seed}" / tag / space / f"scores_{n}.csv") for n in SETS],
                  ignore_index=True)
    img = d[next(c for c in IMAGE_COLS if c in d)].astype(str)
    unit = next((c for c in UNIT_COLS if c in d), None)
    d["_img"], d["_unit"] = img, img if unit is None else d[unit].astype(object).fillna(img).astype(str)
    d["_unit_name"] = "image" if unit is None else np.where(d[unit].isna(), "image", unit.removesuffix("_id"))
    return d.sort_values(["set", "_img"], ignore_index=True)


def unit_rows(ref: pd.DataFrame) -> dict[str, list[np.ndarray]]:
    """Row indices of every unit (sorted unit ids) per set."""
    return {s: [g.to_numpy() for _, g in ref.index[ref["set"] == s].to_series().groupby(ref["_unit"])] for s in SETS}


def shift_groups(shift: str) -> dict[str, list[str]]:
    cfg = OmegaConf.load(Path("configs/shift") / f"{shift}.yaml")
    return {g: list(v) for g, v in (OmegaConf.select(cfg, "shifted.groups") or {}).items()}


def group_masks(ref: pd.DataFrame, groups: dict[str, list[str]], shift_fracs=()) -> dict[str, np.ndarray | None]:
    """Eval name -> mask of the shifted rows it uses (None = all). Each shift_frac f adds `{eval}_w{100 f}`: same rows,
    shifted set carrying f of the weight instead of half."""
    base = ({f"combined_{g}": ref["fine_label"].isin(v).to_numpy() for g, v in groups.items()} if groups
            else {"combined": None})
    return base | {f"{ev}_w{round(100 * f)}": m for ev, m in base.items() for f in shift_fracs}


def shift_frac(ev: str) -> float:
    m = re.search(r"_w(\d+)$", ev)
    return int(m.group(1)) / 100 if m else 0.5


def make_draws(path: Path, ref: pd.DataFrame, n_boot: int, boot_seed: int, n_seeds: int,
               paired: bool = False) -> dict[str, np.ndarray]:
    meta = {"image_id": ref["_img"].to_numpy(str),
            **{f"pid_{s}": np.unique(ref.loc[ref["set"] == s, "_unit"]).astype(str) for s in SETS}}
    if paired and not np.array_equal(meta["pid_test_id"], meta["pid_test_shift"]):
        raise SystemExit("--paired needs the same units in both test sets")
    if path.exists():
        z = dict(np.load(path))
        if (any(not np.array_equal(z[k], v) for k, v in meta.items())
                or (int(z["n_boot"]), int(z["boot_seed"]), bool(z.get("paired", False))) != (n_boot, boot_seed, paired)):
            raise SystemExit(f"{path} was made for other images / units / settings; move it away to regenerate")
        return z
    rng = np.random.default_rng(boot_seed)
    z = {**meta, "n_boot": np.array(n_boot), "boot_seed": np.array(boot_seed), "paired": np.array(paired),
         **{f"unit_{s}": np.array("/".join(sorted(set(ref.loc[ref["set"] == s, "_unit_name"])))) for s in SETS}}
    for s in SETS:
        z[s] = (z["test_id"].copy() if paired and s == "test_shift" else
                rng.integers(0, len(meta[f"pid_{s}"]), (n_boot, len(meta[f"pid_{s}"]))).astype(np.int32))
    z["seeds"] = rng.integers(0, n_seeds, (n_boot, n_seeds)).astype(np.int32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **z)
    return z


def draw_rows(z: dict, rows: dict[str, list[np.ndarray]], masks: dict[str, np.ndarray | None], b: int) -> dict[str, np.ndarray]:
    i = np.concatenate([rows["test_id"][p] for p in z["test_id"][b]])
    s = np.concatenate([rows["test_shift"][p] for p in z["test_shift"][b]])
    return {"id": i, **{ev: np.concatenate([i, s if m is None else s[m[s]]]) for ev, m in masks.items()}}


def full_rows(sh: np.ndarray, masks: dict[str, np.ndarray | None], ev: str) -> np.ndarray:
    if ev == "id":
        return np.flatnonzero(~sh)
    return np.flatnonzero(~sh | (sh if masks[ev] is None else sh & masks[ev]))


def run_one(sc_root: Path, shift: str, model: str, tag: str, seed: int, z: dict, rows: dict, masks: dict, check: bool):
    out, chk = {}, []
    evals = ["id", *masks]
    for space, suf in SPACES.items():
        d = load_scores(sc_root, shift, model, tag, seed, space)
        if not np.array_equal(d["_img"].to_numpy(str), z["image_id"]):
            raise SystemExit(f"{shift}/{model}/{tag}/seed{seed}/{space}: image set differs from the draws")
        y, k, sh = d["label"].to_numpy(), d["correct"].to_numpy(bool), (d["set"] == "test_shift").to_numpy()
        csfs = [c for c in d.columns if c.removesuffix("++") in CSF_NAMES]
        res = {(ev, c, m): np.empty(len(z["seeds"]), np.float32) for ev in evals for c in csfs for m in METRICS}
        for b in range(len(z["seeds"])):
            for ev, ix in draw_rows(z, rows, masks, b).items():
                for m, wt in METRICS.items():
                    w = eval_weights(y[ix], wt, None if ev == "id" else sh[ix], shift_frac=shift_frac(ev))
                    for c in csfs:
                        res[(ev, c, m)][b] = augrc(d[c].to_numpy()[ix], k[ix], w)
        out |= {(m, f"{model}|{tag}|{seed}|{ev}|{c}"): v for (ev, c, m), v in res.items()}
        if check:
            stored = pd.read_csv(sc_root / shift / model / f"seed{seed}" / tag / space / "metrics.csv")
            for ev in (e for e in evals if shift_frac(e) == 0.5):  # metrics.csv has the half/half evals only
                ix = full_rows(sh, masks, ev)
                w = eval_weights(y[ix], "balanced", None if ev == "id" else sh[ix])
                wn = w / w.sum()
                const = 0.5 * np.sum(wn ** 2 * ~k[ix])
                for c in csfs:
                    old = stored.loc[(stored["eval"] == ev) & (stored["csf"] == c), "bal_augrc"].iloc[0]
                    new = augrc(d[c].to_numpy()[ix], k[ix], w)
                    chk.append({"model": model, "tag": tag, "seed": seed, "eval": ev, "csf": c, "old": old, "new": new,
                                "resid": old - new - const, "ties": len(ix) - d[c].iloc[ix].nunique()})
    return out, chk


@lru_cache(maxsize=None)
def _npz(path: Path) -> dict[str, np.ndarray]:
    return dict(np.load(path))


def boot_values(boot_root: Path, shift: str, model: str, tag: str, seeds, csf: str, ev: str, metric: str) -> np.ndarray:
    """(n_seeds, B) bootstrap metric values x100."""
    z = _npz(Path(boot_root) / shift / f"{metric}.npz")
    keys = [f"{model}|{tag}|{s}|{ev}|{csf}" for s in seeds]
    missing = [k for k in keys if k not in z]
    if missing:
        raise SystemExit(f"missing bootstrap values {missing[:3]} in {boot_root}/{shift}/{metric}.npz")
    return np.stack([z[k] for k in keys]).astype(np.float64) * 100


def draws_info(z: dict) -> str:
    """Resampling design of a draws file, for captions and logs."""
    if bool(z.get("paired", False)):
        return f"{z['unit_test_id']}-level bootstrap (one draw for both test sets)"
    u = [str(z.get(f"unit_{s}", "patient")) for s in SETS]
    return f"{u[0]}-level bootstrap" if u[0] == u[1] else f"{u[0]}- (iid) / {u[1]}-level (shifted) bootstrap"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shift", default="subclass")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--n-seeds", type=int, default=5)  # size of the seed resample stored for the hierarchical test
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--sc-root", type=Path, default=Path("outputs/sc"))
    ap.add_argument("--embed-root", type=Path, default=Path("outputs/embeddings"))
    ap.add_argument("--out-root", type=Path, default=Path("outputs/bootstrap"))
    ap.add_argument("--draws", type=Path, default=None)  # default results/bootstrap/{shift}_draws.npz
    ap.add_argument("--models", nargs="+", default=[m for _, m, _ in MODELS])
    ap.add_argument("--paired", action="store_true")  # one unit draw for both sets (modality: same lesions)
    ap.add_argument("--shift-fracs", nargs="+", type=float, default=[])  # extra combined evals, shifted-set weight
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    t0 = time.time()

    runs = [(m, t, s) for _, m, t, seeds in columns(a.embed_root, a.shift, a.models) for s in seeds]
    ref = load_scores(a.sc_root, a.shift, *runs[0], "raw_balanced")
    rows, masks = unit_rows(ref), group_masks(ref, shift_groups(a.shift), a.shift_fracs)
    z = make_draws(a.draws or Path(f"results/bootstrap/{a.shift}_draws.npz"), ref, a.n_boot, a.boot_seed, a.n_seeds, a.paired)
    y, sh = ref["label"].to_numpy(), (ref["set"] == "test_shift").to_numpy()
    dropped = {ev: 0 for ev in ["id", *masks]}
    for b in range(a.n_boot):
        ix = draw_rows(z, rows, masks, b)
        for ev, i in ix.items():
            part = i if ev == "id" else i[len(ix["id"]):]  # the shifted rows of a combined eval
            full = full_rows(sh, masks, ev)
            dropped[ev] += len(np.unique(y[part])) < len(np.unique(y[full if ev == "id" else full[sh[full]]]))
    print(f"{len(runs)} runs x {len(SPACES)} spaces, B={a.n_boot}, {draws_info(z)}; units id/shift = "
          f"{len(z['pid_test_id'])}/{len(z['pid_test_shift'])}; draws missing a class (id / shifted part): {dropped}")

    results = Parallel(n_jobs=a.jobs, verbose=5)(
        delayed(run_one)(a.sc_root, a.shift, m, t, s, z, rows, masks, a.check) for m, t, s in runs)
    out_dir = a.out_root / a.shift
    out_dir.mkdir(parents=True, exist_ok=True)
    for metric in METRICS:
        np.savez_compressed(out_dir / f"{metric}.npz", **{k: v for r, _ in results for (m, k), v in r.items() if m == metric})
        print("saved", out_dir / f"{metric}.npz")
    if a.check:
        c = pd.DataFrame([row for _, chk in results for row in chk])
        c.to_csv(out_dir / "check_trapezoid.csv", index=False)
        tie_free = c[~c["csf"].str.match(r"(MSR|PE)")]
        print(f"check: max |old - new - const| over CSFs other than MSR / PE = {tie_free['resid'].abs().max():.2e} ({len(tie_free)} cells)")
        print("tie effect (old - new - const) x100 by CSF, mean / min / max:")
        print((c[c["ties"] > 0].groupby(["csf", "eval"])["resid"].agg(["mean", "min", "max"]) * 100).round(3).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
