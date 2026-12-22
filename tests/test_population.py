from pathlib import Path

import pandas as pd

from dermsc.data import DermaConIN, Fitz17k, PopulationDataset, grouped_split, harmonise, stratified_split
from dermsc.data.dermacon import load_metadata as load_dermacon
from dermsc.data.fitz17k import load_metadata as load_fitz17k
from dermsc.data.transforms import CLIP_MEAN, CLIP_STD, ImageSpec, build_transform

ROOTS = {"fitz17k": Path("data/fitzpatrick17k"), "dermacon": Path("data/DermaCon-IN")}
SPLITS = {"fitz17k": Path("splits/fitz17k.csv"), "dermacon": Path("splits/dermacon.csv")}
FRACTIONS = (0.6, 0.15, 0.25)
KEPT = ("acne", "allergic contact dermatitis", "autoimmune bullous disease", "eczema", "lichen planus", "photodermatoses",
        "psoriasis", "scabies", "seborrheic dermatitis", "urticaria", "vitiligo")


def _fractions_ok(split: pd.Series, tol: float) -> bool:
    frac = split.value_counts(normalize=True)
    return all(abs(frac.get(s, 0) - f) < tol for s, f in zip(("train", "val", "test"), FRACTIONS))


def test_metadata():
    fitz, dcon = load_fitz17k(ROOTS["fitz17k"]), load_dermacon(ROOTS["dermacon"])
    assert len(fitz) == 16557 and fitz["md5hash"].is_unique and fitz["path"].map(lambda p: Path(p).exists()).all()
    assert "3 Wrongly labelled" not in set(fitz["qc"].dropna()) and set(fitz["fitzpatrick_scale"]) <= set(range(-1, 7))
    assert len(dcon) == 5450 and dcon["Subject_ID"].nunique() == 3002 and dcon["official_split"].notna().all()
    assert set(dcon["fst"]) <= {-1, 3, 4, 5, 6} and dcon["path"].map(lambda p: Path(p).exists()).all()


def test_split_files():
    fitz, dcon = load_fitz17k(ROOTS["fitz17k"]), load_dermacon(ROOTS["dermacon"])
    fs, ds = pd.read_csv(SPLITS["fitz17k"]), pd.read_csv(SPLITS["dermacon"])
    assert fs["md5hash"].is_unique and set(fs["md5hash"]) == set(fitz["md5hash"]) and _fractions_ok(fs["split"], 0.01)
    assert (pd.crosstab(fs["label"], fs["split"]) > 0).all().all()
    assert fs.equals(stratified_split(fitz["md5hash"], fitz["label"], FRACTIONS, 0)[fs.columns])
    assert ds["Subject_ID"].is_unique and set(ds["Subject_ID"]) == set(dcon["Subject_ID"])
    joined = dcon.merge(ds, on="Subject_ID")
    assert _fractions_ok(joined["split"], 0.02) and (joined.groupby("Subject_ID")["split"].nunique() == 1).all()
    assert ds.equals(grouped_split(dcon, "Subject_ID", "Disease_label", FRACTIONS, 0)[ds.columns])


def test_harmonise():
    classes, fitz, dcon = harmonise(load_fitz17k(ROOTS["fitz17k"]), load_dermacon(ROOTS["dermacon"]), 50)
    assert classes == KEPT and len(fitz) == 3544 and len(dcon) == 2096 and dcon["Subject_ID"].nunique() == 1121
    fitz = fitz.merge(pd.read_csv(SPLITS["fitz17k"]), on="md5hash")
    dcon = dcon.merge(pd.read_csv(SPLITS["dermacon"]), on="Subject_ID")
    for df in (fitz, dcon):
        assert (pd.crosstab(df["condition"], df["split"]) > 0).all().all()
    assert all(_fractions_ok(g["split"], 0.01) for _, g in fitz.groupby("condition"))
    # subject-grouped: only conditions with enough subjects can be close to the target fractions
    assert all(_fractions_ok(g["split"], 0.06) for _, g in dcon.groupby("condition") if g["Subject_ID"].nunique() >= 30)
    assert set(harmonise(load_fitz17k(ROOTS["fitz17k"]), load_dermacon(ROOTS["dermacon"]), 20)[0]) > set(KEPT)


def test_datasets():
    tf = build_transform(ImageSpec(224, CLIP_MEAN, CLIP_STD, "bicubic"), False)
    sizes = {"fitz17k": 3544, "dermacon": 2096}
    keys = None
    for source in sizes:
        full = PopulationDataset(source, ROOTS, SPLITS, None, 50, tf)
        parts = [PopulationDataset(source, ROOTS, SPLITS, s, 50) for s in ("train", "val", "test")]
        assert full.classes == KEPT and len(full) == sizes[source] == sum(map(len, parts))
        item = full[0]
        assert item["image"].shape == (3, 224, 224) and 0 <= item["label"] < len(KEPT) and item["source"] == source
        keys = keys or set(item)
        assert set(item) == keys and set(full.labels().tolist()) == set(range(len(KEPT)))
    f = Fitz17k(ROOTS["fitz17k"], SPLITS["fitz17k"], "val")
    d = DermaConIN(ROOTS["dermacon"], SPLITS["dermacon"], "test")
    assert len(f.classes) == 114 and {"image", "label", "image_id", "fst"} == set(f[0])
    assert len(d) == len(d.labels()) and {"image", "label", "image_id", "subject_id", "fst"} == set(d[0])


if __name__ == "__main__":
    for t in (test_metadata, test_split_files, test_harmonise, test_datasets):
        t()
        print(f"{t.__name__} ok")
