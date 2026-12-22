from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from dermsc.data.milk10k import CLASSES, MILK10k, attach_split, lesion_pairs, load_metadata, make_lesion_split
from dermsc.data.transforms import CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD, ImageSpec, build_transform, denormalize

ROOT, SPLIT = Path("data/milk10k"), Path("splits/milk10k.csv")
SPECS = {
    "vit_b16": ImageSpec(224, (0.5,) * 3, (0.5,) * 3),
    "resnet50": ImageSpec(224, IMAGENET_MEAN, IMAGENET_STD),
    "dinov3_vitb16": ImageSpec(224, IMAGENET_MEAN, IMAGENET_STD),
    "medsiglip_448": ImageSpec(448, (0.5,) * 3, (0.5,) * 3, "bicubic"),
    "dermlip_vitb16": ImageSpec(224, CLIP_MEAN, CLIP_STD, "bicubic"),
}


def test_metadata():
    df = load_metadata(ROOT)
    assert len(df) == 10462 and df["lesion_id"].nunique() == 5231
    assert "MAL_OTH" not in set(df["label"]) and set(df["label"]) == set(CLASSES)
    assert (df.groupby("lesion_id")["image_type"].nunique() == 2).all()
    pairs = lesion_pairs(df)
    assert len(pairs) == 5231 and {"lesion_id", "label", "clinical_path", "dermoscopic_path"} <= set(pairs.columns)
    assert pairs[["clinical_path", "dermoscopic_path"]].notna().all().all()


def test_split_file():
    df, split = load_metadata(ROOT), pd.read_csv(SPLIT)
    assert len(split) == 5231 and split["lesion_id"].is_unique
    assert set(split["lesion_id"]) == set(df["lesion_id"])
    frac = split["split"].value_counts(normalize=True)
    assert abs(frac["train"] - 0.6) < 0.01 and abs(frac["val"] - 0.15) < 0.01 and abs(frac["test"] - 0.25) < 0.01
    assert (pd.crosstab(split["label"], split["split"]) > 0).all().all()
    joined = attach_split(df, split)
    assert (joined.groupby("lesion_id")["split"].nunique() == 1).all()
    regen = make_lesion_split(df, (0.6, 0.15, 0.25), 0)
    assert regen.equals(split[regen.columns])


def test_dataset():
    n = 0
    for split in ("train", "val", "test"):
        for it in ("dermoscopic", "clinical: close-up"):
            n += len(MILK10k(ROOT, SPLIT, split, it))
    assert n == 10462
    ds = MILK10k(ROOT, SPLIT, "val", "dermoscopic", transform=build_transform(SPECS["vit_b16"], train=False))
    item = ds[0]
    assert item["image"].shape == (3, 224, 224) and 0 <= item["label"] < len(CLASSES)
    assert set(ds.df["image_type"]) == {"dermoscopic"}


def test_transforms():
    img = Image.open(load_metadata(ROOT)["path"].iloc[0]).convert("RGB")
    assert img.size == (600, 450)
    for spec in SPECS.values():
        for train in (False, True):
            x = build_transform(spec, train)(img)
            assert x.shape == (3, spec.size, spec.size) and x.dtype == torch.float32, (spec, train)
        assert denormalize(x, spec).shape == (spec.size, spec.size, 3)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
