"""Derm12345: sub-class shift (classifier on `main_class_1`) and new-class shift (classifier on `label`); held-out
`label`s form the shifted test set. Test = official test split, val is carved from the official train split by patient."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from dermsc.data.splits import SPLITS, grouped_holdout

LEVELS = ("super_class", "malignancy", "main_class_1", "main_class_2", "sub_class", "label")
META_COLS = ["image_id", "patient_id", "official_split", *LEVELS, "path"]
VIEWS = ("train", "shifted")


def load_metadata(root: Path, min_test_images: int = 0) -> pd.DataFrame:
    """Train + test metadata; labels with fewer than `min_test_images` official test images are dropped entirely."""
    root = Path(root)
    df = pd.concat(pd.read_csv(root / f"derm12345_metadata_{s}.csv", encoding="utf-8-sig") for s in ("train", "test"))
    df = df.rename(columns={"split": "official_split"})
    df["path"] = [str(root / s / l / f"{i}.jpg") for s, l, i in zip(df["official_split"], df["label"], df["image_id"])]
    n_test = df[df["official_split"] == "test"]["label"].value_counts()
    keep = n_test.index[n_test >= min_test_images]
    return df[df["label"].isin(keep)][META_COLS].sort_values("image_id").reset_index(drop=True)


def make_split(df: pd.DataFrame, label_col: str, fractions: tuple[float, float, float], seed: int, group_col: str = "patient_id") -> pd.DataFrame:
    """image_id -> split; test is the official test split, val a patient-disjoint stratified part of official train."""
    assert abs(sum(fractions) - 1) < 1e-6, fractions
    train = df[df["official_split"] == "train"].reset_index(drop=True)
    split = pd.Series("train", index=train.index)
    split.iloc[grouped_holdout(train, group_col, label_col, fractions[1] / (fractions[0] + fractions[1]), seed)] = "val"
    out = pd.concat([pd.DataFrame({"image_id": train["image_id"], "split": split}),
                     pd.DataFrame({"image_id": df.loc[df["official_split"] == "test", "image_id"], "split": "test"})])
    return out.sort_values("image_id").reset_index(drop=True)


class Derm12345(Dataset):
    """`view="train"`: images whose `label` is not held out, restricted to `split`. `view="shifted"`: every held-out image.
    `classes` are the in-distribution `label_col` values; held-out values outside them get indices >= len(classes)."""

    def __init__(self, root: Path, split_file: Path, split: str | None, label_col: str, holdout: tuple[str, ...] = (),
                 view: str = "train", transform=None, min_test_images: int = 0):
        assert split is None or split in SPLITS, split
        assert view in VIEWS, view
        assert label_col in LEVELS, label_col
        df = load_metadata(root, min_test_images).merge(pd.read_csv(split_file), on="image_id", how="inner")
        unknown = set(holdout) - set(df["label"])
        assert not unknown, f"held-out labels not in the dataset: {sorted(unknown)}"
        held = df["label"].isin(holdout)
        self.classes = tuple(sorted(df.loc[~held, label_col].unique()))
        self.holdout_classes = tuple(sorted(set(df.loc[held, label_col]) - set(self.classes)))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes + self.holdout_classes)}
        if view == "shifted":
            df = df[held]
        else:
            df = df[~held & ((df["split"] == split) if split is not None else True)]
        self.df = df.reset_index(drop=True)
        self.label_col = label_col
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        image = Image.open(row["path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return {"image": image, "label": self.class_to_idx[row[self.label_col]], "image_id": row["image_id"],
                "patient_id": row["patient_id"], "fine_label": row["label"], "broad_label": row["main_class_1"]}

    def labels(self) -> torch.Tensor:
        return torch.tensor(self.df[self.label_col].map(self.class_to_idx).to_numpy())
