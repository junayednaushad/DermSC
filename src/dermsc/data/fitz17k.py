from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from dermsc.data.splits import SPLITS

DEFAULT_DROP_QC = ("3 Wrongly labelled",)
META_COLS = ["md5hash", "label", "nine_partition_label", "three_partition_label", "fitzpatrick_scale", "fitzpatrick_centaur", "qc", "path"]


def load_metadata(root: Path, drop_qc: tuple[str, ...] = DEFAULT_DROP_QC) -> pd.DataFrame:
    """One row per image on disk, minus rows whose `qc` flag is in `drop_qc`; FST columns use -1 for unknown."""
    root = Path(root)
    df = pd.read_csv(root / "fitzpatrick17k.csv")
    df["path"] = df["md5hash"].map(lambda h: str(root / "images" / f"{h}.jpg"))
    df = df[df["path"].map(lambda p: Path(p).exists()) & ~df["qc"].isin(drop_qc)]
    return df[META_COLS].sort_values("md5hash").reset_index(drop=True)


class Fitz17k(Dataset):
    def __init__(self, root: Path, split_file: Path, split: str | None, transform=None,
                 classes: tuple[str, ...] | None = None, label_col: str = "label", drop_qc: tuple[str, ...] = DEFAULT_DROP_QC):
        assert split is None or split in SPLITS, split
        df = load_metadata(root, drop_qc).merge(pd.read_csv(split_file)[["md5hash", "split"]], on="md5hash", how="inner")
        if split is not None:
            df = df[df["split"] == split]
        self.df = df.reset_index(drop=True)
        self.label_col = label_col
        self.classes = tuple(classes) if classes is not None else tuple(sorted(self.df[label_col].unique()))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        image = Image.open(row["path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return {"image": image, "label": self.class_to_idx[row[self.label_col]], "image_id": row["md5hash"], "fst": int(row["fitzpatrick_scale"])}

    def labels(self) -> torch.Tensor:
        return torch.tensor(self.df[self.label_col].map(self.class_to_idx).to_numpy())
