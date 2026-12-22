from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from dermsc.data.splits import SPLITS

META_COLS = ["Image_name", "Subject_ID", "Disease_label", "Main_class", "Sub_class", "fst", "mst", "Age", "Sex", "official_split", "path"]


def load_metadata(root: Path) -> pd.DataFrame:
    """One row per image with the official train/test membership; `fst` / `mst` are ints, -1 when missing."""
    root = Path(root)
    df = pd.read_csv(root / "METADATA" / "Skin_Metadata-1.csv")
    official = pd.concat(pd.read_csv(root / "METADATA" / f"{s}_split-1.csv", usecols=["Image_name"]).assign(official_split=s) for s in ("train", "test"))
    df = df.merge(official, on="Image_name", how="left")
    df["fst"] = df["Fitzpatrick"].str.extract(r"(\d)")[0].fillna(-1).astype(int)
    df["mst"] = df["Monk_skin_tone"].str.extract(r"(\d+)")[0].fillna(-1).astype(int)
    df["path"] = df["Image_name"].map(lambda n: str(root / "DATASET" / n))
    return df[META_COLS].sort_values("Image_name").reset_index(drop=True)


class DermaConIN(Dataset):
    def __init__(self, root: Path, split_file: Path, split: str | None, transform=None,
                 classes: tuple[str, ...] | None = None, label_col: str = "Disease_label"):
        assert split is None or split in SPLITS, split
        df = load_metadata(root).merge(pd.read_csv(split_file)[["Subject_ID", "split"]], on="Subject_ID", how="inner")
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
        return {"image": image, "label": self.class_to_idx[row[self.label_col]], "image_id": row["Image_name"],
                "subject_id": row["Subject_ID"], "fst": int(row["fst"])}

    def labels(self) -> torch.Tensor:
        return torch.tensor(self.df[self.label_col].map(self.class_to_idx).to_numpy())
