from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

ALL_CLASSES = ("AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF", "MAL_OTH", "MEL", "NV", "SCCKA", "VASC")
DEFAULT_DROP = ("MAL_OTH",)
CLASSES = tuple(c for c in ALL_CLASSES if c not in DEFAULT_DROP)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IMAGE_TYPES = ("dermoscopic", "clinical: close-up")
SPLITS = ("train", "val", "test")
META_COLS = [
    "isic_id", "lesion_id", "image_type", "label", "path", "diagnosis_1", "diagnosis_2", "diagnosis_3",
    "age_approx", "sex", "anatom_site_general", "image_manipulation",
]


def load_metadata(root: Path, drop_classes: tuple[str, ...] = DEFAULT_DROP) -> pd.DataFrame:
    """One row per image with a single-label `label` column derived from the one-hot ground truth."""
    root = Path(root)
    meta = pd.read_csv(root / "metadata.csv")
    gt = pd.read_csv(root / "supplements" / "training_gt.csv")
    gt["label"] = gt[list(ALL_CLASSES)].idxmax(axis=1)
    df = meta.merge(gt[["lesion_id", "label"]], on="lesion_id", how="inner")
    df = df[~df["label"].isin(drop_classes)].copy()
    df["path"] = df["isic_id"].map(lambda i: str(root / "images" / f"{i}.jpg"))
    return df[META_COLS].sort_values(["lesion_id", "image_type"]).reset_index(drop=True)


def make_lesion_split(df: pd.DataFrame, fractions: tuple[float, float, float], seed: int) -> pd.DataFrame:
    """Stratified lesion-level split; returns one row per lesion with columns lesion_id, label, split."""
    assert abs(sum(fractions) - 1) < 1e-6, fractions
    lesions = df.drop_duplicates("lesion_id")[["lesion_id", "label"]].reset_index(drop=True)
    rest, test = train_test_split(lesions, test_size=fractions[2], stratify=lesions["label"], random_state=seed)
    val_frac = fractions[1] / (fractions[0] + fractions[1])
    train, val = train_test_split(rest, test_size=val_frac, stratify=rest["label"], random_state=seed)
    out = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    return out.sort_values("lesion_id").reset_index(drop=True)


def attach_split(df: pd.DataFrame, split_df: pd.DataFrame) -> pd.DataFrame:
    return df.merge(split_df[["lesion_id", "split"]], on="lesion_id", how="inner")


def lesion_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """One row per lesion with `dermoscopic_path` and `clinical_path`."""
    wide = df.pivot(index="lesion_id", columns="image_type", values="path")
    wide.columns = ["clinical_path", "dermoscopic_path"]
    extra = df.drop_duplicates("lesion_id").set_index("lesion_id")[[c for c in df.columns if c not in ("lesion_id", "isic_id", "image_type", "path")]]
    return extra.join(wide).reset_index()


class MILK10k(Dataset):
    def __init__(
        self,
        root: Path,
        split_file: Path,
        split: str,
        image_type: str | None = None,
        transform=None,
        drop_classes: tuple[str, ...] = DEFAULT_DROP,
    ):
        assert split in SPLITS, split
        assert image_type is None or image_type in IMAGE_TYPES, image_type
        df = attach_split(load_metadata(root, drop_classes), pd.read_csv(split_file))
        df = df[df["split"] == split]
        if image_type is not None:
            df = df[df["image_type"] == image_type]
        self.df = df.reset_index(drop=True)
        self.classes = tuple(c for c in ALL_CLASSES if c not in drop_classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        image = Image.open(row["path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return {
            "image": image,
            "label": self.class_to_idx[row["label"]],
            "isic_id": row["isic_id"],
            "lesion_id": row["lesion_id"],
        }

    def labels(self) -> torch.Tensor:
        return torch.tensor(self.df["label"].map(self.class_to_idx).to_numpy())
