"""Population shift: Fitzpatrick17k <-> DermaCon-IN on a harmonised label set."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from dermsc.data.dermacon import load_metadata as load_dermacon
from dermsc.data.fitz17k import load_metadata as load_fitz17k
from dermsc.data.splits import SPLITS

# harmonised condition -> (Fitzpatrick17k `label`s, DermaCon-IN `Disease_label`s)
MATCH = {
    "acne": (["acne", "acne vulgaris"], ["Acne", "Truncal Acne", "Acne Conglobata"]),
    "allergic contact dermatitis": (["allergic contact dermatitis"], ["Allergic Contact Dermatitis", "Contact Dermatitis"]),
    "eczema": (["eczema"], ["Eczema", "Atopic Dermatitis", "Disseminated Eczema", "Dry Discoid Eczema", "Ear Eczema"]),
    "psoriasis": (["psoriasis", "pustular psoriasis"],
                  ["Psoriasis", "Chronic plaque psoriasis", "Guttate Psoriasis", "Psoriasis Vulgaris",
                   "Palmar psoriasis", "Inverse psoriasis", "Pustular psoriasis"]),
    "lichen planus": (["lichen planus"], ["Lichen Planus", "Hypertrophic Lichen Planus", "Linear Lichen Planus", "Gutted Lichen Planus"]),
    "lichen simplex chronicus": (["lichen simplex", "neurodermatitis"], ["Lichen Simplex Chronicus", "Lichen simplex"]),
    "scabies": (["scabies"], ["Scabies", "Nodular Scabies", "Pustular Scabies"]),
    "folliculitis": (["folliculitis"], ["Folliculitis"]),
    "vitiligo": (["vitiligo"], ["Vitiligo"]),
    "urticaria": (["urticaria"], ["Urticaria"]),
    "seborrheic dermatitis": (["seborrheic dermatitis"], ["Seborrheic Dermatitis"]),
    "keloid": (["keloid"], ["Keloid"]),
    "photodermatoses": (["photodermatoses"], ["Photodermatitis", "Polymorphous Light Eruption", "Chronic actinic dermatitis",
                                             "Actinic Dermatitis", "Phytophotodermatitis"]),
    "prurigo nodularis": (["prurigo nodularis"], ["Prurigo nodularis"]),
    "autoimmune bullous disease": (["acquired autoimmune bullous diseaseherpes gestationis"],
                                   ["Pemphigus vulgaris", "Pemphigus foliaceus", "Bullous Pemphigoid", "Chronic Bullous Disease of Childhood"]),
    "cheilitis": (["cheilitis"], ["Cheilitis"]),
    "epidermolysis bullosa": (["epidermolysis bullosa"], ["Epidermolysis Bullosa", "Epidermolysis Bullosa Simplex"]),
    "nevocytic nevus": (["nevocytic nevus"], ["Nevocytic nevus"]),
    "fixed drug eruption": (["fixed eruptions"], ["Fixed Drug Eruption", "Bullous Fixed Drug Eruption"]),
    "hidradenitis": (["hidradenitis"], ["Hidradenitis"]),
    "lupus erythematosus": (["lupus erythematosus", "lupus subacute"],
                            ["Discoid Lupus Erythematosus", "SLE - Systemic lupus erythematosus-related syndrome"]),
    "milia": (["milia"], ["Milia"]),
    "epidermal nevus": (["epidermal nevus"], ["Epidermal nevus", "Inflammatory Linear Verrucous Epidermal Nevus"]),
    "basal cell carcinoma": (["basal cell carcinoma", "basal cell carcinoma morpheiform", "solid cystic basal cell carcinoma"], ["Basal Cell Carcinoma"]),
    "keratosis pilaris": (["keratosis pilaris"], ["Keratosis pilaris"]),
    "pityriasis rosea": (["pityriasis rosea"], ["Pityriasis rosea"]),
    "drug eruption": (["drug eruption"], ["Drug eruption", "Drug Rash"]),
    "port wine stain": (["port wine stain"], ["Port wine stain"]),
    "pityriasis lichenoides chronica": (["pityriasis lichenoides chronica"], ["Pityriasis lichenoides chronica"]),
    "scleroderma": (["scleroderma"], ["Scleroderma", "Morphea"]),
    "acanthosis nigricans": (["acanthosis nigricans"], ["Acanthosis nigricans"]),
    "seborrheic keratosis": (["seborrheic keratosis"], ["Seborrheic Keratosis"]),
    "striae": (["striae"], ["Striae"]),
    "lichen amyloidosis": (["lichen amyloidosis"], ["Cutaneous amyloidosis"]),
    "squamous cell carcinoma": (["squamous cell carcinoma"], ["Squamous Cell Carcinoma"]),
    "dariers disease": (["dariers disease"], ["Darier's disease"]),
    "pyogenic granuloma": (["pyogenic granuloma", "granuloma pyogenic"], ["Granuloma pyogenic"]),
    "sun damaged skin": (["sun damaged skin"], ["Sun damaged skin"]),
    "rosacea": (["rosacea"], ["Rosacea"]),
    "sarcoidosis": (["sarcoidosis"], ["Cutaneous sarcoidosis"]),
    "erythema annulare centrifugum": (["erythema annulare centrifigum"], ["Erythema Annulare Centrifugum"]),
    "paronychia": (["paronychia"], ["Paronychia"]),
    "melanoma": (["melanoma", "malignant melanoma", "superficial spreading melanoma ssm", "lentigo maligna"], ["Melanoma"]),
    "erythema multiforme": (["erythema multiforme"], ["Erythema multiforme"]),
    "granuloma annulare": (["granuloma annulare"], ["Granuloma annulare"]),
    "xanthoma": (["xanthomas"], ["Xanthoma", "Xanthelasma Palpebrarum"]),
    "dermatofibroma": (["dermatofibroma"], ["Dermatofibroma"]),
    "syringoma": (["syringoma"], ["Syringoma"]),
    "becker nevus": (["becker nevus"], ["Becker nevus"]),
    "mucous cyst": (["mucous cyst"], ["Mucus Cyst"]),
    "nevus sebaceous": (["nevus sebaceous of jadassohn"], ["Nevus sebaceous"]),
    "perioral dermatitis": (["perioral dermatitis"], ["Perioral dermatitis"]),
    "tick bite": (["tick bite"], ["Tick bite"]),
    "cutaneous larva migrans": (["nematode infection"], ["Cutaneous larva migrans"]),
}
SOURCES = ("fitz17k", "dermacon")
_LABEL_COL = {"fitz17k": "label", "dermacon": "Disease_label"}
_ID_COL = {"fitz17k": "md5hash", "dermacon": "Image_name"}
_SPLIT_KEY = {"fitz17k": "md5hash", "dermacon": "Subject_ID"}


def _label_map(side: int) -> dict[str, str]:
    m = {l: c for c, labels in MATCH.items() for l in labels[side]}
    assert len(m) == sum(len(labels[side]) for labels in MATCH.values()), "source label reused across conditions"
    return m


def harmonise(fitz_df: pd.DataFrame, dcon_df: pd.DataFrame, min_images: int) -> tuple[tuple[str, ...], pd.DataFrame, pd.DataFrame]:
    """Add a `condition` column to both frames and keep conditions with >= `min_images` images in each dataset."""
    frames = []
    for side, (df, col) in enumerate([(fitz_df, "label"), (dcon_df, "Disease_label")]):
        m = _label_map(side)
        assert set(m) <= set(df[col]), sorted(set(m) - set(df[col]))
        frames.append(df.assign(condition=df[col].map(m)).dropna(subset=["condition"]))
    counts = pd.concat([f["condition"].value_counts() for f in frames], axis=1).fillna(0)
    classes = tuple(sorted(counts.index[(counts >= min_images).all(axis=1)]))
    return classes, *[f[f["condition"].isin(classes)].reset_index(drop=True) for f in frames]


def load_matched(roots: dict[str, Path], min_images: int) -> tuple[tuple[str, ...], dict[str, pd.DataFrame]]:
    classes, fitz_df, dcon_df = harmonise(load_fitz17k(roots["fitz17k"]), load_dermacon(roots["dermacon"]), min_images)
    return classes, {"fitz17k": fitz_df, "dermacon": dcon_df}


class PopulationDataset(Dataset):
    """Images of one source restricted to the conditions shared by both sources; label indices are shared."""

    def __init__(self, source: str, roots: dict[str, Path], split_files: dict[str, Path], split: str | None,
                 min_images: int = 50, transform=None):
        assert source in SOURCES, source
        assert split is None or split in SPLITS, split
        self.classes, frames = load_matched(roots, min_images)
        key = _SPLIT_KEY[source]
        df = frames[source].merge(pd.read_csv(split_files[source])[[key, "split"]], on=key, how="inner")
        if split is not None:
            df = df[df["split"] == split]
        if source == "fitz17k":
            df = df.assign(subject_id="", fst=df["fitzpatrick_scale"])
        else:
            df = df.rename(columns={"Subject_ID": "subject_id"})
        self.df = df.rename(columns={_ID_COL[source]: "image_id"}).reset_index(drop=True)
        self.source = source
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        image = Image.open(row["path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return {"image": image, "label": self.class_to_idx[row["condition"]], "image_id": row["image_id"],
                "subject_id": row["subject_id"], "fst": int(row["fst"]), "source": self.source}

    def labels(self) -> torch.Tensor:
        return torch.tensor(self.df["condition"].map(self.class_to_idx).to_numpy())
