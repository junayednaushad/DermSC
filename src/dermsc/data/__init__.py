from typing import Any

from torch.utils.data import Dataset

from dermsc.data.derm12345 import Derm12345
from dermsc.data.dermacon import DermaConIN
from dermsc.data.fitz17k import Fitz17k
from dermsc.data.milk10k import MILK10k, attach_split, lesion_pairs, load_metadata, make_lesion_split
from dermsc.data.population import MATCH, PopulationDataset, harmonise, load_matched
from dermsc.data.splits import grouped_holdout, grouped_split, stratified_split
from dermsc.data.transforms import ImageSpec, build_transform, denormalize

# name -> (split, view); a view is a key of cfg.shift ("train" = in-distribution, "shifted" = OOD).
EMBED_SETS = {"train": ("train", "train"), "val": ("val", "train"), "test_id": ("test", "train"), "test_shift": ("test", "shifted")}


def _milk10k(cfg: Any, spec: ImageSpec, split: str, view: str, train: bool) -> Dataset:
    return MILK10k(
        cfg.dataset.root, cfg.dataset.split_file, split,
        image_type=cfg.shift[view].image_type, transform=build_transform(spec, train),
        drop_classes=tuple(cfg.dataset.drop_classes),
    )


def _population(cfg: Any, spec: ImageSpec, split: str, view: str, train: bool) -> Dataset:
    v = cfg.shift[view]  # `split: all` on a view uses every image of that source (the whole shifted dataset)
    return PopulationDataset(
        v.source, {s: cfg.dataset[s].root for s in cfg.dataset.sources}, {s: cfg.dataset[s].split_file for s in cfg.dataset.sources},
        None if v.get("split") == "all" else split, cfg.dataset.min_images, build_transform(spec, train),
    )


def _derm12345(cfg: Any, spec: ImageSpec, split: str, view: str, train: bool) -> Dataset:
    d = cfg.dataset  # the shifted view is every image of the held-out labels, whatever its split
    return Derm12345(d.root, d.split_file, split, d.label_col, tuple(cfg.shift.shifted.holdout), view,
                     build_transform(spec, train), d.min_test_images)


_REGISTRY = {"milk10k": _milk10k, "population": _population, "derm12345": _derm12345}


def build_dataset(cfg: Any, spec: ImageSpec, split: str, view: str = "train", train: bool = False) -> Dataset:
    """Dataset for `split` of the `view` ("train" / "shifted") defined by `cfg.shift`; `train` selects the augmenting transform."""
    return _REGISTRY[cfg.dataset.name](cfg, spec, split, view, train)


def build_datasets(cfg: Any, spec: ImageSpec) -> tuple[Dataset, Dataset]:
    """(train, val) datasets of the in-distribution view."""
    return build_dataset(cfg, spec, "train", "train", train=True), build_dataset(cfg, spec, "val", "train", train=False)


__all__ = [
    "MILK10k", "load_metadata", "make_lesion_split", "attach_split", "lesion_pairs",
    "Fitz17k", "DermaConIN", "PopulationDataset", "MATCH", "harmonise", "load_matched", "Derm12345",
    "stratified_split", "grouped_split", "grouped_holdout",
    "ImageSpec", "build_transform", "denormalize", "EMBED_SETS", "build_dataset", "build_datasets",
]
