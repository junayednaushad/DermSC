from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig

from dermsc.data import derm12345, dermacon, fitz17k, milk10k
from dermsc.data.splits import grouped_split, stratified_split


def _split(cfg: DictConfig, fractions: tuple[float, float, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(split table, per-row frame with the split attached) for cfg.dataset."""
    d = cfg.dataset
    if d.name == "milk10k":
        df = milk10k.load_metadata(Path(d.root), tuple(d.drop_classes))
        split = milk10k.make_lesion_split(df, fractions, d.split_seed)
        return split, milk10k.attach_split(df, split)
    if d.name == "fitz17k":
        df = fitz17k.load_metadata(Path(d.root), tuple(d.drop_qc))
        split = stratified_split(df["md5hash"], df[d.label_col], fractions, d.split_seed)
        return split, df.merge(split[["md5hash", "split"]], on="md5hash")
    if d.name == "dermacon":
        df = dermacon.load_metadata(Path(d.root))
        split = grouped_split(df, d.group_col, d.label_col, fractions, d.split_seed)
        return split, df.merge(split, on=d.group_col)
    if d.name == "derm12345":
        df = derm12345.load_metadata(Path(d.root), d.min_test_images)
        split = derm12345.make_split(df, d.label_col, fractions, d.split_seed, d.group_col)
        return split, df.merge(split, on="image_id")
    raise NotImplementedError(d.name)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    out = Path(cfg.dataset.split_file)
    if out.exists() and not cfg.overwrite:
        raise SystemExit(f"{out} exists; pass overwrite=true to regenerate")
    split, df = _split(cfg, tuple(cfg.dataset.fractions))
    out.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(out, index=False)
    label = cfg.dataset.get("label_col", "label")
    table = pd.crosstab(df[label], df["split"])[["train", "val", "test"]]
    table.loc["total"] = table.sum()
    print(f"wrote {out} ({len(split)} rows, {len(df)} images, seed={cfg.dataset.split_seed})")
    print(table.to_string(max_rows=60))
    print((table.loc["total"] / table.loc["total"].sum()).round(3).to_string())


if __name__ == "__main__":
    main()
