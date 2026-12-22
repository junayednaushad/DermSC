import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

SPLITS = ("train", "val", "test")


def _check(fractions: tuple[float, float, float]) -> None:
    assert len(fractions) == 3 and abs(sum(fractions) - 1) < 1e-6, fractions


def stratified_split(keys: pd.Series, labels: pd.Series, fractions: tuple[float, float, float], seed: int) -> pd.DataFrame:
    """Nested stratified train/val/test split of unique `keys`; returns columns key, label, split (sorted by key)."""
    _check(fractions)
    df = pd.DataFrame({keys.name: keys.to_numpy(), labels.name: labels.to_numpy()})
    assert df[keys.name].is_unique
    rest, test = train_test_split(df, test_size=fractions[2], stratify=df[labels.name], random_state=seed)
    val_frac = fractions[1] / (fractions[0] + fractions[1])
    train, val = train_test_split(rest, test_size=val_frac, stratify=rest[labels.name], random_state=seed)
    out = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    return out.sort_values(keys.name).reset_index(drop=True)


def _fold(frac: float) -> int:
    k = round(1 / frac)
    assert abs(1 / k - frac) < 1e-6, f"fraction {frac} is not 1/k"
    return k


def grouped_split(df: pd.DataFrame, group_col: str, label_col: str, fractions: tuple[float, float, float], seed: int) -> pd.DataFrame:
    """Group-disjoint split stratified on the per-row label (tolerates singleton labels); one row per group."""
    _check(fractions)
    y, g = df[label_col].to_numpy(), df[group_col].to_numpy()
    val_frac = fractions[1] / (fractions[0] + fractions[1])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "The least populated class")  # singleton labels are expected
        rest_idx, test_idx = next(StratifiedGroupKFold(_fold(fractions[2]), shuffle=True, random_state=seed).split(df, y, g))
        rest = df.iloc[rest_idx]
        train_idx, val_idx = next(StratifiedGroupKFold(_fold(val_frac), shuffle=True, random_state=seed)
                                  .split(rest, rest[label_col].to_numpy(), rest[group_col].to_numpy()))
    split = pd.Series("test", index=df.index)
    split.iloc[rest_idx] = "train"
    split.loc[rest.index[val_idx]] = "val"
    out = pd.DataFrame({group_col: g, "split": split.to_numpy()}).drop_duplicates(group_col)
    assert out[group_col].is_unique
    return out.sort_values(group_col).reset_index(drop=True)


def grouped_holdout(df: pd.DataFrame, group_col: str, label_col: str, frac: float, seed: int) -> np.ndarray:
    """Row indices of a group-disjoint, label-stratified hold-out of ~`frac` of `df` (m of k folds, frac ~= m/k)."""
    r = Fraction(frac).limit_denominator(20)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "The least populated class")
        folds = StratifiedGroupKFold(r.denominator, shuffle=True, random_state=seed).split(df, df[label_col].to_numpy(), df[group_col].to_numpy())
        return np.sort(np.concatenate([held for _, held in list(folds)[: r.numerator]]))
