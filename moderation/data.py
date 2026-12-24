"""Dataset loading and the reproducible split."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "dataset.tsv"
SEED = 42
N_SPLITS = 4  # test = 1 fold of 4, about 25%


def load_dataset(path: Path = DATASET) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, quoting=3)
    expected = {"id", "text", "label", "script"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"dataset is missing columns: {missing}")
    if df["id"].duplicated().any():
        raise ValueError("duplicate ids in dataset")
    return df


def groups(df: pd.DataFrame) -> pd.Series:
    """'fr-acc-01', 'ar-acc-01' and 'az-acc-01' are versions of one message: one group.

    Keeping a group on one side of a split stops the model from being tested on
    a translation of a training example (measured: about +0.13 macro F1 if ignored).
    """
    return df["id"].str.split("-", n=1).str[1]


def split(df: pd.DataFrame, seed: int = SEED):
    """Grouped, class-stratified hold-out split: returns (train, test)."""
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    tr_idx, te_idx = next(sgkf.split(df, df["label"], groups(df)))
    return df.iloc[tr_idx], df.iloc[te_idx]
