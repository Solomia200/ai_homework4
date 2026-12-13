"""Data loading and the fixed train/validation split.

All notebooks take the validation set from `load_split()`, so every experiment
is compared on exactly the same problems.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
VAL_IDS_PATH = ROOT / "splits" / "val_ids.csv"

SEED = 42
VAL_FRAC = 0.2

# Read as text: answers must stay exactly as written ("9/10", "17.7"), and hex
# ids such as "1e5000" would otherwise be parsed as numbers.
_DTYPES = {"id": str, "answer": str}


def load_train(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / "train.csv", dtype=_DTYPES)


def load_test(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / "test.csv", dtype=_DTYPES)


def make_split(train: pd.DataFrame, val_frac: float = VAL_FRAC, seed: int = SEED):
    """Split train into (train_part, val), stratified by skill."""
    train_part, val = train_test_split(
        train, test_size=val_frac, stratify=train["skill"], random_state=seed
    )
    return train_part.reset_index(drop=True), val.reset_index(drop=True)


def save_val_ids(val: pd.DataFrame, path: Path = VAL_IDS_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    val[["id"]].sort_values("id").to_csv(path, index=False)


def load_split(data_dir: Path = DATA_DIR, val_ids_path: Path = VAL_IDS_PATH):
    """Return (train_part, val) using the saved validation ids."""
    train = load_train(data_dir)
    val_ids = set(pd.read_csv(val_ids_path, dtype=str)["id"])
    is_val = train["id"].isin(val_ids)
    if is_val.sum() != len(val_ids):
        raise ValueError("Some validation ids are missing from train.csv")
    return (
        train[~is_val].reset_index(drop=True),
        train[is_val].reset_index(drop=True),
    )


def answer_format(answer: str) -> str:
    """Classify a canonical answer as int, decimal or fraction."""
    if "/" in answer:
        return "fraction"
    if "." in answer:
        return "decimal"
    return "int"
