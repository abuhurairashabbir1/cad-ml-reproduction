"""Load the UCI Cleveland heart-disease data and apply the paper's preprocessing.

Steps (from Akella & Akella 2021, and the authors' R script):
  1. Read 303 rows, 14 columns.
  2. Drop rows with missing values ('?' in ca or thal) -> 297 rows.
  3. Binarise the target: hd = 1 if num > 0 else 0.
"""
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "processed.cleveland.data"

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope", "ca", "thal", "num",
]


def load_cleveland(path: Path = DATA_PATH) -> pd.DataFrame:
    raw = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
    n_raw = len(raw)
    clean = raw.dropna().reset_index(drop=True)
    clean["hd"] = (clean["num"] > 0).astype(int)
    clean = clean.drop(columns=["num"])
    print(f"Raw rows: {n_raw}")
    print(f"Rows with missing values dropped: {n_raw - len(clean)}")
    print(f"Rows after cleaning: {len(clean)}")
    print(f"Class counts (hd): {clean['hd'].value_counts().sort_index().to_dict()}")
    return clean


if __name__ == "__main__":
    df = load_cleveland()
    print(df.shape)
    print(df.dtypes.to_string())
