"""Load the UCI Adult Census Income files."""
from pathlib import Path
import pandas as pd

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income",
]

def load_adult_files(raw_dir: Path):
    """Return the original training and test files as DataFrames."""
    train_path = raw_dir / "adult.data"
    test_path = raw_dir / "adult.test"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Expected adult.data and adult.test inside {raw_dir}"
        )

    train = pd.read_csv(
        train_path, names=COLUMNS, header=None, skipinitialspace=True,
        na_values="?", comment="|"
    )
    # adult.test starts with a descriptive comment line and labels end in a period.
    test = pd.read_csv(
        test_path, names=COLUMNS, header=None, skiprows=1,
        skipinitialspace=True, na_values="?", comment="|"
    )
    for frame in (train, test):
        frame["income"] = (
            frame["income"].astype("string").str.strip().str.rstrip(".")
        )
        for col in frame.select_dtypes(include=["object", "string"]).columns:
            frame[col] = frame[col].astype("string").str.strip()
    return train, test
