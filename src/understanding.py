"""Dataset profiling and data-quality summaries."""
from pathlib import Path
import pandas as pd

def profile_dataset(df: pd.DataFrame, name: str, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset": name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
    }
    pd.DataFrame({"dtype": df.dtypes.astype(str),
                  "missing_count": df.isna().sum(),
                  "missing_percent": (df.isna().mean() * 100).round(2),
                  "unique_values": df.nunique(dropna=True)}).to_csv(
                      output_dir / f"{name}_column_profile.csv"
                  )
    pd.DataFrame([summary]).to_csv(output_dir / f"{name}_overview.csv", index=False)
    return summary
