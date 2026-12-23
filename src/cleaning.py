"""Data cleaning utilities."""
import pandas as pd

def remove_duplicates(df: pd.DataFrame):
    before = len(df)
    cleaned = df.drop_duplicates().reset_index(drop=True)
    return cleaned, before - len(cleaned)

def add_features(df: pd.DataFrame):
    """Create interpretable features without using the target."""
    result = df.copy()
    result["capital_net"] = result["capital_gain"].fillna(0) - result["capital_loss"].fillna(0)
    result["has_capital_activity"] = (
        (result["capital_gain"].fillna(0) > 0) |
        (result["capital_loss"].fillna(0) > 0)
    ).astype(int)
    result["age_group"] = pd.cut(
        result["age"],
        bins=[0, 25, 35, 45, 55, 65, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "56-65", "66+"],
        include_lowest=True
    ).astype("string")
    return result

def clip_outliers_iqr(train: pd.DataFrame, other: pd.DataFrame, columns):
    """Learn IQR limits from train only, then apply to both datasets."""
    train_out, other_out = train.copy(), other.copy()
    limits = {}
    for col in columns:
        q1, q3 = train_out[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        limits[col] = {"lower": float(low), "upper": float(high)}
        train_out[col] = train_out[col].clip(low, high)
        other_out[col] = other_out[col].clip(low, high)
    return train_out, other_out, limits
