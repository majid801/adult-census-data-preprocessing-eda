"""End-to-end preprocessing pipeline."""
from pathlib import Path
import json
import pandas as pd
from .data_loader import load_adult_files
from .understanding import profile_dataset
from .cleaning import remove_duplicates, add_features, clip_outliers_iqr
from .eda import run_eda
from .preprocessing import preprocess

def run_pipeline(project_root: Path):
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    reports_dir = project_root / "outputs" / "reports"
    charts_dir = project_root / "outputs" / "charts"
    for folder in (processed_dir, reports_dir, charts_dir):
        folder.mkdir(parents=True, exist_ok=True)

    train, test = load_adult_files(raw_dir)
    train_profile = profile_dataset(train, "train_raw", reports_dir)
    test_profile = profile_dataset(test, "test_raw", reports_dir)

    train, duplicates_removed = remove_duplicates(train)
    # Keep the official test split untouched for evaluation integrity.
    train = add_features(train)
    test = add_features(test)

    numeric_for_outliers = [
        "age", "fnlwgt", "education_num", "capital_gain",
        "capital_loss", "hours_per_week", "capital_net"
    ]
    train, test, outlier_limits = clip_outliers_iqr(
        train, test, numeric_for_outliers
    )

    # EDA is performed on the cleaned training data before encoding.
    run_eda(train, charts_dir)
    train.to_csv(processed_dir / "adult_train_cleaned.csv", index=False)
    test.to_csv(processed_dir / "adult_test_cleaned.csv", index=False)

    metadata = preprocess(train, test, processed_dir)
    report = {
        "dataset": "UCI Adult Census Income",
        "training_rows_raw": train_profile["rows"],
        "test_rows_raw": test_profile["rows"],
        "training_duplicates_removed": duplicates_removed,
        "missing_values_strategy": (
            "Missing categorical values are imputed with the most frequent "
            "category; missing numeric values are imputed with the median."
        ),
        "duplicate_strategy": "Exact duplicate rows removed from training data only.",
        "outlier_strategy": (
            "IQR bounds (Q1 - 1.5*IQR, Q3 + 1.5*IQR) learned on training data "
            "and applied to train and test numeric columns."
        ),
        "encoding_strategy": "One-hot encoding with unknown categories ignored.",
        "scaling_strategy": "StandardScaler fitted on training numeric features only.",
        "feature_engineering": [
            "capital_net = capital_gain - capital_loss",
            "has_capital_activity indicates non-zero capital gain or loss",
            "age_group derived from age bands"
        ],
        "feature_selection": "SelectKBest with mutual information; up to 25 features.",
        "outlier_limits": outlier_limits,
        "preprocessing_metadata": metadata,
    }
    (reports_dir / "preprocessing_decisions.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
