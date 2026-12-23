"""Leakage-aware encoding, imputation, scaling and feature selection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "income"

def build_preprocessor(X: pd.DataFrame):
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformer = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_cols),
        ("categorical", categorical_pipe, categorical_cols),
    ], remainder="drop", verbose_feature_names_out=False)
    return transformer, numeric_cols, categorical_cols

def preprocess(train: pd.DataFrame, test: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    y_train = train[TARGET].astype(str).str.strip()
    y_test = test[TARGET].astype(str).str.strip()
    X_train = train.drop(columns=[TARGET]).copy()
    X_test = test.drop(columns=[TARGET]).copy()
    # scikit-learn imputers expect conventional NumPy NaN values, not pd.NA.
    for frame in (X_train, X_test):
        for col in frame.select_dtypes(include=["object", "string"]).columns:
            frame[col] = frame[col].astype(object).where(frame[col].notna(), np.nan)

    transformer, numeric_cols, categorical_cols = build_preprocessor(X_train)
    X_train_t = transformer.fit_transform(X_train)
    X_test_t = transformer.transform(X_test)

    feature_names = transformer.get_feature_names_out()
    k = min(25, X_train_t.shape[1])
    selector = SelectKBest(score_func=mutual_info_classif, k=k)
    X_train_selected = selector.fit_transform(X_train_t, y_train)
    X_test_selected = selector.transform(X_test_t)
    selected_names = feature_names[selector.get_support()].tolist()

    pd.DataFrame(X_train_selected, columns=selected_names).assign(
        income=y_train.reset_index(drop=True)
    ).to_csv(output_dir / "adult_train_processed.csv", index=False)
    pd.DataFrame(X_test_selected, columns=selected_names).assign(
        income=y_test.reset_index(drop=True)
    ).to_csv(output_dir / "adult_test_processed.csv", index=False)

    pd.DataFrame({"feature": feature_names,
                  "selected": selector.get_support(),
                  "mutual_information_score": selector.scores_}).sort_values(
                      "mutual_information_score", ascending=False
                  ).to_csv(output_dir / "feature_selection_report.csv", index=False)

    metadata = {
        "numeric_features_before_encoding": numeric_cols,
        "categorical_features_before_encoding": categorical_cols,
        "encoded_feature_count": int(X_train_t.shape[1]),
        "selected_feature_count": int(X_train_selected.shape[1]),
        "selected_features": selected_names,
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "target": TARGET,
    }
    (output_dir / "preprocessing_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata
