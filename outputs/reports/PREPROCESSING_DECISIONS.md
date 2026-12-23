# Preprocessing Decisions Report

## Dataset overview
- Dataset: UCI Adult Census Income
- Raw training rows: 32,561
- Raw official test rows: 16,281
- Exact duplicate training rows removed: 24
- Training rows after duplicate removal: 32,537
- Official test rows: 16,281

## Decisions
- Missing values: `?` is interpreted as missing. Numeric values are median-imputed; categorical values are most-frequent-imputed.
- Duplicates: exact duplicates are removed from the training partition only. The official test data is preserved.
- Outliers: IQR limits are learned on training data and applied to both partitions.
- Encoding: one-hot encoding is used for categorical columns; unknown test categories are ignored.
- Scaling: StandardScaler is fitted on training numeric features and applied to test numeric features.
- Feature engineering: `capital_net`, `has_capital_activity`, and `age_group`.
- Feature selection: mutual-information SelectKBest retained 25 features.

## Leakage prevention
Imputation, scaling, outlier limits, encoding and feature selection are fitted using training data only. The official test data is transformed using those learned training parameters.
