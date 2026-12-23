"""Generate exploratory data analysis charts and summary tables."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def run_eda(df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    numeric = df.select_dtypes(include="number")
    numeric.describe().T.to_csv(output_dir / "numeric_summary.csv")
    counts = df["income"].value_counts(dropna=False)
    counts.to_csv(output_dir / "income_distribution.csv")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(counts.index.astype(str), counts.values)
    ax.set_title("Income Class Distribution")
    ax.set_xlabel("Income")
    ax.set_ylabel("Record count")
    fig.tight_layout()
    fig.savefig(output_dir / "income_distribution.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, group in df.groupby("income", observed=False):
        ax.hist(group["age"].dropna(), bins=30, density=True, alpha=0.45,
                label=str(label))
    ax.set_title("Age Distribution by Income Class")
    ax.set_xlabel("Age")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "age_by_income.png", dpi=140)
    plt.close(fig)

    labels = list(df["income"].dropna().unique())
    values = [df.loc[df["income"] == label, "hours_per_week"].dropna().values
              for label in labels]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(values, tick_labels=[str(x) for x in labels])
    ax.set_title("Weekly Working Hours by Income Class")
    ax.set_xlabel("Income")
    ax.set_ylabel("Hours per week")
    fig.tight_layout()
    fig.savefig(output_dir / "hours_by_income.png", dpi=140)
    plt.close(fig)

    corr = numeric.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(corr.values, aspect="auto", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), labels=corr.columns, rotation=75, ha="right")
    ax.set_yticks(range(len(corr.index)), labels=corr.index)
    ax.set_title("Correlation Heatmap of Numeric Features")
    fig.colorbar(image, ax=ax, label="Correlation")
    fig.tight_layout()
    fig.savefig(output_dir / "numeric_correlation.png", dpi=140)
    plt.close(fig)
