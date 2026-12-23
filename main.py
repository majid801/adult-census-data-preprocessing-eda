"""Run Task 2 data preparation and EDA."""
from pathlib import Path
from src.pipeline import run_pipeline

def main():
    root = Path(__file__).resolve().parent
    print("=" * 65)
    print("TASK 2: REAL-WORLD DATA PREPROCESSING AND EDA")
    print("=" * 65)
    try:
        report = run_pipeline(root)
    except Exception as exc:
        print(f"\nPipeline failed: {exc}")
        raise
    print("\nPipeline completed successfully.")
    print(f"Training duplicate rows removed: {report['training_duplicates_removed']}")
    print(f"Processed training rows: {report['preprocessing_metadata']['train_rows']}")
    print(f"Processed test rows: {report['preprocessing_metadata']['test_rows']}")
    print(f"Selected features: {report['preprocessing_metadata']['selected_feature_count']}")
    print(f"\nCheck outputs in: {root / 'outputs'}")
    print(f"Processed datasets in: {root / 'data' / 'processed'}")

if __name__ == "__main__":
    main()
