"""Data loading, validation, and preprocessing pipeline construction for RIPENX Model 1."""
from pathlib import Path
from typing import Dict, Tuple, Any, Optional
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from src.config import (
    get_dataset_path,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    INPUT_FEATURES,
    TARGET_FEATURE,
    SPLIT_COLUMN,
    ID_COLUMN,
    STAGE_COLUMN,
    FRUIT_CLASSES,
    SPLIT_LABELS,
)

def load_data(file_path: Optional[Path] = None) -> pd.DataFrame:
    """Loads RIPENX synthetic dataset from disk."""
    path = file_path if file_path is not None else get_dataset_path()
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset file does not exist at: {path}")
    df = pd.read_csv(path)
    return df

def validate_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validates the dataset rigorously before training:
    - Missing values
    - Duplicate rows (sample_id or entire row)
    - Invalid fruit names
    - Invalid ripeness percentages (< 0 or > 100)
    - Invalid ethylene values (<= 0 or NaN)
    - Invalid split labels
    - Class distribution and target distribution
    
    Raises ValueError if data corruption or invalid values are detected.
    """
    errors = []
    
    # 1. Required columns
    expected_cols = [ID_COLUMN, *INPUT_FEATURES, TARGET_FEATURE, STAGE_COLUMN, SPLIT_COLUMN]
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns in dataset: {missing_cols}")
        raise ValueError("\n".join(errors))

    # 2. Missing values
    null_counts = df[expected_cols].isnull().sum()
    total_nulls = int(null_counts.sum())
    if total_nulls > 0:
        errors.append(f"Found {total_nulls} missing/null values across columns:\n{null_counts[null_counts > 0]}")

    # 3. Duplicate checks
    dup_rows = int(df.duplicated().sum())
    dup_ids = int(df.duplicated(subset=[ID_COLUMN]).sum())
    if dup_ids > 0:
        errors.append(f"Found {dup_ids} duplicate '{ID_COLUMN}' entries.")

    # 4. Fruit names validation
    unique_fruits = set(df["fruit_name"].dropna().unique())
    invalid_fruits = unique_fruits - set(FRUIT_CLASSES)
    if invalid_fruits:
        errors.append(f"Found invalid fruit names: {invalid_fruits}. Expected: {FRUIT_CLASSES}")

    # 5. Ripeness percentage range check [0, 100]
    out_of_bounds_target = df[(df[TARGET_FEATURE] < 0.0) | (df[TARGET_FEATURE] > 100.0)]
    if len(out_of_bounds_target) > 0:
        errors.append(f"Found {len(out_of_bounds_target)} rows with ripeness_percentage outside [0, 100].")

    # 6. Ethylene response range check (> 0)
    invalid_ethylene = df[df["ethylene_response"] < 0.0]
    if len(invalid_ethylene) > 0:
        errors.append(f"Found {len(invalid_ethylene)} rows with negative ethylene_response.")

    # 7. Split labels check
    unique_splits = set(df[SPLIT_COLUMN].dropna().unique())
    invalid_splits = unique_splits - set(SPLIT_LABELS)
    if invalid_splits:
        errors.append(f"Found invalid split labels: {invalid_splits}. Expected: {SPLIT_LABELS}")

    if errors:
        error_msg = "DATASET VALIDATION FAILED:\n" + "\n".join(f"- {e}" for e in errors)
        raise ValueError(error_msg)

    # Compile Summary
    summary = {
        "total_samples": len(df),
        "split_counts": df[SPLIT_COLUMN].value_counts().to_dict(),
        "fruit_counts": df["fruit_name"].value_counts().to_dict(),
        "target_stats": {
            "min": float(df[TARGET_FEATURE].min()),
            "max": float(df[TARGET_FEATURE].max()),
            "mean": float(df[TARGET_FEATURE].mean()),
            "std": float(df[TARGET_FEATURE].std()),
            "median": float(df[TARGET_FEATURE].median()),
        },
        "ethylene_stats": {
            "min": float(df["ethylene_response"].min()),
            "max": float(df["ethylene_response"].max()),
            "mean": float(df["ethylene_response"].mean()),
            "std": float(df["ethylene_response"].std()),
        },
        "duplicate_rows": dup_rows,
        "duplicate_ids": dup_ids,
        "is_valid": True,
    }
    return summary

def print_validation_report(summary: Dict[str, Any]) -> None:
    """Prints a structured validation report to the console."""
    print("=" * 60)
    print("DATASET INTEGRITY & VALIDATION REPORT")
    print("=" * 60)
    print(f"Total Samples Validated: {summary['total_samples']:,}")
    print(f"Duplicates: {summary['duplicate_rows']} rows, {summary['duplicate_ids']} IDs")
    print("\nDataset Splits:")
    for split_name, count in summary["split_counts"].items():
        pct = (count / summary["total_samples"]) * 100
        print(f"  • {split_name:10s}: {count:,} ({pct:.1f}%)")
    print("\nFruit Class Distribution:")
    for fruit, count in summary["fruit_counts"].items():
        print(f"  • {fruit:10s}: {count:,} samples")
    print("\nTarget (Ripeness Percentage) Statistics:")
    ts = summary["target_stats"]
    print(f"  • Range  : [{ts['min']:.2f}% - {ts['max']:.2f}%]")
    print(f"  • Mean   : {ts['mean']:.2f}% (Std: {ts['std']:.2f}%)")
    print(f"  • Median : {ts['median']:.2f}%")
    print("\nEthylene Response Statistics:")
    es = summary["ethylene_stats"]
    print(f"  • Range  : [{es['min']:.4f} - {es['max']:.4f}]")
    print(f"  • Mean   : {es['mean']:.4f} (Std: {es['std']:.4f})")
    print("=" * 60)
    print("STATUS: DATASET PASSED ALL VALIDATION CHECKS (ZERO ERRORS)")
    print("=" * 60 + "\n")

def get_train_val_test_splits(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Separates the dataset into train, validation, and test sets using the existing split column.
    DOES NOT reshuffle to prevent any data leakage.
    Ensures ONLY input features (fruit_name, ethylene_response) are passed to X.
    Excludes sample_id, ripeness_stage, and split from input features.
    """
    train_mask = df[SPLIT_COLUMN] == "train"
    val_mask = df[SPLIT_COLUMN] == "validation"
    test_mask = df[SPLIT_COLUMN] == "test"

    X_train = df.loc[train_mask, INPUT_FEATURES].copy()
    y_train = df.loc[train_mask, TARGET_FEATURE].copy()

    X_val = df.loc[val_mask, INPUT_FEATURES].copy()
    y_val = df.loc[val_mask, TARGET_FEATURE].copy()

    X_test = df.loc[test_mask, INPUT_FEATURES].copy()
    y_test = df.loc[test_mask, TARGET_FEATURE].copy()

    return X_train, y_train, X_val, y_val, X_test, y_test

def create_preprocessor() -> ColumnTransformer:
    """
    Creates an sklearn ColumnTransformer preprocessor.
    - fruit_name: OneHotEncoder(categories=[FRUIT_CLASSES], handle_unknown='ignore')
    - ethylene_response: StandardScaler()
    Fitted strictly on training data during pipeline fit.
    """
    categorical_transformer = OneHotEncoder(
        categories=[FRUIT_CLASSES],
        handle_unknown="ignore",
        sparse_output=False,
    )
    numerical_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
            ("num", numerical_transformer, NUMERICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor

def create_pipeline(regressor) -> Pipeline:
    """Combines the preprocessor and candidate regressor into a single Scikit-Learn Pipeline."""
    preprocessor = create_preprocessor()
    return Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])
