"""Data loading, validation, and preprocessing pipeline for RIPENX Model 2.

Model 2 Predicts: Remaining Ripening Days (days_remaining)
Inputs: Fruit Name, Ripeness Percentage, Temperature, Humidity
"""
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline

from src.config import BASE_DIR, DATA_DIR, FRUIT_CLASSES

MODEL2_DATASET_PATH = DATA_DIR / "model2_synthetic_dataset.csv"

# Model 2 Base Features
MODEL2_CATEGORICAL_FEATURES = ["fruit_name"]
MODEL2_NUMERICAL_FEATURES = ["ripeness_percentage", "temperature_c", "humidity_percent"]
MODEL2_BASE_INPUT_FEATURES = MODEL2_CATEGORICAL_FEATURES + MODEL2_NUMERICAL_FEATURES
MODEL2_TARGET = "days_remaining"
MODEL2_CATEGORY = "readiness_category"
MODEL2_SPLIT = "split"
MODEL2_ID = "sample_id"

def get_readiness_category(days_remaining: float) -> str:
    """
    Converts numerical days remaining to user-friendly readiness category:
    - 0–1 day  -> Ready Today
    - 1–2 days -> 1–2 Days
    - 2–3 days -> 2–3 Days
    - 3–5 days -> 3–5 Days
    - 5+ days  -> 5+ Days
    """
    d = max(0.0, float(days_remaining))
    if d < 1.0:
        return "Ready Today"
    elif d < 2.0:
        return "1–2 Days"
    elif d < 3.0:
        return "2–3 Days"
    elif d < 5.0:
        return "3–5 Days"
    else:
        return "5+ Days"

def clip_days(days: Any) -> Any:
    """Clamps predicted days to strictly non-negative values."""
    if isinstance(days, (int, float, np.floating, np.integer)):
        return max(0.0, float(days))
    return np.clip(np.asarray(days, dtype=float), 0.0, None)

def load_model2_data(file_path: Optional[Path] = None) -> pd.DataFrame:
    """Loads Model 2 synthetic dataset from disk."""
    path = file_path if file_path is not None else MODEL2_DATASET_PATH
    if not Path(path).exists():
        raise FileNotFoundError(f"Model 2 dataset not found at {path}")
    return pd.read_csv(path)

def validate_model2_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validates Model 2 dataset schema, ranges, missing values, and integrity.
    Raises ValueError on fatal schema violations or corrupt rows.
    """
    errors = []
    expected_cols = [
        MODEL2_ID,
        *MODEL2_BASE_INPUT_FEATURES,
        MODEL2_TARGET,
        MODEL2_CATEGORY,
        MODEL2_SPLIT,
    ]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {missing}")
        raise ValueError("\n".join(errors))

    # Missing values
    null_counts = df[expected_cols].isnull().sum()
    if int(null_counts.sum()) > 0:
        errors.append(f"Found missing values:\n{null_counts[null_counts > 0]}")

    # Duplicates
    dup_ids = int(df.duplicated(subset=[MODEL2_ID]).sum())
    if dup_ids > 0:
        errors.append(f"Found {dup_ids} duplicate sample_ids")

    # Fruit names
    unknown_fruits = set(df["fruit_name"].dropna().unique()) - set(FRUIT_CLASSES)
    if unknown_fruits:
        errors.append(f"Unknown fruits: {unknown_fruits}")

    # Numeric ranges
    if (df["ripeness_percentage"] < 0.0).any() or (df["ripeness_percentage"] > 100.0).any():
        errors.append("ripeness_percentage contains out-of-bounds values [0, 100]")
    if (df["temperature_c"] < 10.0).any() or (df["temperature_c"] > 45.0).any():
        errors.append("temperature_c contains out-of-bounds values [10, 45]")
    if (df["humidity_percent"] < 20.0).any() or (df["humidity_percent"] > 100.0).any():
        errors.append("humidity_percent contains out-of-bounds values [20, 100]")
    if (df["days_remaining"] < 0.0).any():
        errors.append("days_remaining contains negative values")

    # Splits
    valid_splits = {"train", "validation", "test"}
    unknown_splits = set(df["split"].dropna().unique()) - valid_splits
    if unknown_splits:
        errors.append(f"Unknown split labels: {unknown_splits}")

    if errors:
        raise ValueError("MODEL 2 DATASET VALIDATION FAILED:\n" + "\n".join(f"- {e}" for e in errors))

    summary = {
        "total_samples": len(df),
        "split_counts": df["split"].value_counts().to_dict(),
        "fruit_counts": df["fruit_name"].value_counts().to_dict(),
        "days_remaining_stats": {
            "min": float(df["days_remaining"].min()),
            "max": float(df["days_remaining"].max()),
            "mean": float(df["days_remaining"].mean()),
            "std": float(df["days_remaining"].std()),
            "median": float(df["days_remaining"].median()),
        },
        "is_valid": True,
    }
    return summary

def get_model2_splits(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Separates dataset into train, val, test using the split column.
    Ensures ZERO target leakage (X contains strictly input features).
    """
    train_mask = df[MODEL2_SPLIT] == "train"
    val_mask = df[MODEL2_SPLIT] == "validation"
    test_mask = df[MODEL2_SPLIT] == "test"

    X_train = df.loc[train_mask, MODEL2_BASE_INPUT_FEATURES].copy()
    y_train = df.loc[train_mask, MODEL2_TARGET].copy()

    X_val = df.loc[val_mask, MODEL2_BASE_INPUT_FEATURES].copy()
    y_val = df.loc[val_mask, MODEL2_TARGET].copy()

    X_test = df.loc[test_mask, MODEL2_BASE_INPUT_FEATURES].copy()
    y_test = df.loc[test_mask, MODEL2_TARGET].copy()

    return X_train, y_train, X_val, y_val, X_test, y_test

def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes physically grounded derived features without target leakage:
    1. ripeness_deficit: (80.0 - ripeness) -> biological gap to ripe
    2. temp_deviation: (temperature - 22.0) -> Arrhenius shift from room standard
    3. temp_humidity_index: (temperature * (100 - humidity) / 100) -> vapor pressure deficit proxy
    """
    df_out = df.copy()
    r = df_out["ripeness_percentage"]
    t = df_out["temperature_c"]
    h = df_out["humidity_percent"]

    df_out["ripeness_deficit"] = np.maximum(0.0, 80.0 - r)
    df_out["temp_deviation"] = t - 22.0
    df_out["temp_humidity_index"] = t * (100.0 - h) / 100.0
    return df_out

def create_model2_preprocessor(enhanced: bool = False) -> ColumnTransformer:
    """
    Builds Scikit-Learn ColumnTransformer for Model 2.
    - Categorical: OneHotEncoder on fruit_name
    - Numerical: StandardScaler on continuous physical inputs
    """
    cat_transformer = OneHotEncoder(
        categories=[FRUIT_CLASSES],
        handle_unknown="ignore",
        sparse_output=False,
    )
    num_cols = MODEL2_NUMERICAL_FEATURES
    if enhanced:
        num_cols = num_cols + ["ripeness_deficit", "temp_deviation", "temp_humidity_index"]

    num_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", cat_transformer, MODEL2_CATEGORICAL_FEATURES),
            ("num", num_transformer, num_cols),
        ],
        remainder="drop",
    )
    return preprocessor

def create_model2_pipeline(regressor, enhanced: bool = False) -> Pipeline:
    """Constructs complete Scikit-Learn pipeline for Model 2."""
    if enhanced:
        return Pipeline([
            ("feature_engineering", FunctionTransformer(add_derived_features)),
            ("preprocessor", create_model2_preprocessor(enhanced=True)),
            ("regressor", regressor),
        ])
    else:
        return Pipeline([
            ("preprocessor", create_model2_preprocessor(enhanced=False)),
            ("regressor", regressor),
        ])
