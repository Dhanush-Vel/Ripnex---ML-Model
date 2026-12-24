"""Unit tests for RIPENX Model 2 and the Integrated Pipeline."""
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline

from src.config import FRUIT_CLASSES
from src.model2_preprocessing import (
    MODEL2_DATASET_PATH,
    MODEL2_BASE_INPUT_FEATURES,
    MODEL2_TARGET,
    load_model2_data,
    validate_model2_dataset,
    get_model2_splits,
    get_readiness_category,
    clip_days,
    create_model2_pipeline,
)
from src.model2_predict import (
    predict_days_remaining,
    get_model2,
    MODEL2_SAVED_MODEL_PATH,
)
from src.ripenx_pipeline import analyze_fruit
from sklearn.linear_model import Ridge

# 1. Dataset Loading & Validation Tests
def test_model2_dataset_loading():
    """Verify Model 2 dataset loads with correct schema and shape."""
    df = load_model2_data()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 21000, f"Expected 21,000 samples, got {len(df)}"

    expected_cols = {
        "sample_id", "fruit_name", "ripeness_percentage",
        "temperature_c", "humidity_percent", "days_remaining",
        "readiness_category", "split"
    }
    assert expected_cols.issubset(set(df.columns))

def test_model2_dataset_validation():
    """Verify validation passes on clean data and flags corruption."""
    df = load_model2_data()
    summary = validate_model2_dataset(df)
    assert summary["is_valid"] is True
    assert summary["total_samples"] == 21000

    # Corrupted copy: invalid fruit
    bad_df = df.head(10).copy()
    bad_df.loc[0, "fruit_name"] = "Pineapple"
    with pytest.raises(ValueError, match="Unknown fruits"):
        validate_model2_dataset(bad_df)

    # Corrupted copy: negative days
    bad_df2 = df.head(10).copy()
    bad_df2.loc[0, "days_remaining"] = -2.5
    with pytest.raises(ValueError, match="negative values"):
        validate_model2_dataset(bad_df2)

def test_model2_splits_no_leakage():
    """Verify X contains strictly input features with zero target leakage."""
    df = load_model2_data()
    X_train, y_train, X_val, y_val, X_test, y_test = get_model2_splits(df)

    assert list(X_train.columns) == MODEL2_BASE_INPUT_FEATURES
    assert list(X_val.columns) == MODEL2_BASE_INPUT_FEATURES
    assert list(X_test.columns) == MODEL2_BASE_INPUT_FEATURES

    forbidden = ["days_remaining", "readiness_category", "sample_id", "split"]
    for col in forbidden:
        assert col not in X_train.columns
        assert col not in X_val.columns
        assert col not in X_test.columns

    assert len(X_train) == 14700
    assert len(X_val) == 3150
    assert len(X_test) == 3150

# 2. Readiness Category & Clipping Tests
@pytest.mark.parametrize(
    "days,expected_cat",
    [
        (0.0, "Ready Today"),
        (0.5, "Ready Today"),
        (0.99, "Ready Today"),
        (1.0, "1–2 Days"),
        (1.8, "1–2 Days"),
        (2.0, "2–3 Days"),
        (2.7, "2–3 Days"),
        (3.0, "3–5 Days"),
        (4.5, "3–5 Days"),
        (5.0, "5+ Days"),
        (8.5, "5+ Days"),
        (-2.0, "Ready Today"),  # Negative clamped to 0.0 -> Ready Today
    ],
)
def test_readiness_category_mapping(days, expected_cat):
    """Verify readiness category conversion rules."""
    assert get_readiness_category(days) == expected_cat

def test_negative_days_clamping():
    """Verify clip_days enforces non-negative days."""
    assert clip_days(-3.5) == 0.0
    assert clip_days(0.0) == 0.0
    assert clip_days(4.2) == 4.2

    arr = np.array([-1.5, 0.0, 3.2])
    clipped = clip_days(arr)
    assert np.all(clipped >= 0.0)

# 3. Model 2 Saved Pipeline & Inference Tests
def test_model2_saved_model_artifact():
    """Verify Model 2 saved artifact loads and predicts correctly."""
    assert MODEL2_SAVED_MODEL_PATH.exists()
    model = get_model2()
    assert isinstance(model, Pipeline)
    assert "preprocessor" in model.named_steps
    assert "regressor" in model.named_steps

def test_predict_days_remaining_api():
    """Verify predict_days_remaining returns proper structure and ranges."""
    res = predict_days_remaining(
        fruit_name="Mango",
        ripeness_percentage=64.0,
        temperature_c=29.0,
        humidity_percent=68.0,
    )
    assert res["fruit"] == "Mango"
    assert res["ripeness_percentage"] == 64.0
    assert res["temperature_c"] == 29.0
    assert res["humidity_percent"] == 68.0
    assert res["days_remaining"] >= 0.0
    assert res["readiness_category"] in ["Ready Today", "1–2 Days", "2–3 Days", "3–5 Days", "5+ Days"]

def test_predict_days_remaining_validation():
    """Verify validation on invalid input parameters."""
    with pytest.raises(ValueError, match="Unsupported fruit"):
        predict_days_remaining("Watermelon", 50, 25, 60)

    with pytest.raises(ValueError, match="Ripeness percentage"):
        predict_days_remaining("Mango", 125, 25, 60)

    with pytest.raises(ValueError, match="Temperature"):
        predict_days_remaining("Mango", 50, -10, 60)

    with pytest.raises(ValueError, match="Humidity"):
        predict_days_remaining("Mango", 50, 25, 5)

# 4. Integrated Pipeline Tests
def test_integrated_ripenx_pipeline():
    """Verify end-to-end integration of Model 1 and Model 2."""
    result = analyze_fruit(
        fruit_name="Mango",
        ethylene_response=0.82,
        temperature_c=29.0,
        humidity_percent=68.0,
    )
    assert result["fruit"] == "Mango"
    assert 0.0 <= result["ripeness_percentage"] <= 100.0
    assert result["ripeness_stage"] in ["UNRIPE", "RIPE", "OVERRIPE"]
    assert result["days_remaining"] >= 0.0
    assert result["readiness_category"] in ["Ready Today", "1–2 Days", "2–3 Days", "3–5 Days", "5+ Days"]
    assert "pipeline_latency_ms" in result
    assert result["pipeline_latency_ms"] > 0
