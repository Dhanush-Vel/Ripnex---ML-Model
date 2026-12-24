"""Comprehensive unit tests for RIPENX Model 1 ML pipeline."""
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline

from src.config import (
    FRUIT_CLASSES,
    STAGE_UNRIPE,
    STAGE_RIPE,
    STAGE_OVERRIPE,
    SAVED_MODEL_PATH,
    INPUT_FEATURES,
    TARGET_FEATURE,
)
from src.preprocessing import (
    load_data,
    validate_dataset,
    get_train_val_test_splits,
    create_preprocessor,
    create_pipeline,
)
from src.utils import get_ripeness_stage, clip_percentage, calculate_metrics
from src.predict import predict_ripeness, normalize_fruit_name, get_model
from sklearn.linear_model import LinearRegression

# 1. Dataset Loading Tests
def test_dataset_loading():
    """Verify that dataset loads successfully with expected schema and dimensions."""
    df = load_data()
    assert isinstance(df, pd.DataFrame), "Loaded object should be a pandas DataFrame"
    assert len(df) >= 20000, f"Expected ~21000 rows, got {len(df)}"
    
    expected_cols = {"sample_id", "fruit_name", "ethylene_response", "ripeness_percentage", "ripeness_stage", "split"}
    assert expected_cols.issubset(set(df.columns)), f"Missing required columns. Found: {df.columns}"

def test_dataset_validation():
    """Verify data validation passes on original dataset and fails on corrupted data."""
    df = load_data()
    summary = validate_dataset(df)
    assert summary["is_valid"] is True
    assert summary["duplicate_rows"] == 0

    # Corrupted copy test: invalid fruit
    corrupt_df = df.head(10).copy()
    corrupt_df.loc[0, "fruit_name"] = "Pineapple"
    with pytest.raises(ValueError, match="invalid fruit names"):
        validate_dataset(corrupt_df)

    # Corrupted copy test: out of bounds ripeness
    corrupt_df2 = df.head(10).copy()
    corrupt_df2.loc[0, "ripeness_percentage"] = 150.0
    with pytest.raises(ValueError, match="ripeness_percentage outside"):
        validate_dataset(corrupt_df2)

def test_data_splits_no_leakage():
    """Verify splits use split column without overlap and isolate feature columns."""
    df = load_data()
    X_train, y_train, X_val, y_val, X_test, y_test = get_train_val_test_splits(df)

    # Feature isolation: X must ONLY contain fruit_name and ethylene_response
    assert list(X_train.columns) == INPUT_FEATURES
    assert list(X_val.columns) == INPUT_FEATURES
    assert list(X_test.columns) == INPUT_FEATURES

    # Ensure no leakage of targets or split markers
    forbidden = ["ripeness_percentage", "ripeness_stage", "split", "sample_id"]
    for col in forbidden:
        assert col not in X_train.columns
        assert col not in X_val.columns
        assert col not in X_test.columns

    # Check sum of splits equals total dataset length
    assert len(X_train) + len(X_val) + len(X_test) == len(df)

# 2. Preprocessing Tests
def test_preprocessing_pipeline():
    """Verify that ColumnTransformer handles fruit names and ethylene scaling."""
    preprocessor = create_preprocessor()
    sample_df = pd.DataFrame({
        "fruit_name": ["Mango", "Banana", "Apple"],
        "ethylene_response": [0.82, 0.45, 1.10],
    })
    transformed = preprocessor.fit_transform(sample_df)
    
    # 6 one-hot columns (one for each fruit) + 1 scaled numeric column = 7 features
    assert transformed.shape == (3, 7)
    assert np.isfinite(transformed).all(), "Transformed output contains non-finite values"

def test_pipeline_creation_and_fit():
    """Verify an end-to-end sklearn Pipeline can be created and fitted."""
    pipe = create_pipeline(LinearRegression())
    assert isinstance(pipe, Pipeline)
    
    sample_X = pd.DataFrame({
        "fruit_name": ["Mango", "Banana", "Apple", "Orange", "Papaya", "Guava"],
        "ethylene_response": [0.82, 0.45, 1.10, 0.35, 1.40, 0.70],
    })
    sample_y = pd.Series([65.0, 30.0, 75.0, 25.0, 95.0, 55.0])
    
    pipe.fit(sample_X, sample_y)
    preds = pipe.predict(sample_X)
    assert len(preds) == 6

# 3. Ripeness Stage Conversion Tests
@pytest.mark.parametrize(
    "percentage,expected_stage",
    [
        (0.0, STAGE_UNRIPE),
        (25.5, STAGE_UNRIPE),
        (39.99, STAGE_UNRIPE),
        (40.0, STAGE_RIPE),
        (65.4, STAGE_RIPE),
        (79.99, STAGE_RIPE),
        (80.0, STAGE_OVERRIPE),
        (95.0, STAGE_OVERRIPE),
        (100.0, STAGE_OVERRIPE),
        (-10.0, STAGE_UNRIPE),    # Negative value clipped to 0.0 -> UNRIPE
        (120.0, STAGE_OVERRIPE),  # Over 100 clipped to 100.0 -> OVERRIPE
    ],
)
def test_ripeness_stage_conversion(percentage, expected_stage):
    """Verify strict threshold logic for ripeness stages."""
    assert get_ripeness_stage(percentage) == expected_stage

# 4. Clipping & Output Range Tests
def test_prediction_output_range():
    """Ensure clip_percentage strictly bounds predictions to [0, 100]."""
    test_vals = np.array([-15.0, 0.0, 45.6, 99.9, 100.0, 145.2])
    clipped = clip_percentage(test_vals)
    assert np.all(clipped >= 0.0)
    assert np.all(clipped <= 100.0)
    assert clipped[0] == 0.0
    assert clipped[-1] == 100.0

def test_metrics_calculation():
    """Verify metrics calculation logic."""
    y_true = np.array([20.0, 50.0, 80.0])
    y_pred = np.array([22.0, 48.0, 82.0])
    m = calculate_metrics(y_true, y_pred)
    assert m["mae"] == 2.0
    assert m["rmse"] == 2.0
    assert m["max_error"] == 2.0
    assert m["median_absolute_error"] == 2.0
    assert m["r2"] > 0.9

# 5. Model Loading and Inference Tests
def test_fruit_name_normalization():
    """Test fruit name validation and case insensitivity."""
    assert normalize_fruit_name("mango") == "Mango"
    assert normalize_fruit_name("BANANA") == "Banana"
    assert normalize_fruit_name("  Apple ") == "Apple"
    with pytest.raises(ValueError, match="Unsupported fruit"):
        normalize_fruit_name("Durian")

def test_predict_ripeness_function():
    """Verify predict_ripeness API outputs valid structure and values."""
    # Test with dummy model pipeline
    pipe = create_pipeline(LinearRegression())
    sample_X = pd.DataFrame({
        "fruit_name": ["Mango", "Banana", "Apple", "Orange", "Papaya", "Guava"],
        "ethylene_response": [0.8, 0.4, 0.9, 0.3, 1.2, 0.6],
    })
    sample_y = pd.Series([60.0, 30.0, 70.0, 20.0, 90.0, 50.0])
    pipe.fit(sample_X, sample_y)

    res = predict_ripeness("Mango", 0.82, model=pipe)
    assert res["fruit"] == "Mango"
    assert isinstance(res["ethylene_response"], float)
    assert 0.0 <= res["ripeness_percentage"] <= 100.0
    assert res["ripeness_stage"] in [STAGE_UNRIPE, STAGE_RIPE, STAGE_OVERRIPE]

def test_predict_ripeness_invalid_inputs():
    """Verify graceful handling and validation of invalid input arguments."""
    pipe = create_pipeline(LinearRegression())
    sample_X = pd.DataFrame({
        "fruit_name": ["Mango"], "ethylene_response": [0.5]
    })
    pipe.fit(sample_X, [50.0])

    with pytest.raises(ValueError, match="Unsupported fruit"):
        predict_ripeness("Watermelon", 0.5, model=pipe)

    with pytest.raises(ValueError, match="cannot be negative"):
        predict_ripeness("Mango", -0.5, model=pipe)

    with pytest.raises(ValueError, match="Must be a valid numeric"):
        predict_ripeness("Mango", "invalid_number", model=pipe)

# 6. Saved Model and Artifact Tests
def test_saved_model_loading_and_inference():
    """Verify that the saved model pipeline loads and predicts correctly."""
    assert SAVED_MODEL_PATH.exists(), f"Saved model pipeline not found at {SAVED_MODEL_PATH}"
    model = get_model()
    assert isinstance(model, Pipeline)
    assert "preprocessor" in model.named_steps
    assert "regressor" in model.named_steps

    # Test direct predict_ripeness using disk model
    res = predict_ripeness("Mango", 0.82)
    assert res["fruit"] == "Mango"
    assert res["ethylene_response"] == 0.82
    assert 0.0 <= res["ripeness_percentage"] <= 100.0
    assert res["ripeness_stage"] in [STAGE_UNRIPE, STAGE_RIPE, STAGE_OVERRIPE]

def test_artifacts_and_reports_generated():
    """Verify all required reports, metadata, and 6 figures were generated."""
    from src.config import (
        MODEL_METADATA_PATH,
        MODEL_COMPARISON_PATH,
        TEST_METRICS_PATH,
        PER_FRUIT_METRICS_PATH,
        FIGURES_DIR,
    )
    import json

    assert MODEL_METADATA_PATH.exists()
    assert MODEL_COMPARISON_PATH.exists()
    assert TEST_METRICS_PATH.exists()
    assert PER_FRUIT_METRICS_PATH.exists()

    with open(MODEL_METADATA_PATH, "r") as f:
        meta = json.load(f)
        assert meta["target"] == "ripeness_percentage"
        assert meta["features"] == ["fruit_name", "ethylene_response"]
        assert meta["data_type"] == "synthetic"
        assert "warning" in meta

    expected_figures = [
        "actual_vs_predicted.png",
        "residual_plot.png",
        "prediction_error_distribution.png",
        "ripeness_prediction_by_fruit.png",
        "model_comparison_chart.png",
        "ethylene_vs_ripeness_by_fruit.png",
    ]
    for fig_name in expected_figures:
        fig_path = FIGURES_DIR / fig_name
        assert fig_path.exists(), f"Expected figure {fig_name} was not found in {FIGURES_DIR}"
        assert fig_path.stat().st_size > 1000, f"Figure {fig_name} is empty or corrupted"
