"""Training pipeline and model selection for RIPENX Model 1."""
from datetime import datetime
import json
import time
from typing import Dict, Any, Tuple
import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)

from src.config import (
    RANDOM_STATE,
    SAVED_MODEL_PATH,
    MODEL_METADATA_PATH,
    MODEL_COMPARISON_PATH,
    TEST_METRICS_PATH,
    PER_FRUIT_METRICS_PATH,
    FRUIT_CLASSES,
    INPUT_FEATURES,
    TARGET_FEATURE,
    STAGE_UNRIPE_MAX,
    STAGE_RIPE_MAX,
    STAGE_OVERRIPE_MAX,
    SYNTHETIC_DATA_WARNING,
)
from src.preprocessing import (
    load_data,
    validate_dataset,
    print_validation_report,
    get_train_val_test_splits,
    create_pipeline,
)
from src.utils import calculate_metrics, clip_percentage, explain_metrics
from src.evaluate import evaluate_per_fruit, generate_visualizations

def get_candidate_models() -> Dict[str, Any]:
    """Returns candidate regression models to evaluate."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(random_state=RANDOM_STATE),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Extra Trees Regressor": ExtraTreesRegressor(
            n_estimators=100,
            max_depth=12,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=100,
            max_depth=5,
            random_state=RANDOM_STATE,
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            max_iter=100,
            max_depth=8,
            random_state=RANDOM_STATE,
        ),
    }

def train_and_evaluate_candidates(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Trains each candidate model on TRAIN data and evaluates on VALIDATION data.
    Returns:
    - comparison DataFrame sorted by Validation MAE
    - dict mapping model_name -> fitted pipeline
    """
    candidates = get_candidate_models()
    records = []
    fitted_pipelines = {}

    print(f"Starting model experimentation on {len(candidates)} candidate algorithms...\n")

    for name, regressor in candidates.items():
        print(f"--> Training {name}...")
        pipeline = create_pipeline(regressor)
        
        start_time = time.time()
        pipeline.fit(X_train, y_train)
        train_duration = time.time() - start_time
        
        # Predict on validation set
        val_preds = clip_percentage(pipeline.predict(X_val))
        metrics = calculate_metrics(y_val, val_preds)
        
        fitted_pipelines[name] = pipeline
        records.append({
            "model_name": name,
            "val_mae": metrics["mae"],
            "val_rmse": metrics["rmse"],
            "val_r2": metrics["r2"],
            "val_max_error": metrics["max_error"],
            "val_median_ae": metrics["median_absolute_error"],
            "train_time_sec": round(train_duration, 3),
        })
        print(f"    Validation MAE: {metrics['mae']:.2f}% | RMSE: {metrics['rmse']:.2f}% | R²: {metrics['r2']:.4f}")

    comparison_df = pd.DataFrame(records).sort_values(by="val_mae", ascending=True).reset_index(drop=True)
    return comparison_df, fitted_pipelines

def run_training_pipeline() -> None:
    """End-to-end training, validation, selection, testing, and artifact generation."""
    print("=" * 65)
    print("RIPENX MODEL 1 — ML TRAINING & EXPERIMENTATION PIPELINE")
    print("=" * 65 + "\n")

    # 1. Load Data
    print("Step 1: Loading synthetic dataset...")
    df = load_data()
    print(f"Loaded dataset with {len(df):,} rows and {len(df.columns)} columns.")

    # 2. Validate Data
    print("\nStep 2: Performing strict dataset validation checks...")
    validation_summary = validate_dataset(df)
    print_validation_report(validation_summary)

    # 3. Split Dataset
    print("Step 3: Extracting train, validation, and test splits (no leakage)...")
    X_train, y_train, X_val, y_val, X_test, y_test = get_train_val_test_splits(df)
    print(f"  • Training samples   : {len(X_train):,}")
    print(f"  • Validation samples : {len(X_val):,}")
    print(f"  • Test samples       : {len(X_test):,}\n")

    # 4. Train & Compare Models
    print("Step 4: Training candidate models and evaluating on validation split...")
    comparison_df, fitted_pipelines = train_and_evaluate_candidates(
        X_train, y_train, X_val, y_val
    )

    # Save model comparison table
    comparison_df.to_csv(MODEL_COMPARISON_PATH, index=False)
    print(f"\nSaved model comparison table to: {MODEL_COMPARISON_PATH}")

    # Display comparison table
    print("\n" + "=" * 65)
    print("CANDIDATE MODEL COMPARISON (Sorted by Validation MAE)")
    print("=" * 65)
    display_cols = ["model_name", "val_mae", "val_rmse", "val_r2", "train_time_sec"]
    print(comparison_df[display_cols].to_string(index=False))
    print("=" * 65 + "\n")

    # 5. Model Selection
    best_row = comparison_df.iloc[0]
    best_model_name = best_row["model_name"]
    best_pipeline = fitted_pipelines[best_model_name]
    print(f"BEST MODEL IDENTIFIED BY VALIDATION METRICS: {best_model_name}")
    print(f"  • Validation MAE  : {best_row['val_mae']:.2f}%")
    print(f"  • Validation RMSE : {best_row['val_rmse']:.2f}%")
    print(f"  • Validation R²   : {best_row['val_r2']:.4f}\n")

    # 6. Final Test Evaluation (Evaluated ONCE on test set)
    print("Step 5: Evaluating BEST MODEL once on UNSEEN TEST SET...")
    test_preds = clip_percentage(best_pipeline.predict(X_test))
    test_metrics = calculate_metrics(y_test, test_preds)
    test_metrics["num_test_samples"] = len(X_test)
    
    with open(TEST_METRICS_PATH, "w") as f:
        json.dump(test_metrics, f, indent=4)
    print(f"Saved test metrics to: {TEST_METRICS_PATH}")
    print(f"  • Test MAE        : {test_metrics['mae']:.2f}%")
    print(f"  • Test RMSE       : {test_metrics['rmse']:.2f}%")
    print(f"  • Test R²         : {test_metrics['r2']:.4f}")
    print(f"  • Test Max Error  : {test_metrics['max_error']:.2f}%")
    print(f"  • Test Median AE  : {test_metrics['median_absolute_error']:.2f}%\n")

    # 7. Per-Fruit Evaluation on Test Set
    print("Step 6: Performing per-fruit breakdown on test set...")
    per_fruit_df = evaluate_per_fruit(best_pipeline, X_test, y_test)
    per_fruit_df.to_csv(PER_FRUIT_METRICS_PATH, index=False)
    print(f"Saved per-fruit metrics to: {PER_FRUIT_METRICS_PATH}\n")
    print(per_fruit_df.to_string(index=False))

    # 8. Save Model Pipeline and Metadata
    print("\nStep 7: Saving complete model pipeline and metadata...")
    joblib.dump(best_pipeline, SAVED_MODEL_PATH)
    print(f"Saved full pipeline to: {SAVED_MODEL_PATH}")

    metadata = {
        "model_name": best_model_name,
        "model_type": type(best_pipeline.named_steps["regressor"]).__name__,
        "pipeline_steps": list(best_pipeline.named_steps.keys()),
        "training_dataset": "RIPENX_Ripeness_Synthetic_Dataset_21000.csv",
        "dataset_rows": len(df),
        "features": INPUT_FEATURES,
        "target": TARGET_FEATURE,
        "training_date": datetime.now().isoformat(),
        "random_state": RANDOM_STATE,
        "validation_metrics": {
            "mae": float(best_row["val_mae"]),
            "rmse": float(best_row["val_rmse"]),
            "r2": float(best_row["val_r2"]),
            "max_error": float(best_row["val_max_error"]),
            "median_absolute_error": float(best_row["val_median_ae"]),
        },
        "test_metrics": test_metrics,
        "fruit_classes": FRUIT_CLASSES,
        "ripeness_stage_thresholds": {
            "unripe": [0.0, STAGE_UNRIPE_MAX],
            "ripe": [STAGE_UNRIPE_MAX, STAGE_RIPE_MAX],
            "overripe": [STAGE_RIPE_MAX, STAGE_OVERRIPE_MAX],
        },
        "data_type": "synthetic",
        "warning": SYNTHETIC_DATA_WARNING,
    }
    with open(MODEL_METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"Saved model metadata to: {MODEL_METADATA_PATH}")

    # 9. Generate Visualizations
    print("\nStep 8: Generating 6 publication-quality figures in reports/figures/...")
    figures = generate_visualizations(best_pipeline, X_test, y_test, comparison_df, df)
    for fig_path in figures:
        print(f"  • Saved: {fig_path.name}")

    # 10. Final Console Report
    print("\n" + "=" * 50)
    print("RIPENX MODEL 1 TRAINING REPORT")
    print("=" * 50)
    print("Dataset:")
    print("21,000 synthetic samples\n")
    print("Fruits:")
    for f in FRUIT_CLASSES:
        print(f)
    print("\nFeatures:")
    print("Fruit Name")
    print("ME3-C2H4 Response\n")
    print("Target:")
    print("Ripeness Percentage\n")
    print("Models Tested:")
    for m in comparison_df["model_name"]:
        print(f"- {m}")
    print(f"\nBEST MODEL:\n{best_model_name}\n")
    print("Validation:")
    print(f"MAE:  {best_row['val_mae']:.2f}%")
    print(f"RMSE: {best_row['val_rmse']:.2f}%")
    print(f"R²:   {best_row['val_r2']:.4f}\n")
    print("Final Test:")
    print(f"MAE:  {test_metrics['mae']:.2f}%")
    print(f"RMSE: {test_metrics['rmse']:.2f}%")
    print(f"R²:   {test_metrics['r2']:.4f}\n")
    print("Per-Fruit Performance:")
    for _, r in per_fruit_df.iterrows():
        print(f"  • {r['fruit_name']:10s} -> MAE: {r['mae']:.2f}%, RMSE: {r['rmse']:.2f}%, R²: {r['r2']:.4f}")
    print(f"\nModel saved:\nmodels/ripeness_model.joblib")
    print("=" * 50 + "\n")

if __name__ == "__main__":
    run_training_pipeline()
