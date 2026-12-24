"""Evaluation module for RIPENX Model 2: Remaining Ripening Days Prediction."""
from pathlib import Path
from typing import Dict, Any, List, Optional
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error

from src.config import BASE_DIR, REPORTS_DIR, FIGURES_DIR, FRUIT_CLASSES
from src.model2_preprocessing import (
    load_model2_data,
    get_model2_splits,
    clip_days,
    MODEL2_TARGET,
)

MODEL2_SAVED_MODEL_PATH = BASE_DIR / "models" / "days_remaining_model.joblib"
MODEL2_COMPARISON_PATH = REPORTS_DIR / "model2_comparison.csv"
MODEL2_TEST_METRICS_PATH = REPORTS_DIR / "model2_test_metrics.json"
MODEL2_PER_FRUIT_METRICS_PATH = REPORTS_DIR / "model2_per_fruit_metrics.csv"

def calculate_model2_metrics(y_true, y_pred) -> Dict[str, float]:
    """Calculates comprehensive regression metrics for Model 2 (days)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = clip_days(y_pred)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    med_ae = float(median_absolute_error(y_true_arr, y_pred_arr))
    max_err = float(np.max(np.abs(y_true_arr - y_pred_arr)))

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "median_absolute_error": round(med_ae, 4),
        "max_error": round(max_err, 4),
    }

def evaluate_model2_per_fruit(model, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """Evaluates Model 2 performance on each fruit independently."""
    records = []
    y_pred = clip_days(model.predict(X_test))

    for fruit in FRUIT_CLASSES:
        mask = X_test["fruit_name"] == fruit
        n_samples = int(mask.sum())
        if n_samples == 0:
            continue
        m = calculate_model2_metrics(y_test[mask], y_pred[mask])
        records.append({
            "fruit_name": fruit,
            "samples": n_samples,
            "mae": m["mae"],
            "rmse": m["rmse"],
            "r2": m["r2"],
            "median_absolute_error": m["median_absolute_error"],
            "max_error": m["max_error"],
        })
    return pd.DataFrame(records).sort_values(by="mae", ascending=True)

def generate_model2_figures(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    comparison_df: Optional[pd.DataFrame] = None,
) -> List[Path]:
    """Generates figures for Model 2 evaluation."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    generated = []

    y_test_arr = np.asarray(y_test, dtype=float)
    y_pred_arr = clip_days(model.predict(X_test))
    residuals = y_test_arr - y_pred_arr

    # 1. Actual vs Predicted Days
    fig, ax = plt.subplots(figsize=(8, 7), dpi=300)
    ax.scatter(y_test_arr, y_pred_arr, alpha=0.35, color="#2b5c8f", s=18)
    max_val = max(10.5, float(np.max(y_test_arr)))
    ax.plot([0, max_val], [0, max_val], "r--", linewidth=1.8, label="Ideal 1:1")
    ax.set_title("RIPENX Model 2: Actual vs Predicted Days Remaining", fontsize=13, fontweight="bold")
    ax.set_xlabel("Actual Days Remaining", fontsize=11)
    ax.set_ylabel("Predicted Days Remaining", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    p1 = FIGURES_DIR / "model2_actual_vs_predicted.png"
    plt.tight_layout()
    plt.savefig(p1)
    plt.close(fig)
    generated.append(p1)

    # 2. Residuals vs Predicted
    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    ax.scatter(y_pred_arr, residuals, alpha=0.35, color="#805ad5", s=18)
    ax.axhline(0, color="red", linestyle="--", linewidth=1.6)
    ax.set_title("RIPENX Model 2: Residual Error vs Predicted Days", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Days Remaining", fontsize=11)
    ax.set_ylabel("Residual (Actual - Predicted) [Days]", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.6)
    p2 = FIGURES_DIR / "model2_residuals.png"
    plt.tight_layout()
    plt.savefig(p2)
    plt.close(fig)
    generated.append(p2)

    # 3. Model 2 Per Fruit Breakdown
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), dpi=300, sharex=True, sharey=True)
    axes = axes.flatten()
    colors = {
        "Mango": "#ff9f1c", "Banana": "#ffe400", "Apple": "#e71d36",
        "Orange": "#f77f00", "Papaya": "#fb8500", "Guava": "#2ec4b6"
    }
    for i, fruit in enumerate(FRUIT_CLASSES):
        ax = axes[i]
        mask = X_test["fruit_name"] == fruit
        ax.scatter(y_test_arr[mask], y_pred_arr[mask], alpha=0.4, color=colors.get(fruit, "#2b5c8f"), s=16)
        ax.plot([0, 10.5], [0, 10.5], "k--", linewidth=1.2)
        ax.set_title(fruit, fontsize=12, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
        if i % 3 == 0:
            ax.set_ylabel("Predicted Days", fontsize=10)
        if i >= 3:
            ax.set_xlabel("Actual Days", fontsize=10)
    fig.suptitle("Model 2 Days Remaining Predictions by Fruit (Test Split)", fontsize=14, fontweight="bold")
    p3 = FIGURES_DIR / "model2_per_fruit.png"
    plt.tight_layout()
    plt.savefig(p3)
    plt.close(fig)
    generated.append(p3)

    return generated

def run_model2_evaluation():
    """Runs Model 2 evaluation on the test set."""
    if not MODEL2_SAVED_MODEL_PATH.exists():
        raise FileNotFoundError(f"Model 2 not found at {MODEL2_SAVED_MODEL_PATH}")
    model = joblib.load(MODEL2_SAVED_MODEL_PATH)
    df = load_model2_data()
    _, _, _, _, X_test, y_test = get_model2_splits(df)

    y_test_pred = clip_days(model.predict(X_test))
    test_metrics = calculate_model2_metrics(y_test, y_test_pred)
    test_metrics["num_test_samples"] = len(X_test)

    with open(MODEL2_TEST_METRICS_PATH, "w") as f:
        json.dump(test_metrics, f, indent=4)

    per_fruit_df = evaluate_model2_per_fruit(model, X_test, y_test)
    per_fruit_df.to_csv(MODEL2_PER_FRUIT_METRICS_PATH, index=False)

    figs = generate_model2_figures(model, X_test, y_test)

    print("\n" + "=" * 60)
    print("RIPENX MODEL 2 — TEST EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Test Samples : {len(X_test):,}")
    print(f"Test MAE     : {test_metrics['mae']:.3f} days (~{test_metrics['mae']*24:.1f} hours)")
    print(f"Test RMSE    : {test_metrics['rmse']:.3f} days")
    print(f"Test R²      : {test_metrics['r2']:.4f}")
    print(f"Median AE    : {test_metrics['median_absolute_error']:.3f} days")
    print(f"Max Error    : {test_metrics['max_error']:.3f} days\n")
    print("Per-Fruit Breakdown:")
    print(per_fruit_df.to_string(index=False))
    print("=" * 60 + "\n")

if __name__ == "__main__":
    run_model2_evaluation()
