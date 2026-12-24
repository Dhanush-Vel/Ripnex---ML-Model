"""Evaluation module for RIPENX Model 1: Metrics calculation, per-fruit evaluation, and visualization."""
from pathlib import Path
from typing import Dict, Any, List, Optional
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend suitable for server / headless environments
import matplotlib.pyplot as plt
import joblib

from src.config import (
    SAVED_MODEL_PATH,
    MODEL_COMPARISON_PATH,
    TEST_METRICS_PATH,
    PER_FRUIT_METRICS_PATH,
    FIGURES_DIR,
    FRUIT_CLASSES,
    INPUT_FEATURES,
    TARGET_FEATURE,
)
from src.preprocessing import load_data, get_train_val_test_splits
from src.utils import calculate_metrics, clip_percentage, explain_metrics

# Modern, clean color palette (no seaborn)
PALETTE = {
    "primary": "#1f77b4",
    "secondary": "#ff7f0e",
    "accent": "#2ca02c",
    "danger": "#d62728",
    "dark": "#2b2d42",
    "light_gray": "#e0e0e0",
    "fruits": {
        "Mango": "#ff9f1c",
        "Banana": "#ffe400",
        "Apple": "#e71d36",
        "Orange": "#f77f00",
        "Papaya": "#fb8500",
        "Guava": "#2ec4b6",
    },
}

def evaluate_per_fruit(model, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """Evaluates the model separately on each fruit class."""
    records = []
    y_test_pred = clip_percentage(model.predict(X_test))

    for fruit in FRUIT_CLASSES:
        mask = X_test["fruit_name"] == fruit
        n_samples = int(mask.sum())
        if n_samples == 0:
            continue
        y_true_fruit = y_test[mask]
        y_pred_fruit = y_test_pred[mask]
        m = calculate_metrics(y_true_fruit, y_pred_fruit)
        records.append({
            "fruit_name": fruit,
            "samples": n_samples,
            "mae": m["mae"],
            "rmse": m["rmse"],
            "r2": m["r2"],
            "max_error": m["max_error"],
            "median_absolute_error": m["median_absolute_error"],
        })
    df_metrics = pd.DataFrame(records).sort_values(by="mae", ascending=True)
    return df_metrics

def generate_visualizations(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    comparison_df: Optional[pd.DataFrame] = None,
    full_df: Optional[pd.DataFrame] = None,
) -> List[Path]:
    """
    Generates all 6 professional visualization plots required by RIPENX:
    1. Actual vs Predicted Ripeness
    2. Residual Plot
    3. Prediction Error Distribution
    4. Ripeness prediction by fruit
    5. Model comparison chart
    6. Ethylene response vs ripeness percentage for every fruit
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    generated_files = []

    y_test_arr = np.asarray(y_test, dtype=float)
    y_pred_arr = clip_percentage(model.predict(X_test))
    residuals = y_test_arr - y_pred_arr

    # Plot 1: Actual vs Predicted Ripeness
    fig, ax = plt.subplots(figsize=(8, 7), dpi=300)
    ax.scatter(y_test_arr, y_pred_arr, alpha=0.35, color="#1f77b4", edgecolors="none", s=22)
    ax.plot([0, 100], [0, 100], "r--", linewidth=2.0, label="Ideal 1:1 Reference")
    ax.set_title("RIPENX Model 1: Actual vs Predicted Ripeness (%)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Actual Ripeness (%)", fontsize=12)
    ax.set_ylabel("Predicted Ripeness (%)", fontsize=12)
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, facecolor="white", edgecolor="#ccc", loc="upper left")
    p1 = FIGURES_DIR / "actual_vs_predicted.png"
    plt.tight_layout()
    plt.savefig(p1)
    plt.close(fig)
    generated_files.append(p1)

    # Plot 2: Residual Plot
    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    ax.scatter(y_pred_arr, residuals, alpha=0.35, color="#6a0dad", edgecolors="none", s=22)
    ax.axhline(0, color="red", linestyle="--", linewidth=1.8, label="Zero Error Line")
    ax.set_title("RIPENX Model 1: Residuals vs Predicted Ripeness", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Ripeness (%)", fontsize=12)
    ax.set_ylabel("Residual Error (Actual - Predicted) [%]", fontsize=12)
    ax.set_xlim(-2, 102)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, loc="upper right")
    p2 = FIGURES_DIR / "residual_plot.png"
    plt.tight_layout()
    plt.savefig(p2)
    plt.close(fig)
    generated_files.append(p2)

    # Plot 3: Prediction Error Distribution
    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    ax.hist(residuals, bins=50, color="#2ca02c", edgecolor="#1b661b", alpha=0.75, density=True)
    mu, std = float(np.mean(residuals)), float(np.std(residuals))
    xmin, xmax = ax.get_xlim()
    x_grid = np.linspace(xmin, xmax, 200)
    norm_pdf = (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_grid - mu) / std) ** 2)
    ax.plot(x_grid, norm_pdf, "r-", linewidth=2.0, label=f"Normal Fit (μ={mu:.2f}, σ={std:.2f})")
    ax.set_title("RIPENX Model 1: Prediction Error Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Prediction Error (Percentage Points)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, loc="upper right")
    p3 = FIGURES_DIR / "prediction_error_distribution.png"
    plt.tight_layout()
    plt.savefig(p3)
    plt.close(fig)
    generated_files.append(p3)

    # Plot 4: Ripeness prediction by fruit (Subplots for each fruit)
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), dpi=300, sharex=True, sharey=True)
    axes = axes.flatten()
    for i, fruit in enumerate(FRUIT_CLASSES):
        ax = axes[i]
        mask = X_test["fruit_name"] == fruit
        fruit_color = PALETTE["fruits"].get(fruit, "#1f77b4")
        ax.scatter(y_test_arr[mask], y_pred_arr[mask], alpha=0.45, color=fruit_color, s=20)
        ax.plot([0, 100], [0, 100], "k--", linewidth=1.2)
        ax.set_title(fruit, fontsize=12, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
        if i % 3 == 0:
            ax.set_ylabel("Predicted (%)", fontsize=10)
        if i >= 3:
            ax.set_xlabel("Actual (%)", fontsize=10)
    fig.suptitle("Ripeness Predictions by Fruit Class (Test Set)", fontsize=15, fontweight="bold", y=0.98)
    p4 = FIGURES_DIR / "ripeness_prediction_by_fruit.png"
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(p4)
    plt.close(fig)
    generated_files.append(p4)

    # Plot 5: Model comparison chart (if comparison_df provided)
    if comparison_df is not None and not comparison_df.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
        
        # Sort by MAE ascending
        sorted_df = comparison_df.sort_values(by="val_mae", ascending=True)
        models = sorted_df["model_name"].tolist()
        y_pos = np.arange(len(models))

        # Bar chart for MAE and RMSE
        ax1.barh(y_pos - 0.2, sorted_df["val_mae"], height=0.4, label="Validation MAE", color="#2a9d8f")
        ax1.barh(y_pos + 0.2, sorted_df["val_rmse"], height=0.4, label="Validation RMSE", color="#e76f51")
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(models, fontsize=10)
        ax1.set_xlabel("Error (Percentage Points)", fontsize=11)
        ax1.set_title("Validation MAE & RMSE Comparison", fontsize=12, fontweight="bold")
        ax1.legend(frameon=True, loc="lower right")
        ax1.grid(True, axis="x", linestyle=":", alpha=0.6)
        ax1.invert_yaxis()

        # Bar chart for R2
        ax2.barh(y_pos, sorted_df["val_r2"], height=0.5, color="#457b9d")
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(models, fontsize=10)
        ax2.set_xlabel("R² Score", fontsize=11)
        ax2.set_title("Validation R² Score Comparison", fontsize=12, fontweight="bold")
        ax2.set_xlim(0, 1.05)
        ax2.grid(True, axis="x", linestyle=":", alpha=0.6)
        ax2.invert_yaxis()

        p5 = FIGURES_DIR / "model_comparison_chart.png"
        plt.tight_layout()
        plt.savefig(p5)
        plt.close(fig)
        generated_files.append(p5)

    # Plot 6: Ethylene response vs ripeness percentage for every fruit
    # Use full dataset or test set
    eval_df = full_df if full_df is not None else pd.concat([X_test, y_test], axis=1)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=300)
    axes = axes.flatten()
    for i, fruit in enumerate(FRUIT_CLASSES):
        ax = axes[i]
        fruit_data = eval_df[eval_df["fruit_name"] == fruit]
        color = PALETTE["fruits"].get(fruit, "#1f77b4")
        ax.scatter(fruit_data["ethylene_response"], fruit_data[TARGET_FEATURE], alpha=0.35, color=color, s=18)
        ax.set_title(f"{fruit}: Ethylene vs Ripeness", fontsize=12, fontweight="bold")
        ax.set_xlabel("ME3-C2H4 Sensor Response", fontsize=10)
        ax.set_ylabel("Ripeness Percentage (%)", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.6)
    fig.suptitle("Ethylene Sensor Response vs Ripeness Percentage by Fruit", fontsize=15, fontweight="bold", y=0.98)
    p6 = FIGURES_DIR / "ethylene_vs_ripeness_by_fruit.png"
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(p6)
    plt.close(fig)
    generated_files.append(p6)

    return generated_files

def run_evaluation() -> None:
    """Full standalone evaluation routine."""
    print("Loading saved model from:", SAVED_MODEL_PATH)
    if not SAVED_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {SAVED_MODEL_PATH}. Run training first via `python -m src.train`"
        )
    model = joblib.load(SAVED_MODEL_PATH)

    print("Loading test dataset...")
    df = load_data()
    _, _, _, _, X_test, y_test = get_train_val_test_splits(df)

    # Calculate overall test metrics
    y_test_pred = clip_percentage(model.predict(X_test))
    test_metrics = calculate_metrics(y_test, y_test_pred)
    test_metrics["num_test_samples"] = len(X_test)

    # Save test metrics JSON
    with open(TEST_METRICS_PATH, "w") as f:
        json.dump(test_metrics, f, indent=4)
    print(f"Saved test metrics to: {TEST_METRICS_PATH}")

    # Per-fruit evaluation
    print("\nComputing per-fruit metrics on test set...")
    per_fruit_df = evaluate_per_fruit(model, X_test, y_test)
    per_fruit_df.to_csv(PER_FRUIT_METRICS_PATH, index=False)
    print(f"Saved per-fruit metrics to: {PER_FRUIT_METRICS_PATH}")

    # Load comparison table if available
    comparison_df = None
    if MODEL_COMPARISON_PATH.exists():
        comparison_df = pd.read_csv(MODEL_COMPARISON_PATH)

    # Generate all plots
    print("Generating evaluation figures in reports/figures/...")
    gen_figs = generate_visualizations(model, X_test, y_test, comparison_df, df)
    for p in gen_figs:
        print(f"  • Created: {p.name}")

    print("\n" + "=" * 60)
    print("TEST EVALUATION REPORT")
    print("=" * 60)
    print(f"Total Test Samples: {len(X_test):,}")
    print(f"MAE                : {test_metrics['mae']:.2f}%")
    print(f"RMSE               : {test_metrics['rmse']:.2f}%")
    print(f"R²                 : {test_metrics['r2']:.4f}")
    print(f"Max Error          : {test_metrics['max_error']:.2f}%")
    print(f"Median Abs Error   : {test_metrics['median_absolute_error']:.2f}%\n")
    print("Metric Explanations:")
    print(explain_metrics(test_metrics))
    print("\nPer-Fruit Metrics:")
    print(per_fruit_df.to_string(index=False))
    print("=" * 60 + "\n")

if __name__ == "__main__":
    run_evaluation()
