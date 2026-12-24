"""Utility functions for RIPENX Model 1: Stage conversion, metrics, and formatting."""
from typing import Dict, Any, Union
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error

from src.config import (
    STAGE_UNRIPE,
    STAGE_RIPE,
    STAGE_OVERRIPE,
    STAGE_UNRIPE_MAX,
    STAGE_RIPE_MAX,
)

def clip_percentage(val: Union[float, int, np.ndarray]) -> Union[float, np.ndarray]:
    """Clips ripeness percentage strictly to [0.0, 100.0]."""
    if isinstance(val, (int, float, np.floating, np.integer)):
        return max(0.0, min(100.0, float(val)))
    return np.clip(np.asarray(val, dtype=float), 0.0, 100.0)

def get_ripeness_stage(ripeness_percentage: Union[float, int]) -> str:
    """
    Converts a ripeness percentage into a categorical ripeness stage.
    
    Rules:
    - 0 <= percentage < 40: UNRIPE
    - 40 <= percentage < 80: RIPE
    - 80 <= percentage <= 100: OVERRIPE
    
    Predictions are strictly clipped to [0.0, 100.0] before classification.
    """
    pct = clip_percentage(ripeness_percentage)
    if pct < STAGE_UNRIPE_MAX:
        return STAGE_UNRIPE
    elif pct < STAGE_RIPE_MAX:
        return STAGE_RIPE
    else:
        return STAGE_OVERRIPE

def calculate_metrics(y_true, y_pred) -> Dict[str, float]:
    """
    Calculates comprehensive regression metrics:
    - MAE: Mean Absolute Error (percentage points)
    - RMSE: Root Mean Squared Error (percentage points)
    - R2: Coefficient of Determination (0 to 1, or negative for poor fit)
    - Max Error: Maximum Absolute Error across all samples
    - Median Absolute Error: Median error magnitude
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    # Clip predictions to valid 0-100% range
    y_pred_arr = clip_percentage(y_pred)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    # Compatible across scikit-learn versions
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    max_err = float(np.max(np.abs(y_true_arr - y_pred_arr)))
    med_ae = float(median_absolute_error(y_true_arr, y_pred_arr))

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "max_error": round(max_err, 4),
        "median_absolute_error": round(med_ae, 4),
    }

def explain_metrics(metrics: Dict[str, float]) -> str:
    """Returns a simple, clear explanation of every reported metric."""
    lines = [
        f"• MAE (Mean Absolute Error): {metrics['mae']:.2f} percentage points",
        f"  -> On average, the model's ripeness prediction deviates by ~{metrics['mae']:.2f} percentage points from true ripeness.",
        f"• RMSE (Root Mean Squared Error): {metrics['rmse']:.2f} percentage points",
        f"  -> Quantifies overall error magnitude with higher penalty for large outliers.",
        f"• R² (Coefficient of Determination): {metrics['r2']:.4f}",
        f"  -> The model accounts for {metrics['r2']*100:.1f}% of the total variance in fruit ripeness.",
        f"• Max Error: {metrics['max_error']:.2f} percentage points",
        f"  -> The worst single error observed across all evaluated test samples.",
        f"• Median Absolute Error: {metrics['median_absolute_error']:.2f} percentage points",
        f"  -> The middle error value, demonstrating typical error robustness without outlier distortion.",
    ]
    return "\n".join(lines)
