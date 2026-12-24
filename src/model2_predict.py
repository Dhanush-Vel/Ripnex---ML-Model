"""Inference API for RIPENX Model 2: Predict remaining ripening days."""
from pathlib import Path
from typing import Dict, Any, Optional, Union
import pandas as pd
import joblib

from src.config import BASE_DIR, FRUIT_CLASSES
from src.model2_preprocessing import (
    MODEL2_BASE_INPUT_FEATURES,
    clip_days,
    get_readiness_category,
)

MODEL2_SAVED_MODEL_PATH = BASE_DIR / "models" / "days_remaining_model.joblib"

_CACHED_MODEL2 = None

def get_model2(model_path: Optional[Path] = None):
    """Loads and caches the trained Model 2 pipeline."""
    global _CACHED_MODEL2
    path = model_path if model_path is not None else MODEL2_SAVED_MODEL_PATH
    if _CACHED_MODEL2 is None or model_path is not None:
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Model 2 artifact not found at {path}. Please run `python -m src.model2_train` first."
            )
        _CACHED_MODEL2 = joblib.load(path)
    return _CACHED_MODEL2

def normalize_fruit_name(fruit_name: str) -> str:
    """Validates and normalizes fruit name."""
    if not isinstance(fruit_name, str) or not fruit_name.strip():
        raise ValueError("fruit_name must be a non-empty string.")
    cleaned = fruit_name.strip().title()
    valid_map = {f.lower(): f for f in FRUIT_CLASSES}
    if cleaned.lower() not in valid_map:
        raise ValueError(
            f"Unsupported fruit '{fruit_name}'. Supported fruits: {', '.join(FRUIT_CLASSES)}"
        )
    return valid_map[cleaned.lower()]

def predict_days_remaining(
    fruit_name: str,
    ripeness_percentage: Union[float, int, str],
    temperature_c: Union[float, int, str],
    humidity_percent: Union[float, int, str],
    model: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Predicts estimated remaining ripening days and categorical readiness.

    Parameters:
    -----------
    fruit_name: str
        Name of the fruit (Mango, Banana, Apple, Orange, Papaya, Guava)
    ripeness_percentage: float
        Current fruit ripeness percentage (0 - 100%)
    temperature_c: float
        Ambient or storage temperature in Celsius (10 - 45°C)
    humidity_percent: float
        Ambient relative humidity percentage (20 - 100%)
    model: Optional
        Preloaded Scikit-Learn pipeline

    Returns:
    --------
    dict:
        {
            "fruit": str,
            "ripeness_percentage": float,
            "temperature_c": float,
            "humidity_percent": float,
            "days_remaining": float,
            "readiness_category": str
        }
    """
    fruit = normalize_fruit_name(fruit_name)

    try:
        ripeness = float(ripeness_percentage)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid ripeness_percentage '{ripeness_percentage}'. Must be numeric.")

    try:
        temp = float(temperature_c)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid temperature_c '{temperature_c}'. Must be numeric.")

    try:
        humidity = float(humidity_percent)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid humidity_percent '{humidity_percent}'. Must be numeric.")

    if not (0.0 <= ripeness <= 100.0):
        raise ValueError(f"Ripeness percentage must be between 0.0 and 100.0. Got: {ripeness}")
    if not (5.0 <= temp <= 50.0):
        raise ValueError(f"Temperature must be between 5.0 and 50.0 °C. Got: {temp}")
    if not (10.0 <= humidity <= 100.0):
        raise ValueError(f"Humidity must be between 10.0 and 100.0 %. Got: {humidity}")

    input_df = pd.DataFrame([{
        "fruit_name": fruit,
        "ripeness_percentage": ripeness,
        "temperature_c": temp,
        "humidity_percent": humidity,
    }], columns=MODEL2_BASE_INPUT_FEATURES)

    pipeline = model if model is not None else get_model2()
    raw_pred = float(pipeline.predict(input_df)[0])

    # Clamp impossible negative predictions to 0.0
    days_pred = round(float(clip_days(raw_pred)), 2)
    readiness_cat = get_readiness_category(days_pred)

    return {
        "fruit": fruit,
        "ripeness_percentage": round(ripeness, 1),
        "temperature_c": round(temp, 1),
        "humidity_percent": round(humidity, 1),
        "days_remaining": days_pred,
        "readiness_category": readiness_cat,
    }
