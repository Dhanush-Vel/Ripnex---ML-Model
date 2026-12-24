"""Inference API for RIPENX Model 1: Predict fruit ripeness percentage and stage."""
from pathlib import Path
from typing import Dict, Any, Optional, Union
import pandas as pd
import joblib

from src.config import (
    SAVED_MODEL_PATH,
    FRUIT_CLASSES,
    INPUT_FEATURES,
    STAGE_UNRIPE,
    STAGE_RIPE,
    STAGE_OVERRIPE,
)
from src.utils import clip_percentage, get_ripeness_stage

# In-memory cache for fast repeated inference
_CACHED_MODEL = None

def get_model(model_path: Optional[Path] = None):
    """Loads and caches the trained pipeline from disk."""
    global _CACHED_MODEL
    path = model_path if model_path is not None else SAVED_MODEL_PATH
    if _CACHED_MODEL is None or model_path is not None:
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Trained model not found at {path}. Please train the model first using `python -m src.train`."
            )
        _CACHED_MODEL = joblib.load(path)
    return _CACHED_MODEL

def normalize_fruit_name(fruit_name: str) -> str:
    """Validates and normalizes fruit name against supported classes."""
    if not isinstance(fruit_name, str) or not fruit_name.strip():
        raise ValueError("fruit_name must be a non-empty string.")
    
    cleaned = fruit_name.strip().title()
    # Handle direct match or case-insensitive match
    valid_map = {f.lower(): f for f in FRUIT_CLASSES}
    if cleaned.lower() not in valid_map:
        raise ValueError(
            f"Unsupported fruit '{fruit_name}'. RIPENX currently supports: {', '.join(FRUIT_CLASSES)}"
        )
    return valid_map[cleaned.lower()]

def predict_ripeness(
    fruit_name: str,
    ethylene_response: Union[float, int, str],
    model: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Predicts fruit ripeness percentage and categorical ripeness stage.
    
    Parameters:
    -----------
    fruit_name: str
        Name of the fruit (Mango, Banana, Apple, Orange, Papaya, Guava)
    ethylene_response: float or numeric string
        ME3-C2H4 sensor voltage / concentration response value
    model: Optional
        Preloaded scikit-learn pipeline (if None, loaded from disk)
        
    Returns:
    --------
    dict:
        {
            "fruit": str,
            "ethylene_response": float,
            "ripeness_percentage": float,
            "ripeness_stage": str
        }
    """
    # 1. Validation & normalization
    fruit = normalize_fruit_name(fruit_name)
    try:
        ethylene = float(ethylene_response)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid ethylene_response '{ethylene_response}'. Must be a valid numeric value.")
    
    if ethylene < 0.0:
        raise ValueError(f"Ethylene response cannot be negative. Received: {ethylene}")

    # 2. Prepare single-row DataFrame matching training input features
    input_df = pd.DataFrame([{
        "fruit_name": fruit,
        "ethylene_response": ethylene,
    }], columns=INPUT_FEATURES)

    # 3. Model inference
    pipeline = model if model is not None else get_model()
    raw_prediction = float(pipeline.predict(input_df)[0])
    
    # 4. Clipping strictly to 0-100%
    clipped_percentage = round(float(clip_percentage(raw_prediction)), 2)
    
    # 5. Ripeness stage categorization
    stage = get_ripeness_stage(clipped_percentage)

    return {
        "fruit": fruit,
        "ethylene_response": round(ethylene, 4),
        "ripeness_percentage": clipped_percentage,
        "ripeness_stage": stage,
    }
