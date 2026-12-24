"""End-to-End Integrated RIPENX Pipeline: Model 1 + Model 2 Cascade.

Architecture:
Input (Fruit Name + ME3-C2H4 Sensor Voltage)
  |
  v
Model 1 (Ripeness Estimation Pipeline)
  |
  +---> Ripeness Percentage (0 - 100%)
  +---> Ripeness Stage (UNRIPE, RIPE, OVERRIPE)
  |
  v
Model 2 (Remaining Ripening Days Pipeline)
Inputs: Fruit Name + Predicted Ripeness % + Temperature + Humidity
  |
  +---> Days Remaining (continuous float >= 0.0)
  +---> Readiness Category (Ready Today, 1-2 Days, 2-3 Days, 3-5 Days, 5+ Days)
"""
from typing import Dict, Any, Optional, Union
import time

from src.predict import predict_ripeness, get_model as get_model1
from src.model2_predict import predict_days_remaining, get_model2

def analyze_fruit(
    fruit_name: str,
    ethylene_response: Union[float, int, str],
    temperature_c: Union[float, int, str],
    humidity_percent: Union[float, int, str],
    model1: Optional[Any] = None,
    model2: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Executes the full two-stage RIPENX inference pipeline:
    Stage 1: Predicts ripeness percentage and stage from ethylene sensor response.
    Stage 2: Uses predicted ripeness, ambient temperature, and humidity to estimate remaining days.

    Parameters:
    -----------
    fruit_name: str
        Name of target fruit (Mango, Banana, Apple, Orange, Papaya, Guava)
    ethylene_response: float
        ME3-C2H4 sensor response value
    temperature_c: float
        Ambient/storage temperature in °C
    humidity_percent: float
        Ambient relative humidity percentage
    model1: Optional
        Preloaded Model 1 pipeline
    model2: Optional
        Preloaded Model 2 pipeline

    Returns:
    --------
    dict:
        {
            "fruit": str,
            "ripeness_percentage": float,
            "ripeness_stage": str,
            "days_remaining": float,
            "readiness_category": str
        }
    """
    t_start = time.perf_counter()

    # Step 1: Model 1 Ripeness Estimation
    m1_res = predict_ripeness(
        fruit_name=fruit_name,
        ethylene_response=ethylene_response,
        model=model1,
    )
    pred_ripeness = m1_res["ripeness_percentage"]
    pred_stage = m1_res["ripeness_stage"]

    # Step 2: Model 2 Days Remaining Prediction using Model 1's Ripeness output
    m2_res = predict_days_remaining(
        fruit_name=m1_res["fruit"],
        ripeness_percentage=pred_ripeness,
        temperature_c=temperature_c,
        humidity_percent=humidity_percent,
        model=model2,
    )

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    return {
        "fruit": m1_res["fruit"],
        "ripeness_percentage": pred_ripeness,
        "ripeness_stage": pred_stage,
        "days_remaining": m2_res["days_remaining"],
        "readiness_category": m2_res["readiness_category"],
        "pipeline_latency_ms": round(elapsed_ms, 3),
    }

def print_ripenx_summary(result: Dict[str, Any]):
    """Pretty prints the final consumer/operator summary."""
    print("========================================")
    print("        RIPENX COMPLETE ANALYSIS        ")
    print("========================================")
    print(f"FRUIT       : {result['fruit']}")
    print(f"RIPENESS    : {result['ripeness_percentage']:.1f}%")
    print(f"STAGE       : {result['ripeness_stage']}")
    print(f"DAYS LEFT   : {result['days_remaining']:.1f} days")
    print(f"READY IN    : Approximately {result['readiness_category']}")
    print(f"LATENCY     : {result.get('pipeline_latency_ms', 0):.2f} ms")
    print("========================================")

if __name__ == "__main__":
    # Example execution
    sample_analysis = analyze_fruit(
        fruit_name="Mango",
        ethylene_response=0.82,
        temperature_c=29.0,
        humidity_percent=68.0,
    )
    print_ripenx_summary(sample_analysis)

if __name__ == "__main__":
    print()
    print("=" * 40)
    print("           RIPENX MODEL TEST")
    print("=" * 40)
    print()

    fruit_name = input("Enter fruit name: ").strip()

    while True:
        try:
            ethylene_response = float(
                input("Enter ethylene response: ").strip()
            )
            break
        except ValueError:
            print("Please enter a valid number.")

    while True:
        try:
            temperature_c = float(
                input("Enter temperature (°C): ").strip()
            )
            break
        except ValueError:
            print("Please enter a valid number.")

    while True:
        try:
            humidity_percent = float(
                input("Enter humidity (%): ").strip()
            )
            break
        except ValueError:
            print("Please enter a valid number.")

    print()
    print("Running RIPENX...")
    print()

    result = analyze_fruit(
        fruit_name=fruit_name,
        ethylene_response=ethylene_response,
        temperature_c=temperature_c,
        humidity_percent=humidity_percent,
    )

    print("=" * 40)
    print("        RIPENX COMPLETE ANALYSIS")
    print("=" * 40)
    print(f"FRUIT       : {result['fruit']}")
    print(f"RIPENESS    : {result['ripeness_percentage']:.1f}%")
    print(f"STAGE       : {result['ripeness_stage']}")
    print(f"DAYS LEFT   : {result['days_remaining']:.1f} days")
    print(f"READY IN    : Approximately {result['readiness_category']}")
    print(f"LATENCY     : {result['pipeline_latency_ms']:.2f} ms")
    print("=" * 40)
