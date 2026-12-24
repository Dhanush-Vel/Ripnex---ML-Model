"""CLI testing script for RIPENX Model 2: Remaining Ripening Days Prediction."""
import argparse
import sys
from src.model2_predict import predict_days_remaining, get_model2
from src.config import FRUIT_CLASSES

def print_model2_card(fruit: str, ripeness: float, temp: float, hum: float, days: float, category: str):
    """Formats and prints the RIPENX Model 2 prediction card."""
    print("========================================")
    print("RIPENX MODEL 2 — REMAINING DAYS PREDICTION")
    print("========================================")
    print(f"\nFruit               : {fruit}")
    print(f"Ripeness Percentage : {ripeness:.1f}%")
    print(f"Temperature         : {temp:.1f}°C")
    print(f"Humidity            : {hum:.1f}%")
    print(f"\nEstimated Remaining : {days:.1f} days")
    print(f"Readiness Category  : {category}")
    print("\n========================================")

def main():
    parser = argparse.ArgumentParser(
        description="RIPENX Model 2: Remaining Ripening Days CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python test_model2.py --fruit Mango --ripeness 64 --temperature 29 --humidity 68
        """,
    )
    parser.add_argument("--fruit", type=str, help=f"Fruit name ({', '.join(FRUIT_CLASSES)})")
    parser.add_argument("--ripeness", type=float, help="Ripeness percentage (0-100%)")
    parser.add_argument("--temperature", type=float, help="Temperature in Celsius (10-45°C)")
    parser.add_argument("--humidity", type=float, help="Relative humidity percentage (20-100%)")

    args = parser.parse_args()

    try:
        model = get_model2()
    except Exception as e:
        print(f"Error loading Model 2: {e}", file=sys.stderr)
        sys.exit(1)

    if not all([args.fruit, args.ripeness is not None, args.temperature is not None, args.humidity is not None]):
        print("Missing required CLI arguments. Entering manual input mode...\n")
        try:
            f = input(f"Enter fruit ({', '.join(FRUIT_CLASSES)}): ").strip()
            r = float(input("Enter ripeness percentage (0-100): ").strip())
            t = float(input("Enter temperature (°C): ").strip())
            h = float(input("Enter relative humidity (%): ").strip())
            res = predict_days_remaining(f, r, t, h, model=model)
            print_model2_card(res["fruit"], res["ripeness_percentage"], res["temperature_c"], res["humidity_percent"], res["days_remaining"], res["readiness_category"])
        except Exception as err:
            print(f"Error: {err}", file=sys.stderr)
            sys.exit(1)
        return

    try:
        res = predict_days_remaining(args.fruit, args.ripeness, args.temperature, args.humidity, model=model)
        print_model2_card(
            res["fruit"],
            res["ripeness_percentage"],
            res["temperature_c"],
            res["humidity_percent"],
            res["days_remaining"],
            res["readiness_category"],
        )
    except Exception as err:
        print(f"Prediction Error: {err}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
