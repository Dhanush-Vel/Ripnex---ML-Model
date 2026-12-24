"""CLI testing script for single or batch RIPENX fruit ripeness predictions."""
import argparse
import sys
from src.predict import predict_ripeness, get_model
from src.config import FRUIT_CLASSES

def print_result_card(fruit: str, ethylene: float, ripeness: float, stage: str) -> None:
    """Formats and prints the RIPENX prediction card."""
    print("================================")
    print("RIPENX RIPENESS PREDICTION")
    print("================================")
    print(f"\nFruit: {fruit}")
    print(f"Ethylene Response: {ethylene:.2f}")
    print(f"\nPredicted Ripeness: {ripeness:.1f}%")
    print(f"Stage: {stage}")
    print("\n================================")

def main():
    parser = argparse.ArgumentParser(
        description="RIPENX Model 1: Fruit Ripeness Predictor CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python test_model.py --fruit Mango --ethylene 0.82
  python test_model.py --fruit Banana --ethylene 0.65
  python test_model.py --fruit Apple Orange --ethylene 0.75 0.35
        """,
    )
    parser.add_argument(
        "--fruit",
        nargs="+",
        help=f"Fruit name(s). Allowed: {', '.join(FRUIT_CLASSES)}",
    )
    parser.add_argument(
        "--ethylene",
        nargs="+",
        type=float,
        help="ME3-C2H4 sensor response value(s)",
    )

    args = parser.parse_args()

    # Pre-load model pipeline
    try:
        model = get_model()
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        sys.exit(1)

    # If no CLI arguments provided, prompt interactively for one sample
    if not args.fruit or not args.ethylene:
        print("No CLI arguments provided. Running single manual test...")
        try:
            fruit_input = input("Fruit: ").strip()
            ethylene_input = float(input("Ethylene Response: ").strip())
            res = predict_ripeness(fruit_input, ethylene_input, model=model)
            print_result_card(
                res["fruit"],
                res["ethylene_response"],
                res["ripeness_percentage"],
                res["ripeness_stage"],
            )
        except Exception as err:
            print(f"Error: {err}", file=sys.stderr)
            sys.exit(1)
        return

    # Check argument length alignment for multiple samples
    fruits = args.fruit
    ethylenes = args.ethylene

    if len(fruits) != len(ethylenes):
        print(
            f"Error: Count mismatch between --fruit ({len(fruits)}) and --ethylene ({len(ethylenes)}).",
            file=sys.stderr,
        )
        sys.exit(1)

    for f_in, e_in in zip(fruits, ethylenes):
        try:
            res = predict_ripeness(f_in, e_in, model=model)
            print_result_card(
                res["fruit"],
                res["ethylene_response"],
                res["ripeness_percentage"],
                res["ripeness_stage"],
            )
            print()
        except Exception as err:
            print(f"Error evaluating '{f_in}': {err}", file=sys.stderr)

if __name__ == "__main__":
    main()
