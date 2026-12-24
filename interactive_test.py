"""Interactive test console for RIPENX Model 1."""
import sys
from src.predict import predict_ripeness, get_model
from src.config import FRUIT_CLASSES

def main():
    print("========================================")
    print("       RIPENX MODEL 1 TEST CONSOLE      ")
    print("========================================")
    print("Supported Fruits:", ", ".join(FRUIT_CLASSES))
    print("Type 'exit' or 'quit' at any prompt to exit.\n")

    try:
        model = get_model()
    except Exception as e:
        print(f"Error loading model pipeline: {e}", file=sys.stderr)
        print("Please train the model first by running: python -m src.train")
        sys.exit(1)

    while True:
        try:
            print("-" * 40)
            fruit_input = input("Enter fruit name: ").strip()
            if fruit_input.lower() in ("exit", "quit", "q"):
                print("\nExiting RIPENX Console. Goodbye!")
                break
            if not fruit_input:
                continue

            ethylene_input = input("Enter ME3-C2H4 response: ").strip()
            if ethylene_input.lower() in ("exit", "quit", "q"):
                print("\nExiting RIPENX Console. Goodbye!")
                break
            if not ethylene_input:
                continue

            result = predict_ripeness(fruit_input, ethylene_input, model=model)

            print("\nRESULT:")
            print(f"Fruit            : {result['fruit']}")
            print(f"Ethylene Response: {result['ethylene_response']:.4f}")
            print(f"Ripeness %       : {result['ripeness_percentage']:.1f}%")
            print(f"Ripeness Stage   : {result['ripeness_stage']}\n")

        except ValueError as ve:
            print(f"\n[Validation Error]: {ve}\n")
        except (KeyboardInterrupt, EOFError):
            print("\nSession interrupted. Exiting RIPENX Console.")
            break
        except Exception as ex:
            print(f"\n[Unexpected Error]: {ex}\n")

if __name__ == "__main__":
    main()
