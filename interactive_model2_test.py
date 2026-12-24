"""Interactive console test for RIPENX Model 2: Remaining Ripening Days."""
import sys
from src.model2_predict import predict_days_remaining, get_model2
from src.config import FRUIT_CLASSES

def main():
    print("========================================")
    print("      RIPENX MODEL 2 TEST CONSOLE       ")
    print("========================================")
    print("Supported fruits:", ", ".join(FRUIT_CLASSES))
    print("Type 'exit' or 'quit' at any prompt to exit.\n")

    try:
        model = get_model2()
    except Exception as e:
        print(f"Error loading Model 2: {e}", file=sys.stderr)
        sys.exit(1)

    while True:
        try:
            print("-" * 40)
            fruit = input("Enter fruit: ").strip()
            if fruit.lower() in ("exit", "quit", "q"):
                print("\nExiting RIPENX Model 2 Console. Goodbye!")
                break
            if not fruit:
                continue

            ripeness_str = input("Enter ripeness percentage (0-100%): ").strip()
            if ripeness_str.lower() in ("exit", "quit", "q"):
                break
            temperature_str = input("Enter temperature (°C): ").strip()
            if temperature_str.lower() in ("exit", "quit", "q"):
                break
            humidity_str = input("Enter humidity (%): ").strip()
            if humidity_str.lower() in ("exit", "quit", "q"):
                break

            result = predict_days_remaining(
                fruit_name=fruit,
                ripeness_percentage=ripeness_str,
                temperature_c=temperature_str,
                humidity_percent=humidity_str,
                model=model,
            )

            print("\nRIPENX MODEL 2")
            print(f"Fruit                   : {result['fruit']}")
            print(f"Ripeness                : {result['ripeness_percentage']:.1f}%")
            print(f"Temperature             : {result['temperature_c']:.1f}°C")
            print(f"Humidity                : {result['humidity_percent']:.1f}%")
            print(f"\nEstimated remaining time: {result['days_remaining']:.1f} days")
            print(f"Display                 : Approximately {result['readiness_category']}\n")

        except ValueError as ve:
            print(f"\n[Validation Error]: {ve}\n")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting RIPENX Model 2 Console.")
            break
        except Exception as ex:
            print(f"\n[Error]: {ex}\n")

if __name__ == "__main__":
    main()
