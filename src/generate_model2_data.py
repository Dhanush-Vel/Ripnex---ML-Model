"""Synthetic dataset generator for RIPENX Model 2: Remaining Ripening Days Prediction.

Generates 21,000 biologically sensible samples with realistic non-linear dynamics,
environmental sensitivities, heteroscedastic noise, individual fruit variation,
and realistic outliers across 6 target fruits.
"""
from pathlib import Path
import numpy as np
import pandas as pd

# Supported fruits
FRUIT_CLASSES = ["Mango", "Banana", "Apple", "Orange", "Papaya", "Guava"]
TOTAL_SAMPLES = 21000
SAMPLES_PER_FRUIT = TOTAL_SAMPLES // len(FRUIT_CLASSES)  # 3,500 per fruit

# Fruit biological parameters (Reference at 22°C baseline)
# base_days: typical days from green (0% ripeness) to prime eating ripeness (80%)
# q10: respiration/enzyme temperature acceleration factor per 10°C
# temp_opt: optimal storage/ripening temperature
FRUIT_BIOLOGY = {
    "Mango": {"base_days": 7.0, "q10": 2.10, "humidity_sens": 0.08, "opt_temp": 24.0},
    "Banana": {"base_days": 5.8, "q10": 2.25, "humidity_sens": 0.10, "opt_temp": 20.0},
    "Apple": {"base_days": 11.5, "q10": 1.70, "humidity_sens": 0.05, "opt_temp": 18.0},
    "Orange": {"base_days": 9.2, "q10": 1.65, "humidity_sens": 0.06, "opt_temp": 20.0},
    "Papaya": {"base_days": 5.0, "q10": 2.20, "humidity_sens": 0.12, "opt_temp": 25.0},
    "Guava": {"base_days": 4.6, "q10": 2.30, "humidity_sens": 0.11, "opt_temp": 22.0},
}

def get_readiness_category(days: float) -> str:
    """Categorizes days remaining into user-friendly readiness buckets."""
    d = max(0.0, float(days))
    if d < 1.0:
        return "Ready Today"
    elif d < 2.0:
        return "1–2 Days"
    elif d < 3.0:
        return "2–3 Days"
    elif d < 5.0:
        return "3–5 Days"
    else:
        return "5+ Days"

def generate_synthetic_dataset(output_path: Path, random_seed: int = 42) -> pd.DataFrame:
    """Generates the full 21,000 synthetic dataset and saves it to CSV."""
    np.random.seed(random_seed)
    records = []
    sample_counter = 1

    # Split allocations per fruit (70% train, 15% val, 15% test)
    n_train = int(SAMPLES_PER_FRUIT * 0.70)      # 2,450
    n_val = int(SAMPLES_PER_FRUIT * 0.15)        # 525
    n_test = SAMPLES_PER_FRUIT - n_train - n_val # 525

    splits = (["train"] * n_train) + (["validation"] * n_val) + (["test"] * n_test)

    for fruit in FRUIT_CLASSES:
        bio = FRUIT_BIOLOGY[fruit]
        # Shuffle split assignment for this fruit
        fruit_splits = np.random.permutation(splits)

        for i in range(SAMPLES_PER_FRUIT):
            split_label = fruit_splits[i]

            # 1. Ripeness percentage: beta distribution scaled to [5.0%, 95.0%]
            # realistic post-harvest distribution with mild peak at mid-ripeness
            r_raw = np.random.beta(a=2.2, b=2.2)
            ripeness = float(np.round(5.0 + r_raw * 90.0, 2))

            # 2. Temperature: realistic room/storage range [18.0°C, 35.0°C]
            temp = float(np.round(np.random.uniform(18.0, 35.0), 2))

            # 3. Humidity: realistic range [45.0%, 85.0%]
            humidity = float(np.round(np.random.uniform(45.0, 85.0), 2))

            # 4. Biological Ripening Dynamics calculation
            # Deficit to eating ripe (defined around 80.0% ripeness)
            target_ripe = 80.0
            if ripeness >= target_ripe:
                # Already ripe or overripe; shelf-life window remaining before senescence
                # Approaches 0 days rapidly
                progress_remaining = max(0.0, (95.0 - ripeness) / 30.0) ** 1.8 * 0.35
            else:
                progress_remaining = ((target_ripe - ripeness) / target_ripe) ** 1.18

            # Arrhenius / Q10 temperature acceleration relative to 22.0°C
            # Higher temperature increases respiration rate, decreasing days remaining
            q10 = bio["q10"]
            temp_rate_factor = q10 ** ((temp - 22.0) / 10.0)

            # Humidity effect (dry air accelerates transpiration/wilting; optimal around 70%)
            # High humidity slightly extends firmness, but extremes trigger rapid softening
            hum_norm = (humidity - 65.0) / 20.0
            humidity_rate_factor = 1.0 - (bio["humidity_sens"] * hum_norm) + (0.04 * (hum_norm ** 2))

            # Combined physical expectation of remaining days
            base_days = bio["base_days"]
            days_expected = (base_days * progress_remaining) / (temp_rate_factor * humidity_rate_factor)

            # 5. Realistic Biological Variance & Noise (Prevents artificial R²=0.9999)
            # Individual fruit biological variability: ~8% log-normal spread
            indiv_variation = np.random.lognormal(mean=0.0, sigma=0.08)

            # Heteroscedastic noise: higher absolute variance for greener fruits with many days left
            noise_scale = 0.12 + 0.38 * max(0.0, (target_ripe - ripeness) / target_ripe)
            additive_noise = np.random.normal(loc=0.0, scale=noise_scale)

            # Occasional latent biological outlier (~1.5% chance, e.g. chill injury or bruising)
            outlier_offset = 0.0
            if np.random.rand() < 0.015:
                outlier_offset = np.random.choice([-1.2, 1.3]) * np.random.uniform(0.6, 1.0)

            final_days = days_expected * indiv_variation + additive_noise + outlier_offset

            # Clamp strictly to non-negative [0.0, 10.5] days
            final_days = max(0.0, min(10.5, float(final_days)))
            final_days = float(np.round(final_days, 2))

            category = get_readiness_category(final_days)

            records.append({
                "sample_id": f"RIP2_{sample_counter:05d}",
                "fruit_name": fruit,
                "ripeness_percentage": ripeness,
                "temperature_c": temp,
                "humidity_percent": humidity,
                "days_remaining": final_days,
                "readiness_category": category,
                "split": split_label,
            })
            sample_counter += 1

    df = pd.DataFrame(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Successfully generated {len(df):,} samples -> {output_path}")
    return df

if __name__ == "__main__":
    out_csv = Path(__file__).resolve().parent.parent / "data" / "model2_synthetic_dataset.csv"
    df = generate_synthetic_dataset(out_csv)
    print("\nDataset Split Summary:")
    print(df["split"].value_counts())
    print("\nFruit Counts:")
    print(df["fruit_name"].value_counts())
    print("\nDays Remaining Summary:")
    print(df["days_remaining"].describe())
    print("\nReadiness Category Distribution:")
    print(df["readiness_category"].value_counts())
