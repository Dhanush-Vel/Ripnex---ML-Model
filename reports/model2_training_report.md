# RIPENX Model 2 — Remaining Ripening Days Training Report

## 1. Executive Summary
- **Model Purpose**: Predict remaining days until fruit reaches optimal eating ripeness.
- **Inputs**: Fruit Name, Ripeness Percentage (0–100%), Temperature (°C), Humidity (%).
- **Primary Regression Target**: `days_remaining` (continuous float $\ge 0.0$).
- **Categorical Output**: `readiness_category` (Ready Today, 1–2 Days, 2–3 Days, 3–5 Days, 5+ Days).
- **Selected Best Model**: **LightGBM**
- **Test Performance (Unseen Split)**:
  - **MAE**: **0.268 days** (~6.4 hours)
  - **RMSE**: **0.381 days**
  - **R²**: **0.9509**
  - **Median Absolute Error**: **0.187 days**
  - **Max Error**: **2.462 days**
- **Model Size**: **412.3 KB** (ideal for Raspberry Pi 4B)
- **Inference Latency**: **0.002 ms per sample**

---

## 2. Candidate Model Comparison (Validation Split)

| Model | Val RMSE (days) | Val MAE (days) | Val R² | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: |
| **LightGBM** | 0.371 | 0.265 | 0.9578 | 0.103 |
| **GradientBoostingRegressor** | 0.372 | 0.265 | 0.9575 | 1.585 |
| **XGBoost** | 0.372 | 0.264 | 0.9575 | 0.145 |
| **HistGradientBoostingRegressor** | 0.374 | 0.265 | 0.9571 | 0.316 |
| **ExtraTreesRegressor** | 0.381 | 0.269 | 0.9555 | 0.112 |
| **RandomForestRegressor** | 0.384 | 0.273 | 0.9547 | 0.185 |
| **Linear Regression** | 0.730 | 0.496 | 0.8366 | 0.006 |
| **Ridge Regression** | 0.730 | 0.496 | 0.8366 | 0.005 |

---

## 3. Per-Fruit Performance on Unseen Test Split

| Fruit | Samples | MAE (days) | RMSE (days) | R² | Median AE (days) | Max Error (days) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Guava** | 525 | 0.229 | 0.323 | 0.9058 | 0.157 | 1.329 |
| **Mango** | 525 | 0.247 | 0.336 | 0.9374 | 0.185 | 1.464 |
| **Banana** | 525 | 0.251 | 0.349 | 0.9196 | 0.184 | 1.484 |
| **Papaya** | 525 | 0.254 | 0.357 | 0.9017 | 0.176 | 1.618 |
| **Orange** | 525 | 0.296 | 0.431 | 0.9480 | 0.195 | 2.462 |
| **Apple** | 525 | 0.329 | 0.466 | 0.9591 | 0.217 | 1.937 |

---

## 4. Methodology & Biological Grounding
- **Non-Linear Kinetics**: Days remaining decreases non-linearly as fruit approaches 80% ripeness.
- **Arrhenius / Q10 Temperature Dynamics**: Temperature acceleration ($Q_{10} \approx 1.7 - 2.3$) doubles ripening rates for every 10°C rise.
- **Humidity Effect**: Moderate humidity preserves freshness; low humidity accelerates transpiration.
- **Noise & Variance**: Realistic heteroscedastic noise and individual variability (8%) prevent artificial R²=0.9999.
- **Raspberry Pi 4B Readiness**: Sub-millisecond CPU inference latency, zero GPU dependencies, and ultra-compact joblib artifact.
