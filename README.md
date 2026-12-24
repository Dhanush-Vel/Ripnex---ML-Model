# RIPENX — AI-Powered Non-Invasive Fruit Ripeness Detection & Shelf-Life Estimation

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-orange.svg)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.5%2B-green.svg)](https://lightgbm.readthedocs.io/)
[![Tests](https://img.shields.io/badge/pytest-automated%20suite-brightgreen.svg)](tests/)
[![Edge Ready](https://img.shields.io/badge/Edge-Raspberry%20Pi%204B%20Ready-red.svg)](#7-edge-deployment--performance)

> **Executive Summary:** **RIPENX** is a lightweight, dual-model cascading machine learning system that predicts fruit **ripeness percentage (0–100%)**, **ripeness stage** (`UNRIPE`, `RIPE`, `OVERRIPE`), **estimated days remaining** until optimal consumption/spoilage transition, and a human-readable **readiness category** — all non-invasively using gas-sensor (ethylene/VOC) and ambient environmental readings. Combined model size is under **715 KB** with **sub-2 ms** CPU inference latency, making it ideal for real-time IoT and edge deployments such as Raspberry Pi 4B.

---

## 1. Problem Statement & How It Works

Traditional fruit quality checks are either subjective (visual inspection) or destructive (penetrometer/brix testing). **RIPENX** automates and standardizes this process through a **two-stage cascading ML pipeline**:

1. **Stage 1 — Ripeness Estimation (Model 1):**
   Takes the identified **fruit name** and the **ME3-C2H4 ethylene gas sensor response** to estimate the current **ripeness percentage** (`0%–100%`) and classify it into a discrete **ripeness stage**:
   - `UNRIPE`: `0.0% ≤ ripeness < 40.0%`
   - `RIPE`: `40.0% ≤ ripeness < 80.0%`
   - `OVERRIPE`: `80.0% ≤ ripeness ≤ 100.0%`
2. **Stage 2 — Shelf-Life / Remaining Days Estimation (Model 2):**
   Consumes the **fruit name**, the **predicted ripeness percentage** from Model 1, plus ambient **temperature (°C)** and **relative humidity (%)** (e.g., DHT11/BME280) to predict the continuous **days remaining** (`≥ 0.0`) and map it to a **readiness category**:
   - `Ready Today`: `0 – 1 day`
   - `1–2 Days`: `1 – 2 days`
   - `2–3 Days`: `2 – 3 days`
   - `3–5 Days`: `3 – 5 days`
   - `5+ Days`: `5+ days`

**Supported Fruit Classes (6):** `Mango`, `Banana`, `Apple`, `Orange`, `Papaya`, `Guava`

---

## 2. System Architecture

```mermaid
flowchart TD
    A["Camera / Visual Input (Fruit Name)"] --> M1
    B["ME3-C2H4 Sensor (Ethylene Response)"] --> M1

    subgraph M1["Model 1 — Ripeness Estimation (FROZEN)"]
        M1P["Preprocessing Pipeline (One-Hot + Numeric)"] --> M1R["HistGradientBoostingRegressor (302 KB)"]
    end

    M1R --> O1["Ripeness % (0–100%) & Stage (UNRIPE / RIPE / OVERRIPE)"]

    O1 --> M2
    A --> M2
    C["Temp Sensor (°C)"] --> M2
    D["Humidity Sensor (%)"] --> M2

    subgraph M2["Model 2 — Shelf-Life Prediction"]
        M2P["Preprocessing Pipeline (One-Hot + Numeric)"] --> M2R["LightGBM Regressor (412 KB)"]
    end

    M2R --> OUT["Final Output: Ripeness %, Stage, Days Remaining, Readiness Category"]
```

### Architectural Highlights
- **Zero Data Leakage:** Strict `train` (14,700) / `validation` (3,150) / `test` (3,150) splits with preprocessing encapsulated inside `scikit-learn` `Pipeline` objects.
- **Input Validation Layer:** Both prediction APIs validate fruit class names, numeric types, and physical bounds (ripeness `0–100%`, temperature, humidity) and clamp negative day predictions to `0.0`.
- **Single-Call Orchestration:** `src.ripenx_pipeline.analyze_fruit()` executes Model 1 → Model 2 end-to-end and reports pipeline latency in milliseconds.
- **Reproducibility:** Fixed `RANDOM_STATE = 42`, versioned JSON metadata (`models/model_metadata.json`, `models/model2_metadata.json`), and automated evaluation reports.

---

## 3. Technology Stack & What Was Done

| Category | Technologies / Tools | Purpose in RIPENX |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core ML engineering, data processing, CLI, and testing |
| **ML Frameworks** | `scikit-learn ≥ 1.5`, `lightgbm ≥ 4.5`, `xgboost ≥ 2.1` | Pipeline construction, model training, benchmarking, and inference |
| **Data Engineering** | `pandas ≥ 2.2`, `numpy ≥ 2.0` | Dataset loading, validation, schema checks, and vectorized metrics |
| **Model Persistence** | `joblib ≥ 1.4` | Serializing complete end-to-end pipelines (`.joblib`) |
| **Visualization** | `matplotlib ≥ 3.9` | Residual plots, actual-vs-predicted curves, and model comparison charts |
| **Quality Assurance** | `pytest ≥ 8.0` | Automated unit, validation, leakage, and integration tests |

### Engineering Work Completed
- Built and validated two **21,000-sample** datasets (one for ripeness estimation, one for shelf-life estimation).
- Benchmarked **6 candidate algorithms** for Model 1 and **8 candidate algorithms** for Model 2 on identical validation splits.
- Selected optimal production baselines (`HistGradientBoostingRegressor` for Model 1; `LightGBM` for Model 2) balancing accuracy, speed, and artifact size.
- Generated full test reports, per-fruit error analyses, and publication-ready diagnostic plots in `reports/figures/`.
- Implemented programmatic APIs, CLI runners, interactive consoles, and an end-to-end cascading pipeline.
- Added automated test suites covering dataset integrity, leakage prevention, edge-case clamping, input validation, and integrated inference.

---

## 4. Datasets & Synthetic Data Disclaimer

| Property | Model 1 Dataset | Model 2 Dataset |
| :--- | :--- | :--- |
| **File** | `data/RIPENX_Ripeness_Synthetic_Dataset_21000.csv` | `data/model2_synthetic_dataset.csv` |
| **Total Samples** | 21,000 (3,500 per fruit) | 21,000 (3,500 per fruit) |
| **Split Ratio** | 70% Train (14,700) / 15% Val (3,150) / 15% Test (3,150) | 70% Train (14,700) / 15% Val (3,150) / 15% Test (3,150) |
| **Input Features** | `fruit_name`, `ethylene_response` | `fruit_name`, `ripeness_percentage`, `temperature_c`, `humidity_percent` |
| **Target** | `ripeness_percentage` (0–100%) | `days_remaining` (≥ 0.0 days) |
| **Derived Labels** | `ripeness_stage` | `readiness_category` |

> **Important Disclaimer:** Both datasets are **synthetic** and are used to design, validate, and benchmark the ML pipelines. Synthetic values do not represent physical ME3-C2H4 voltage/ppm calibration curves or empirical shelf-life curves. Real sensor calibration data (ME3-C2H4 + DHT11/BME280) should replace these datasets prior to field deployment.

---

## 5. Models Used, Accuracy & Benchmark Results

### 5.1 Model 1 — Ripeness Percentage & Stage (`FROZEN`)
- **Selected Algorithm:** `HistGradientBoostingRegressor` (`models/ripeness_model.joblib`, **302 KB**)
- **Unseen Test Set (3,150 samples):**
  - **R² Score:** `0.9895`
  - **MAE:** `2.35%` (percentage points)
  - **RMSE:** `2.96%`
  - **Median Absolute Error:** `2.00%`
  - **Max Error:** `10.14%`
  - **Stage Classification Accuracy:** **`95.08%`**

#### Model 1 Algorithm Comparison (Validation Split)
| Rank | Algorithm | Val MAE (%) | Val RMSE (%) | Val R² | Median AE (%) | Train Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **HistGradientBoostingRegressor** | **2.3413** | **2.9376** | **0.9898** | 2.0271 | 0.192 |
| 2 | Gradient Boosting Regressor | 2.3482 | 2.9390 | 0.9898 | 2.0055 | 0.603 |
| 3 | Extra Trees Regressor | 2.3575 | 2.9454 | 0.9898 | 1.9974 | 0.078 |
| 4 | Random Forest Regressor | 2.4671 | 3.0953 | 0.9887 | 2.0706 | 0.138 |
| 5 | Linear Regression | 3.4239 | 4.4823 | 0.9763 | 2.6571 | 0.017 |
| 6 | Ridge Regression | 3.4245 | 4.4833 | 0.9763 | 2.6591 | 0.009 |

#### Model 1 Per-Fruit Accuracy (Test Split, 525 samples each)
| Fruit | MAE (%) | RMSE (%) | R² | Stage Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Mango** | 2.29 | 2.93 | 0.9894 | 96.38% |
| **Apple** | 2.33 | 2.87 | 0.9901 | 93.14% |
| **Banana** | 2.35 | 2.94 | 0.9897 | 96.38% |
| **Papaya** | 2.36 | 3.00 | 0.9894 | 94.67% |
| **Guava** | 2.37 | 2.99 | 0.9891 | 95.05% |
| **Orange** | 2.43 | 3.00 | 0.9894 | 94.86% |

---

### 5.2 Model 2 — Remaining Ripening Days
- **Selected Algorithm:** `LightGBM` (`LGBMRegressor`, `models/days_remaining_model.joblib`, **412 KB**)
- **Unseen Test Set (3,150 samples):**
  - **R² Score:** `0.9509`
  - **MAE:** `0.268 days` (~6.4 hours)
  - **RMSE:** `0.381 days`
  - **Median Absolute Error:** `0.187 days` (~4.5 hours)
  - **Max Error:** `2.462 days`
  - **Per-Sample Latency:** `0.002 ms`

#### Model 2 Algorithm Comparison (Validation Split)
| Rank | Algorithm | Val RMSE (days) | Val MAE (days) | Val R² | Median AE (days) | Train Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **LightGBM** | **0.3709** | **0.2648** | **0.9578** | 0.1897 | 0.103 |
| 2 | GradientBoostingRegressor | 0.3721 | 0.2649 | 0.9575 | 0.1849 | 1.585 |
| 3 | XGBoost | 0.3725 | 0.2639 | 0.9575 | 0.1832 | 0.145 |
| 4 | HistGradientBoostingRegressor | 0.3739 | 0.2651 | 0.9571 | 0.1823 | 0.316 |
| 5 | ExtraTreesRegressor | 0.3810 | 0.2694 | 0.9555 | 0.1866 | 0.112 |
| 6 | RandomForestRegressor | 0.3843 | 0.2728 | 0.9547 | 0.1885 | 0.185 |
| 7 | Linear Regression | 0.7300 | 0.4964 | 0.8366 | 0.3401 | 0.006 |
| 8 | Ridge Regression | 0.7300 | 0.4965 | 0.8366 | 0.3401 | 0.005 |

#### Model 2 Per-Fruit Accuracy (Test Split, 525 samples each)
| Fruit | MAE (days) | RMSE (days) | R² | Median AE (days) | Max Error (days) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Guava** | 0.229 | 0.323 | 0.9058 | 0.157 | 1.329 |
| **Mango** | 0.247 | 0.336 | 0.9374 | 0.185 | 1.464 |
| **Banana** | 0.251 | 0.349 | 0.9196 | 0.184 | 1.484 |
| **Papaya** | 0.254 | 0.357 | 0.9017 | 0.177 | 1.618 |
| **Orange** | 0.296 | 0.431 | 0.9480 | 0.195 | 2.462 |
| **Apple** | 0.329 | 0.466 | 0.9591 | 0.217 | 1.937 |

---

## 6. Repository Structure

```text
RIPENX/
├── data/                        # Synthetic datasets (Model 1 & Model 2, 21,000 rows each)
├── models/                      # Serialized pipelines (.joblib) & metadata (.json)
├── reports/                     # Benchmark CSVs, test metrics JSON, reports & figures/
├── src/
│   ├── config.py                # Shared constants, fruit classes & paths
│   ├── preprocessing.py         # Model 1 data loading & preprocessing
│   ├── train.py / evaluate.py   # Model 1 training & evaluation scripts
│   ├── predict.py               # Model 1 inference API
│   ├── model2_preprocessing.py  # Model 2 data loading & preprocessing
│   ├── model2_train.py          # Model 2 training & benchmarking
│   ├── model2_evaluate.py       # Model 2 evaluation script
│   ├── model2_predict.py        # Model 2 inference API
│   ├── ripenx_pipeline.py       # End-to-end cascading inference (Model 1 → Model 2)
│   └── utils.py                 # Helper utilities & metric calculations
├── tests/                       # Automated pytest unit & integration tests
├── test_model.py                # Model 1 CLI runner
├── test_model2.py               # Model 2 CLI runner
├── interactive_test.py          # Model 1 interactive console
├── interactive_model2_test.py   # Model 2 interactive console
├── requirements.txt             # Python dependencies
└── README.md
```

---

## 7. Edge Deployment & Performance

- **Compact Footprint:** Total serialized size is **~714 KB** (`302 KB` Model 1 + `412 KB` Model 2).
- **CPU-Only Execution:** Runs natively via `scikit-learn` and `LightGBM` ARM wheels with zero GPU dependency.
- **Real-Time Latency:** End-to-end cascading inference executes in **< 2 ms** per sample.
- **Integration Ready:** Clean Python dictionary outputs make it straightforward to wrap in a FastAPI or Flask microservice on a Raspberry Pi 4B.

---

## 8. Contributor

- **Dhanush Dhamodharan** — Contributor & Developer ([GitHub](https://github.com/Dhanush-Vel))

---

## 9. Quick Start — How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run full interactive pipeline (Model 1 + Model 2)
python -m src.ripenx_pipeline

# 3. Interactive consoles (individual models)
python interactive_test.py           # Model 1
python interactive_model2_test.py    # Model 2

# 4. Single CLI predictions
python test_model.py --fruit Mango --ethylene 0.82
python test_model2.py --fruit Mango --ripeness 64 --temperature 29 --humidity 68

# 5. Run automated tests
pytest -v
```
