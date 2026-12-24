# RIPENX Model 1 — Ripeness Percentage & Stage Estimation Report

> **Status**: FROZEN & VALIDATED (Production Pipeline Baseline)

---

## 1. Model Overview
- **Model Purpose**: Non-invasive estimation of fruit ripeness percentage and categorical ripeness stage.
- **Inputs**:
  1. `fruit_name`: Mango, Banana, Apple, Orange, Papaya, Guava
  2. `ethylene_response`: ME3-C2H4 sensor voltage / VOC response
- **Outputs**:
  1. `ripeness_percentage`: 0.0% – 100.0%
  2. `ripeness_stage`:
     - `UNRIPE`: 0.0% <= percentage < 40.0%
     - `RIPE`: 40.0% <= percentage < 80.0%
     - `OVERRIPE`: 80.0% <= percentage <= 100.0%

---

## 2. Model Baseline Performance (Unseen Test Split)
- **Selected Best Algorithm**: `HistGradientBoostingRegressor`
- **Trained Pipeline**: `models/ripeness_model.joblib` (302 KB)
- **Dataset Size**: 21,000 synthetic samples (14,700 train / 3,150 val / 3,150 test)
- **Validation Metrics**:
  - MAE: **2.34%**
  - RMSE: **2.94%**
  - R²: **0.9898**
- **Unseen Test Metrics**:
  - MAE: **2.35 percentage points**
  - RMSE: **2.96 percentage points**
  - R²: **0.9895**
  - Max Error: **10.14%**
  - Median Absolute Error: **2.00%**
  - Ripeness Stage Classification Accuracy: **95.08%**

---

## 3. Per-Fruit Performance (Test Split)
| Fruit | Samples | MAE (%) | RMSE (%) | R² | Stage Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mango** | 525 | 2.29 | 2.93 | 0.9894 | 96.38% |
| **Apple** | 525 | 2.33 | 2.87 | 0.9901 | 93.14% |
| **Banana** | 525 | 2.35 | 2.94 | 0.9897 | 96.38% |
| **Papaya** | 525 | 2.36 | 3.00 | 0.9894 | 94.67% |
| **Guava** | 525 | 2.37 | 2.99 | 0.9891 | 95.05% |
| **Orange** | 525 | 2.43 | 3.00 | 0.9894 | 94.86% |
