# LeadSight Bangladesh

**Childhood Lead Exposure Risk Intelligence & Field Triage System (Bangladesh MICS 2025)**

LeadSight is a full-stack, non-diagnostic statistical screening platform trained on **Bangladesh MICS 2025 (MICS7)** microdata (`n = 10,622` children aged 12–59 months). Using **15 parent-accessible geographic, housing, and behavioral questions**, it estimates the probability of elevated blood lead levels (**BLL >= 5 ug/dL**) to prioritize confirmatory laboratory venous blood lead testing.

> **Clinical Scope Notice:** LeadSight is a population-level statistical screening and field-triage tool trained on cross-sectional survey data. It cannot replace a clinical venous blood lead level (BLL) test and does not provide a medical diagnosis.

---

## Key Empirical Findings & Model Performance

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Validated Cohort** | `n = 10,622` | 100% linkage of MICS7 `CH.sav` + `HH.sav` on `HH1/HH2` (ages 12–59 mo) |
| **Geographic Granularity** | `67 units` | 64 districts + Dhaka North, Dhaka South, and Chattogram City Corporations |
| **Weighted National Prevalence** | `38.51%` | Survey-weighted (`chblweight`) proportion with BLL >= 5 ug/dL |
| **Geographic Disparity Ratio** | `18.7x` | Narayanganj (`93.7%`) vs. Natore (`5.0%`) |
| **Production Model** | `L2 Logistic Regression` | Selected over HistGradientBoosting, Random Forest, and MLP for calibration & interpretability |
| **Weighted ROC-AUC (5-Fold PSU CV)** | `0.7579` | Primary Sampling Units strictly isolated across folds to prevent cluster leakage |
| **Expected Calibration Error (ECE)** | `0.0181` | Calibrated risk probabilities across 4 triage tiers (`Low`, `Moderate`, `High`, `Very High`) |
| **Within-District ROC-AUC** | `0.5475` | Reflects unmeasured micro-pathways (e.g., adulterated spices, cookware, dust) |
| **Automated API Test Suite** | `17 / 17 passing` | Covers health, geo lookup, 4-model inference, benchmarks, insights, chat fallback, and batch CSV/JSON |

---

## Application Modules

1. **01 — Parent Risk Screener:** 15-question child risk assessment across all 4 trained model families, exact per-child log-odds attribution, modifiable household counterfactual ("what-if") simulator, and a grounded AI guidance assistant (Gemini API with automatic local rule-engine fallback).
2. **02 — 4-Model Benchmark Lab:** Interactive 2x2 evaluation dashboard (ROC, Precision-Recall, Calibration curves, and live confusion-matrix metrics) with synchronized threshold (`tau`) inspection.
3. **03 — Spatial Map & Impact:** Interactive Bangladesh 8-division and 67-unit choropleth map paired with a 4-domain feature-weight donut chart and side-by-side 15-feature model weight vs. raw MICS 2025 association (`Cramer's V` / `|r|`), exposing geographic confounding (e.g., piped water and wall materials).
4. **04 — Batch Survey Research:** Drag-and-drop `.csv` / `.json` field-survey ingestion (up to 5,000 rows), automatic MICS district/division resolution, row-level Pydantic schema error isolation, live referral-threshold (`tau`, default `0.40`) stratification, and scored CSV export.
5. **05 — Methodology & Limits:** Cohort linkage protocol, proxy-confounder exclusions (piped natural gas, water filters, PCA wealth index), and clinical scope boundaries.

---

## Tech Stack & Repository Layout

* **Backend:** FastAPI, Uvicorn, Pydantic v2, scikit-learn, pandas, joblib (`api/`, `src/`)
* **Frontend:** React, Vite, Tailwind CSS, Lucide Icons (`frontend/`)
* **Artifacts & Research Samples:** Precomputed benchmark curves, epidemiology insights, and sample 25-child survey templates (`docs/`)
* **Tests:** `pytest` integration suite (`tests/test_api.py`)

---

## Quick Start (Local Development)

### 1. Environment Setup (Optional AI Chat)
```bash
cp .env.example .env
# Add your GEMINI_API_KEY inside .env if you want live Gemini chat.
# Without an API key, /api/v1/chat uses the built-in grounded rule engine.
```

### 2. Run Backend & Frontend (Two Terminals)

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```bash
cd ~/LeadSight && python -m uvicorn api.main:app --reload
```

**Terminal 2 — Vite Frontend (`http://localhost:5173`):**
```bash
cd ~/LeadSight/frontend && npm run dev
```

### 3. Run Automated Tests
```bash
cd ~/LeadSight && python -m pytest -v
```

---

## Core API Endpoints

* `GET /health` — Service health, loaded cohort size, and production ROC-AUC
* `GET /api/v1/geo` — 8 divisions and 67 districts/City Corporations lookup
* `GET /api/v1/models` — Metadata and weighted CV metrics for all 4 models
* `POST /api/v1/predict` — Single-child risk probability, tier, local attribution, counterfactuals, and recommendations
* `GET /api/v1/benchmarks` — 4-model ROC, PR, calibration, and threshold curves
* `GET /api/v1/insights` — Spatial prevalence, 15-feature weight vs. correlation, and OOF risk tiers
* `POST /api/v1/batch-predict` — Vectorized CSV/JSON survey cohort scoring with partial-error isolation
* `GET /api/v1/batch-template?format=csv|json` — Schema-compliant 25-child sample survey export
* `POST /api/v1/chat` — Context-grounded parent guidance assistant
