# LeadSight Bangladesh

![LeadSight CI](https://github.com/shopu10/Leadsight/actions/workflows/ci.yml/badge.svg)

**Childhood Lead Exposure Risk Intelligence System** built on Bangladesh MICS 2025 (`MICS7`, n = 10,622 children aged 12–59 months).

> **Medical Notice:** LeadSight is a statistical screening triage tool, **not** a clinical diagnosis. It cannot replace a venous blood lead test.

---

## Architecture

* **Backend (`api/`):** FastAPI inference engine with Pydantic input validation (`12–59` months enforced) and an 8-test `pytest` suite (`tests/test_api.py`).
* **Frontend (`frontend/`):** React + Vite + Tailwind CSS dashboard (`Clinical Porcelain` + `Deep Petrol Teal`) featuring the 15-question Parent Risk Screener, exact log-odds factor attribution, and an interactive 4-model benchmark simulator.
* **DevOps:** GitHub Actions CI (`.github/workflows/ci.yml`) + Docker/Nginx container stack (`docker-compose.yml`).

---

## 3-Stage Feature Selection (Parent-Mode)

1. **Parent-Accessible Only:** Filtered 1,000+ raw MICS7 columns down to 15 questions an ordinary parent can answer at home without lab tests.
2. **Confounding Audit:** Excluded piped natural gas, water filters, and PCA wealth index because they act as urban industrial-corridor proxies rather than causal lead sources.
3. **Soil Lab Cost-Benefit Proof:** Adding lab soil heavy-metal assays (`S_Lead`, `S_As`, `S_Cd`, `S_Hg`) improved weighted ROC-AUC by only `+0.0017` (`0.7550` -> `0.7567`), proving parent-reported screening achieves virtually the same performance at zero lab cost.

---

## 4-Model Benchmark (5-Fold PSU-Grouped CV)

| Model Family | Weighted ROC-AUC | Status |
| :--- | :---: | :--- |
| **Logistic Regression** | **0.7591** *(0.7579 prod)* | **Production Winner** (Best ranking, calibration ECE `0.0181`, full transparency) |
| **HistGradientBoosting** | 0.7505 | Runner-up |
| **Random Forest** | Lower | Overfits noisy district categories |
| **MLP Neural Network** | Lower | Higher complexity, weaker calibration |

*Honest Scope Limit:* National discrimination is strong (`0.7579`), while within-district discrimination is `0.5475` due to unmeasured micro-pathways (e.g., adulterated spices, leaching cookware).

---

## Quick Start

### Option 1: Docker (One Command)
```bash
docker compose up --build
```
* Web App: `http://localhost:3000`
* API Docs: `http://localhost:8000/docs`

### Option 2: Local Development (2 Terminals)
```bash
# Terminal 1 (Backend)
python -m uvicorn api.main:app --reload

# Terminal 2 (Frontend)
cd frontend && npm install && npm run dev
```
* Web App: `http://localhost:5173`
* Run Tests: `python -m pytest -v`
