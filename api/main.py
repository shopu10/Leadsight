"""LeadSight FastAPI backend serving multi-model calibrated lead-risk inference and benchmarks."""

from contextlib import asynccontextmanager
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import HealthResponse, ModelsResponse, PredictionRequest, PredictionResponse
from src.inference import list_models, load_bundle, predict_and_explain

REPO_DIR = Path(__file__).resolve().parent.parent
CURVES_PATH = REPO_DIR / "docs" / "model_curves.json"
SUMMARY_PATH = REPO_DIR / "docs" / "production_model_summary.json"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = load_bundle()
    app.state.curves = (
        json.loads(CURVES_PATH.read_text(encoding="utf-8")) if CURVES_PATH.exists() else None
    )
    app.state.summary = (
        json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else None
    )
    yield


app = FastAPI(
    title="LeadSight Bangladesh API",
    description=(
        "Non-diagnostic childhood lead exposure screening API trained on Bangladesh MICS 2025 "
        "(n = 10,622 children aged 12–59 months; threshold >= 5 ug/dL)."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    bundle = app.state.bundle
    metrics = bundle["metrics"]
    return HealthResponse(
        status="ok",
        model_loaded=bundle is not None,
        curves_loaded=app.state.curves is not None,
        n_children=metrics["n_children"],
        roc_auc_weighted=metrics["roc_auc_weighted"],
    )


@app.get("/api/v1/geo", tags=["Reference"])
def get_geo_lookup():
    bundle = app.state.bundle
    return {
        "division_labels": bundle["division_labels"],
        "district_labels": bundle["district_labels"],
        "division_to_districts": bundle["division_to_districts"],
    }


@app.get("/api/v1/models", response_model=ModelsResponse, tags=["Inference"])
def get_models():
    bundle = app.state.bundle
    return ModelsResponse(
        default_model_id=bundle.get("default_model_id", "logistic_regression"),
        models=list_models(bundle),
    )


@app.get("/api/v1/benchmarks", tags=["Model Evidence"])
def get_benchmarks():
    if app.state.curves is None:
        raise HTTPException(status_code=503, detail="Benchmark curves file not loaded.")
    bundle = app.state.bundle
    return {
        "production_metrics": bundle["metrics"],
        "oof_risk_tiers": bundle["risk_tiers"]["oof_validation"],
        "curves": app.state.curves,
        "non_geographic_odds_ratios": (
            app.state.summary.get("non_geographic_odds_ratios", [])
            if app.state.summary
            else []
        ),
    }


@app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_risk(payload: PredictionRequest):
    bundle = app.state.bundle
    div_map = bundle["division_to_districts"]

    if payload.division_code not in div_map:
        raise HTTPException(status_code=422, detail=f"Unknown division_code: '{payload.division_code}'")

    valid_districts = {d["code"] for d in div_map[payload.division_code]}
    if payload.district_code not in valid_districts:
        raise HTTPException(
            status_code=422,
            detail=f"district_code '{payload.district_code}' does not belong to division '{payload.division_code}'.",
        )

    res = predict_and_explain(payload.model_dump(), bundle, model_id=payload.model_id)
    return PredictionResponse(
        model_id=res["model_id"],
        model_name=res["model_name"],
        explanation_type=res["explanation_type"],
        model_roc_auc_weighted=res["model_roc_auc_weighted"],
        model_ece_weighted=res["model_ece_weighted"],
        probability=res["probability"],
        probability_pct=res["probability_pct"],
        national_weighted_avg_pct=res["national_weighted_avg_pct"],
        tier=res["tier"],
        oof_observed_weighted_pct=res["oof_observed_weighted_pct"],
        oof_n_children=res["oof_n_children"],
        decomposition_error=res["decomposition_error"],
        contributions=res["contributions"].to_dict(orient="records"),
        recommendations=res["recommendations"],
    )
