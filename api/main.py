"""LeadSight FastAPI backend serving multi-model inference, benchmarks, and Gemini assistant."""

from contextlib import asynccontextmanager
import csv
import io
import json
import os
from pathlib import Path

from typing import Literal
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    ModelsResponse,
    PredictionRequest,
    PredictionResponse,
)
from src.inference import build_sample_survey_rows, list_models, load_bundle, predict_and_explain, predict_batch

REPO_DIR = Path(__file__).resolve().parent.parent
CURVES_PATH = REPO_DIR / "docs" / "model_curves.json"
SUMMARY_PATH = REPO_DIR / "docs" / "production_model_summary.json"
INSIGHTS_PATH = REPO_DIR / "docs" / "epidemiology_insights.json"
ENV_PATH = REPO_DIR / ".env"


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(ENV_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = load_bundle()
    app.state.curves = (
        json.loads(CURVES_PATH.read_text(encoding="utf-8")) if CURVES_PATH.exists() else None
    )
    app.state.summary = (
        json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else None
    )
    app.state.insights = (
        json.loads(INSIGHTS_PATH.read_text(encoding="utf-8")) if INSIGHTS_PATH.exists() else None
    )
    yield


app = FastAPI(
    title="LeadSight Bangladesh API",
    description=(
        "Non-diagnostic childhood lead exposure screening API trained on Bangladesh MICS 2025 "
        "(n = 10,622 children aged 12–59 months; threshold >= 5 ug/dL)."
    ),
    version="1.2.0",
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


def _validate_geo(payload: PredictionRequest, bundle: dict) -> None:
    div_map = bundle["division_to_districts"]
    if payload.division_code not in div_map:
        raise HTTPException(status_code=422, detail=f"Unknown division_code: '{payload.division_code}'")
    valid_districts = {d["code"] for d in div_map[payload.division_code]}
    if payload.district_code not in valid_districts:
        raise HTTPException(
            status_code=422,
            detail=f"district_code '{payload.district_code}' does not belong to division '{payload.division_code}'.",
        )


def _build_chat_context(payload: PredictionRequest | None, bundle: dict) -> tuple[str, bool, dict | None]:
    if payload is None:
        return (
            "No child assessment has been submitted yet. Answer general questions about LeadSight "
            "(Bangladesh MICS 2025, n=10,622 children aged 12-59 months, 15 parent-accessible questions, "
            "4 models with Logistic Regression recommended at 0.7579 weighted ROC-AUC and 0.0181 ECE).",
            False,
            None,
        )

    _validate_geo(payload, bundle)
    res = predict_and_explain(payload.model_dump(), bundle, model_id=payload.model_id)
    div_name = bundle["division_labels"].get(payload.division_code, payload.division_code)
    dist_name = bundle["district_labels"].get(payload.district_code, payload.district_code)
    urgent = res["tier"] in ("Very High", "High")

    top_drivers = res["contributions"].head(6).to_dict(orient="records")
    ctx_obj = {
        "project": "LeadSight Bangladesh (MICS 2025, n=10,622 children 12-59 months, threshold >= 5 ug/dL)",
        "selected_model": res["model_name"],
        "model_auc": res["model_roc_auc_weighted"],
        "location": f"{dist_name}, {div_name} ({payload.area_type})",
        "child_age_months": payload.child_age_months,
        "estimated_risk_pct": res["probability_pct"],
        "national_weighted_avg_pct": res["national_weighted_avg_pct"],
        "risk_tier": res["tier"],
        "urgent_checkup_required": urgent,
        "top_factor_contributions": top_drivers,
        "simulated_modifiable_what_ifs": res["modifiable_scenarios"],
        "actionable_recommendations": res["recommendations"],
    }
    return json.dumps(ctx_obj, indent=2), urgent, res


def _grounded_fallback_reply(user_msg: str, res: dict | None, urgent: bool) -> str:
    if res is None:
        return (
            "LeadSight estimates childhood lead exposure risk (>= 5 ug/dL) for children aged 12–59 months "
            "using 15 parent-reported questions from Bangladesh MICS 2025 (n = 10,622). Run an assessment "
            "first so I can simulate which household changes lower this specific child's risk."
        )

    lines = [
        f"Based on your {res['model_name']} assessment, the child's estimated risk is "
        f"{res['probability_pct']:.1f}% ({res['tier']} Risk; national average {res['national_weighted_avg_pct']:.1f}%)."
    ]
    if urgent:
        lines.append(
            "Medical Checkup Priority: Because this child is in the "
            f"{res['tier']} Risk tier, schedule a checkup with a pediatrician and ask for a "
            "laboratory venous blood lead level (BLL) test. LeadSight is a screening estimate, not a diagnosis."
        )

    helpful = [s for s in res["modifiable_scenarios"] if not s["is_combined"] and s["delta_pp"] < 0]
    combined = next((s for s in res["modifiable_scenarios"] if s["is_combined"]), None)
    if helpful:
        top = helpful[:3]
        bullets = "; ".join(
            f"{s['action']} ({s['delta_pp']:+.1f} pp -> {s['new_probability_pct']:.1f}%)"
            for s in top
        )
        lines.append(f"Highest-impact modifiable changes simulated by your model: {bullets}.")
        if combined and combined["delta_pp"] < 0:
            lines.append(
                f"Combining all modifiable home/behavior changes shifts estimated risk to "
                f"{combined['new_probability_pct']:.1f}% ({combined['delta_pp']:+.1f} pp, {combined['new_tier']} Risk)."
            )
    else:
        lines.append(
            "Most risk here is driven by location/non-modifiable factors. Focus on wet-mopping dust, "
            "handwashing before meals, iron/calcium/vitamin-C-rich foods, and avoiding unregulated spices or cookware."
        )
    return "\n\n".join(lines)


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


@app.get("/api/v1/insights", tags=["Model Evidence"])
def get_epidemiology_insights():
    if app.state.insights is None:
        raise HTTPException(status_code=503, detail="Epidemiology insights file not loaded.")
    return app.state.insights


@app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_risk(payload: PredictionRequest):
    bundle = app.state.bundle
    _validate_geo(payload, bundle)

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
        modifiable_scenarios=res["modifiable_scenarios"],
        recommendations=res["recommendations"],
    )


@app.post("/api/v1/chat", response_model=ChatResponse, tags=["Assistant"])
def chat_with_leadsight(req: ChatRequest):
    bundle = app.state.bundle
    context_str, urgent, res = _build_chat_context(req.assessment, bundle)

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    model_name = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

    if not api_key:
        return ChatResponse(
            reply=_grounded_fallback_reply(req.message, res, urgent),
            source="grounded_fallback",
            model_used="local_rule_engine",
            requires_urgent_checkup=urgent,
        )

    system_instruction = (
        "You are LeadSight Assistant, a concise, evidence-grounded public-health guide for the "
        "LeadSight Bangladesh childhood lead screening system (MICS 2025, n=10,622 children aged 12-59 months).\n"
        "STRICT RULES:\n"
        "1. Answer ONLY using the provided LeadSight assessment JSON and general evidence-based lead-safety facts. "
        "NEVER invent percentages or risk reductions—quote ONLY the numbers in 'simulated_modifiable_what_ifs' and 'estimated_risk_pct'.\n"
        "2. If 'risk_tier' is 'Very High' or 'High', ALWAYS explicitly advise a pediatrician checkup and a laboratory "
        "venous blood lead level (BLL) test, and clearly state LeadSight is a statistical screening estimate, not a medical diagnosis.\n"
        "3. When asked what changes lower risk, prioritize the largest negative 'delta_pp' items from 'simulated_modifiable_what_ifs' "
        "and explain practical home steps clearly in 3-5 short bullets or concise paragraphs.\n"
        "4. Stay warm, clear, parent-friendly, and under 180 words.\n\n"
        f"CURRENT LEADSIGHT CONTEXT:\n{context_str}"
    )

    history_lines = [f"{t.role.upper()}: {t.content}" for t in req.history[-6:]]
    history_lines.append(f"USER: {req.message}")
    prompt_text = "\n".join(history_lines)

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt_text,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                max_output_tokens=450,
            ),
        )
        reply_text = (response.text or "").strip()
        if not reply_text:
            raise RuntimeError("Empty response from Gemini API.")
        return ChatResponse(
            reply=reply_text,
            source="gemini_api",
            model_used=model_name,
            requires_urgent_checkup=urgent,
        )
    except Exception as exc:
        print(f"[LeadSight Chat] Gemini API call failed ({model_name}): {exc}")
        return ChatResponse(
            reply=_grounded_fallback_reply(req.message, res, urgent),
            source="grounded_fallback",
            model_used=f"{model_name}_fallback",
            requires_urgent_checkup=urgent,
        )


@app.get("/api/v1/batch-template", tags=["Batch Research"])
def get_batch_template(format: Literal["csv", "json"] = Query("csv")):
    rows = build_sample_survey_rows(app.state.bundle)
    if format == "json":
        return PlainTextResponse(
            content=json.dumps(rows, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="leadsight_sample_survey_25.json"'},
        )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="leadsight_sample_survey_25.csv"'},
    )


@app.post("/api/v1/batch-predict", response_model=BatchPredictResponse, tags=["Batch Research"])
def batch_predict_survey(req: BatchPredictRequest):
    raw_rows: list[dict] = []
    if req.records is not None:
        raw_rows = req.records
    elif req.content is not None and req.content.strip():
        clean_text = req.content.lstrip("\ufeff").strip()
        if req.format == "json":
            try:
                parsed = json.loads(clean_text)
                if isinstance(parsed, dict) and isinstance(parsed.get("records"), list):
                    raw_rows = parsed["records"]
                elif isinstance(parsed, list):
                    raw_rows = parsed
                else:
                    raise HTTPException(status_code=422, detail="JSON upload must be an array of child objects.")
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Invalid JSON syntax: {exc}")
        else:
            reader = csv.DictReader(io.StringIO(clean_text))
            if not reader.fieldnames:
                raise HTTPException(status_code=422, detail="CSV file is missing a header row.")
            raw_rows = [dict(r) for r in reader if any(str(v or "").strip() for v in r.values())]
    else:
        raise HTTPException(status_code=422, detail="Provide either a non-empty CSV/JSON file or a records array.")

    if not raw_rows:
        raise HTTPException(status_code=422, detail="No data rows found in uploaded survey file.")
    if len(raw_rows) > 5000:
        raise HTTPException(status_code=422, detail="Batch limit is 5,000 rows per upload.")

    res = predict_batch(
        raw_rows=raw_rows,
        bundle=app.state.bundle,
        model_id=req.model_id,
        threshold=req.threshold,
    )
    return BatchPredictResponse(**res)
