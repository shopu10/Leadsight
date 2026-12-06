"""Strict Pydantic v2 request and response contracts for the LeadSight API."""

from typing import Literal
from pydantic import BaseModel, Field

ModelId = Literal[
    "logistic_regression",
    "hist_gradient_boosting",
    "random_forest",
    "mlp_neural_net",
]


class PredictionRequest(BaseModel):
    """15-question parent-accessible input payload (validated for 12-59 months)."""

    model_id: ModelId = Field(
        "logistic_regression",
        description="Selected model for inference (defaults to production Logistic Regression).",
    )

    child_age_months: float = Field(..., ge=12.0, le=59.0)
    mother_education_ord: float = Field(..., ge=0.0, le=5.0)
    sleeping_rooms_capped: float = Field(..., ge=1.0, le=4.0)
    pica_freq_ord: float = Field(..., ge=1.0, le=4.0)
    contact_surma_ord: float = Field(..., ge=1.0, le=4.0)

    nearby_battery_yes: Literal[0, 1] = Field(0)
    nearby_ewaste_yes: Literal[0, 1] = Field(0)
    nearby_auto_jewelry_yes: Literal[0, 1] = Field(0)
    nearby_unsure_any: Literal[0, 1] = Field(0)
    contact_high_risk_job: Literal[0, 1] = Field(0)
    contact_unsure_any: Literal[0, 1] = Field(0)

    child_sex: Literal["Male", "Female"]
    area_type: Literal["Urban", "Rural"]
    division_code: str = Field(..., min_length=1, max_length=4)
    district_code: str = Field(..., min_length=1, max_length=4)
    floor_group: Literal[
        "Natural_Earth_Dung", "Finished_Cement", "Finished_Tiles_Other", "Rudimentary_Other"
    ]
    wall_group: Literal[
        "Natural_Mud_Bamboo", "Tin", "Bricks", "Cement_Concrete", "Other_Wood"
    ]
    interior_paint: Literal["No_Paint", "Good_Paint", "Peeling_Paint"]
    water_source_group: Literal[
        "Tubewell_Shallow",
        "Tubewell_Deep",
        "Piped_Dwelling_Yard",
        "Piped_Shared_Public",
        "Other_Water_Source",
    ]


class FactorContribution(BaseModel):
    Factor: str
    LogOdds_Shift: float
    Odds_Multiplier: float
    Direction: Literal["Increases Risk", "Protective", "Minimal Effect"]


class ModifiableScenario(BaseModel):
    action: str
    new_probability_pct: float
    delta_pp: float
    new_tier: Literal["Low", "Moderate", "High", "Very High"]
    is_combined: bool = False


class RecommendationItem(BaseModel):
    priority: str
    title: str
    detail: str


class PredictionResponse(BaseModel):
    model_id: ModelId
    model_name: str
    explanation_type: Literal["exact_log_odds", "marginal_perturbation"]
    model_roc_auc_weighted: float
    model_ece_weighted: float
    probability: float
    probability_pct: float
    national_weighted_avg_pct: float
    tier: Literal["Low", "Moderate", "High", "Very High"]
    oof_observed_weighted_pct: float | None = None
    oof_n_children: int | None = None
    decomposition_error: float | None = None
    contributions: list[FactorContribution]
    modifiable_scenarios: list[ModifiableScenario] = []
    recommendations: list[RecommendationItem]


class ModelOption(BaseModel):
    id: ModelId
    name: str
    recommended: bool
    interpretable: bool
    description: str
    roc_auc_weighted: float
    brier_weighted: float
    ece_weighted: float


class ModelsResponse(BaseModel):
    default_model_id: ModelId
    models: list[ModelOption]


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    assessment: PredictionRequest | None = None
    history: list[ChatTurn] = Field(default_factory=list, max_length=10)


class ChatResponse(BaseModel):
    reply: str
    source: Literal["gemini_api", "grounded_fallback"]
    model_used: str
    requires_urgent_checkup: bool


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    curves_loaded: bool
    n_children: int
    roc_auc_weighted: float


class BatchPredictRequest(BaseModel):
    """Batch survey scoring request supporting raw CSV text, JSON text, or JSON record arrays."""

    model_id: ModelId = Field("logistic_regression")
    threshold: float = Field(0.40, ge=0.05, le=0.95)
    format: Literal["csv", "json"] = Field("csv")
    content: str | None = Field(None, description="Raw CSV or JSON file contents.")
    records: list[dict] | None = Field(None, description="Direct list of survey record objects.")


class BatchRowResult(BaseModel):
    row_number: int
    child_id: str
    division_name: str
    district_name: str
    area_type: str
    child_age_months: float
    child_sex: str
    probability: float
    probability_pct: float
    tier: Literal["Low", "Moderate", "High", "Very High"]
    flagged: bool
    top_driver: str
    recommended_action: str


class BatchRowError(BaseModel):
    row_number: int
    child_id: str
    error: str


class BatchTierCount(BaseModel):
    tier: Literal["Low", "Moderate", "High", "Very High"]
    count: int
    pct: float


class BatchDistrictSummary(BaseModel):
    district_name: str
    division_name: str
    n: int
    mean_risk_pct: float
    high_very_high_count: int
    flagged_count: int


class BatchFactorPrevalence(BaseModel):
    factor: str
    exposed_count: int
    exposed_pct: float


class BatchPredictResponse(BaseModel):
    model_id: ModelId
    model_name: str
    threshold: float
    total_rows: int
    valid_rows: int
    invalid_rows: int
    mean_probability_pct: float
    median_probability_pct: float
    national_weighted_avg_pct: float
    flagged_count: int
    flagged_pct: float
    high_very_high_count: int
    high_very_high_pct: float
    tier_counts: list[BatchTierCount]
    district_summary: list[BatchDistrictSummary]
    factor_prevalence: list[BatchFactorPrevalence]
    results: list[BatchRowResult]
    errors: list[BatchRowError]
