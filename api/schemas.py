"""Strict Pydantic v2 request and response contracts for the LeadSight API."""

from typing import Literal
from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """15-question parent-accessible input payload (validated for 12-59 months)."""

    # Continuous / ordinal features
    child_age_months: float = Field(
        ..., ge=12.0, le=59.0, description="Child age in months (strictly 12 to 59)."
    )
    mother_education_ord: float = Field(
        ..., ge=0.0, le=5.0, description="0=None/Pre-primary, 1=Primary, 2=Lower Sec, 3=SSC, 4=HSC, 5=Higher."
    )
    sleeping_rooms_capped: float = Field(
        ..., ge=1.0, le=4.0, description="Number of rooms used for sleeping (capped at 4)."
    )
    pica_freq_ord: float = Field(
        ..., ge=1.0, le=4.0, description="1=Not at all, 2=<1/week, 3=1+/week, 4=Almost daily."
    )
    contact_surma_ord: float = Field(
        ..., ge=1.0, le=4.0, description="1=Not at all, 2=<1/week, 3=1+/week, 4=Almost daily."
    )

    # Unscaled binary exposure flags
    nearby_battery_yes: Literal[0, 1] = Field(0, description="Battery making/melting/breaking workshop nearby.")
    nearby_ewaste_yes: Literal[0, 1] = Field(0, description="E-waste recycling nearby.")
    nearby_auto_jewelry_yes: Literal[0, 1] = Field(0, description="Auto repair or jewelry workshop nearby.")
    nearby_unsure_any: Literal[0, 1] = Field(0, description="Parent unsure about nearby workshops.")
    contact_high_risk_job: Literal[0, 1] = Field(0, description="Regular contact works in battery/e-waste/auto/jewelry.")
    contact_unsure_any: Literal[0, 1] = Field(0, description="Parent unsure about household contact jobs.")

    # Categorical features (exact match to production OneHotEncoder categories)
    child_sex: Literal["Male", "Female"]
    area_type: Literal["Urban", "Rural"]
    division_code: str = Field(..., min_length=1, max_length=4, description="MICS7 division code (e.g. '30' for Dhaka).")
    district_code: str = Field(..., min_length=1, max_length=4, description="MICS7 district code.")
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


class RecommendationItem(BaseModel):
    priority: str
    title: str
    detail: str


class PredictionResponse(BaseModel):
    probability: float
    probability_pct: float
    national_weighted_avg_pct: float
    tier: Literal["Low", "Moderate", "High", "Very High"]
    oof_observed_weighted_pct: float | None = None
    oof_n_children: int | None = None
    decomposition_error: float
    contributions: list[FactorContribution]
    recommendations: list[RecommendationItem]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    curves_loaded: bool
    n_children: int
    roc_auc_weighted: float
