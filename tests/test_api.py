"""Automated unit and contract tests for the LeadSight FastAPI backend."""

import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _sample_payload(client, high_risk=False):
    geo = client.get("/api/v1/geo").json()
    div_labels = geo["division_labels"]
    div_to_d = geo["division_to_districts"]

    if high_risk:
        div = next((k for k, v in div_labels.items() if "Dhaka" in v), next(iter(div_to_d)))
        dist = next((d["code"] for d in div_to_d[div] if "Narayanganj" in d["name"]), div_to_d[div][0]["code"])
        return {
            "child_age_months": 18, "mother_education_ord": 1, "sleeping_rooms_capped": 1,
            "pica_freq_ord": 4, "contact_surma_ord": 4,
            "nearby_battery_yes": 1, "nearby_ewaste_yes": 1, "nearby_auto_jewelry_yes": 1, "nearby_unsure_any": 0,
            "contact_high_risk_job": 1, "contact_unsure_any": 0,
            "child_sex": "Male", "area_type": "Urban", "division_code": div, "district_code": dist,
            "floor_group": "Finished_Cement", "wall_group": "Tin",
            "interior_paint": "Peeling_Paint", "water_source_group": "Piped_Dwelling_Yard",
        }

    div = next((k for k, v in div_labels.items() if "Rajshahi" in v), next(iter(div_to_d)))
    dist = div_to_d[div][0]["code"]
    return {
        "child_age_months": 52, "mother_education_ord": 5, "sleeping_rooms_capped": 4,
        "pica_freq_ord": 1, "contact_surma_ord": 1,
        "nearby_battery_yes": 0, "nearby_ewaste_yes": 0, "nearby_auto_jewelry_yes": 0, "nearby_unsure_any": 0,
        "contact_high_risk_job": 0, "contact_unsure_any": 0,
        "child_sex": "Female", "area_type": "Rural", "division_code": div, "district_code": dist,
        "floor_group": "Natural_Earth_Dung", "wall_group": "Bricks",
        "interior_paint": "No_Paint", "water_source_group": "Tubewell_Shallow",
    }


def test_health_endpoint(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["curves_loaded"] is True
    assert body["n_children"] == 10622


def test_geo_and_benchmarks_endpoints(client):
    g = client.get("/api/v1/geo")
    assert g.status_code == 200
    assert len(g.json()["division_labels"]) == 8
    assert len(g.json()["district_labels"]) == 67

    b = client.get("/api/v1/benchmarks")
    assert b.status_code == 200
    assert "T3_Parent_Full" in b.json()["curves"]["tiers"]


def test_models_endpoint(client):
    r = client.get("/api/v1/models")
    assert r.status_code == 200
    body = r.json()
    assert body["default_model_id"] == "logistic_regression"
    assert len(body["models"]) == 4
    rec = [m for m in body["models"] if m["recommended"]]
    assert len(rec) == 1 and rec[0]["id"] == "logistic_regression"


def test_predict_risk_ordering_exact_math_and_whatifs(client):
    low = client.post("/api/v1/predict", json=_sample_payload(client, high_risk=False))
    high = client.post("/api/v1/predict", json=_sample_payload(client, high_risk=True))
    assert low.status_code == 200
    assert high.status_code == 200

    low_b, high_b = low.json(), high.json()
    assert low_b["model_id"] == "logistic_regression"
    assert low_b["explanation_type"] == "exact_log_odds"
    assert low_b["decomposition_error"] < 1e-12
    assert high_b["decomposition_error"] < 1e-12
    assert high_b["probability"] > low_b["probability"]
    assert low_b["tier"] == "Low"
    assert high_b["tier"] == "Very High"
    assert len(high_b["modifiable_scenarios"]) >= 3
    assert len(high_b["recommendations"]) > len(low_b["recommendations"])


@pytest.mark.parametrize("model_id", ["logistic_regression", "hist_gradient_boosting", "random_forest", "mlp_neural_net"])
def test_predict_all_four_models_with_contributions(client, model_id):
    payload = _sample_payload(client, high_risk=True)
    payload["model_id"] = model_id
    r = client.post("/api/v1/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["model_id"] == model_id
    assert 0.0 <= body["probability"] <= 1.0
    assert len(body["contributions"]) == 15
    if model_id == "logistic_regression":
        assert body["explanation_type"] == "exact_log_odds"
    else:
        assert body["explanation_type"] == "marginal_perturbation"


def test_chat_endpoint_flags_very_high_checkup(client):
    payload = _sample_payload(client, high_risk=True)
    r = client.post(
        "/api/v1/chat",
        json={
            "message": "Changing which thing can lower this child's health risk?",
            "assessment": payload,
            "history": [],
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["requires_urgent_checkup"] is True
    assert "blood" in body["reply"].lower() or "pediatrician" in body["reply"].lower()


@pytest.mark.parametrize("bad_age", [6, 11.9, 60, 72])
def test_predict_rejects_out_of_scope_age(client, bad_age):
    payload = _sample_payload(client, high_risk=False)
    payload["child_age_months"] = bad_age
    r = client.post("/api/v1/predict", json=payload)
    assert r.status_code == 422


def test_predict_rejects_mismatched_geo_bad_category_and_bad_model(client):
    geo = client.get("/api/v1/geo").json()["division_to_districts"]
    divs = list(geo.keys())
    payload = _sample_payload(client, high_risk=False)
    payload["division_code"] = divs[0]
    payload["district_code"] = geo[divs[1]][0]["code"]
    assert client.post("/api/v1/predict", json=payload).status_code == 422

    bad_cat = _sample_payload(client, high_risk=False)
    bad_cat["area_type"] = "Suburban"
    assert client.post("/api/v1/predict", json=bad_cat).status_code == 422

    bad_model = _sample_payload(client, high_risk=False)
    bad_model["model_id"] = "xgboost"
    assert client.post("/api/v1/predict", json=bad_model).status_code == 422


def test_insights_endpoint(client):
    r = client.get("/api/v1/insights")
    assert r.status_code == 200
    body = r.json()
    assert len(body["divisions"]) == 8
    assert len(body["districts"]) == 67
    assert len(body["global_feature_importance"]) == 15
    assert len(body["odds_ratios"]) >= 10
    assert len(body["risk_tiers"]) == 4
    assert len(body["ablation_ladder"]) >= 4
