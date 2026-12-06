"""Production multi-model inference, local factor attribution, what-if simulator, and guidance."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_DIR / "models" / "leadsight_parent_model.joblib"


def load_bundle(model_path: Path = DEFAULT_MODEL_PATH) -> dict:
    return joblib.load(model_path)


def list_models(bundle: dict) -> list[dict]:
    models = bundle.get("models", {})
    out = []
    for mid, m in models.items():
        out.append({
            "id": mid,
            "name": m["name"],
            "recommended": m["recommended"],
            "interpretable": m["interpretable"],
            "description": m["description"],
            "roc_auc_weighted": m["metrics"]["roc_auc_weighted"],
            "brier_weighted": m["metrics"]["brier_weighted"],
            "ece_weighted": m["metrics"]["ece_weighted"],
        })
    return out


def _group_label(transformed_name: str) -> str:
    if "division_code" in transformed_name:
        return "Division"
    if "district_code" in transformed_name:
        return "District / City Corp"
    if "area_type" in transformed_name:
        return "Area Type (Urban / Rural)"
    if "water_source_group" in transformed_name:
        return "Drinking Water Source"
    if "floor_group" in transformed_name:
        return "Home Floor Material"
    if "wall_group" in transformed_name:
        return "Exterior Wall Material"
    if "interior_paint" in transformed_name:
        return "Interior Paint Condition"
    if "mother_education_ord" in transformed_name:
        return "Mother's Education Level"
    if "sleeping_rooms_capped" in transformed_name:
        return "Household Crowding (Sleeping Rooms)"
    if "child_age_months" in transformed_name:
        return "Child's Age (12-59 months)"
    if "child_sex" in transformed_name:
        return "Child's Sex"
    if "contact_surma_ord" in transformed_name:
        return "Household Surma (Kohl) Use"
    if "pica_freq_ord" in transformed_name:
        return "Eating Dirt, Clay, or Paint Chips (Pica)"
    if any(k in transformed_name for k in ("nearby_battery", "nearby_ewaste", "nearby_auto_jewelry", "nearby_unsure")):
        return "Nearby Lead-Risk Workshops"
    if any(k in transformed_name for k in ("contact_high_risk_job", "contact_unsure")):
        return "Household Contact Job Exposure"
    return transformed_name


def _safe_logit(p_arr: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p_arr, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def classify_tier(prob: float, risk_tiers: dict) -> dict:
    cutoffs = risk_tiers["cutoffs"]
    labels = risk_tiers["labels"]
    idx = 0
    for c in cutoffs:
        if prob >= c:
            idx += 1
    tier_name = labels[min(idx, len(labels) - 1)]
    oof_match = next(
        (row for row in risk_tiers["oof_validation"] if row["tier"] == tier_name),
        {},
    )
    return {
        "tier": tier_name,
        "oof_observed_weighted_pct": oof_match.get("observed_weighted_pct"),
        "oof_n_children": oof_match.get("n_children"),
    }


def simulate_modifiable_scenarios(
    inputs: dict, pipe, feature_cols: list[str], current_prob: float, risk_tiers: dict
) -> list[dict]:
    """Run real model counterfactuals for modifiable household and behavioral factors."""
    candidates = []

    if inputs.get("interior_paint") == "Peeling_Paint":
        candidates.append((
            "Repair or safely seal peeling interior paint",
            {"interior_paint": "Good_Paint"},
        ))
    if float(inputs.get("pica_freq_ord", 1)) > 1.0:
        candidates.append((
            "Stop child eating soil, clay, or paint chips (pica)",
            {"pica_freq_ord": 1.0},
        ))
    if float(inputs.get("contact_surma_ord", 1)) > 1.0:
        candidates.append((
            "Stop household surma (kohl) use",
            {"contact_surma_ord": 1.0},
        ))
    if int(inputs.get("contact_high_risk_job", 0)) == 1:
        candidates.append((
            "Eliminate take-home dust from high-risk occupation",
            {"contact_high_risk_job": 0},
        ))
    if inputs.get("water_source_group") in ("Piped_Dwelling_Yard", "Piped_Shared_Public"):
        candidates.append((
            "Switch from older piped tap water (or flush/filter safely)",
            {"water_source_group": "Tubewell_Deep"},
        ))
    if inputs.get("floor_group") == "Natural_Earth_Dung":
        candidates.append((
            "Seal bare earth/mud floor to reduce indoor dust",
            {"floor_group": "Finished_Cement"},
        ))

    if not candidates:
        return []

    rows = []
    labels = []
    combined_changes = {}

    for label, patch in candidates:
        mod = {c: inputs[c] for c in feature_cols}
        mod.update(patch)
        rows.append(mod)
        labels.append(label)
        combined_changes.update(patch)

    if len(candidates) >= 2:
        mod_all = {c: inputs[c] for c in feature_cols}
        mod_all.update(combined_changes)
        rows.append(mod_all)
        labels.append("Apply all modifiable home & behavior changes together")

    probs = pipe.predict_proba(pd.DataFrame(rows))[:, 1]
    out = []
    for label, new_p in zip(labels, probs):
        new_p = float(new_p)
        delta_pp = round((new_p - current_prob) * 100.0, 1)
        out.append({
            "action": label,
            "new_probability_pct": round(new_p * 100.0, 1),
            "delta_pp": delta_pp,
            "new_tier": classify_tier(new_p, risk_tiers)["tier"],
            "is_combined": label.startswith("Apply all"),
        })

    singles = sorted([r for r in out if not r["is_combined"]], key=lambda x: x["delta_pp"])
    combined = [r for r in out if r["is_combined"]]
    return singles + combined


def build_recommendations(inputs: dict, tier: str) -> list[dict]:
    """Generate practical, non-diagnostic public-health guidance tied directly to user inputs."""
    recs = []

    if tier in ("Very High", "High"):
        recs.append({
            "priority": "High Priority",
            "title": "Consult a pediatrician about a venous blood lead test",
            "detail": (
                "Because your child's estimated risk falls in the higher tier, discuss a laboratory "
                "blood lead level (BLL) test with a qualified pediatrician or public-health diagnostic center. "
                "LeadSight is a screening estimate, not a medical diagnosis."
            ),
        })
    elif tier == "Moderate":
        recs.append({
            "priority": "Recommended",
            "title": "Ask about lead screening during your next routine child check-up",
            "detail": (
                "Share any nearby industrial, paint, or household exposures with your doctor and focus on "
                "reducing everyday dust and ingestion pathways below."
            ),
        })
    else:
        recs.append({
            "priority": "Preventive",
            "title": "Maintain everyday lead-safe habits",
            "detail": (
                "Your child's estimated probability is below the national average, though no blood lead level "
                "is completely safe. Keep routine handwashing and dust-control habits in place."
            ),
        })

    if inputs.get("interior_paint") == "Peeling_Paint":
        recs.append({
            "priority": "Actionable Home Step",
            "title": "Control peeling or chipping paint dust safely",
            "detail": (
                "Avoid dry-scraping or sanding peeling walls while children are present. Wipe floors and "
                "windowsills regularly with a damp cloth or wet mop, and keep children away from flaking paint."
            ),
        })

    if inputs.get("pica_freq_ord", 1) >= 2:
        recs.append({
            "priority": "Actionable Behavior Step",
            "title": "Reduce hand-to-mouth soil, clay, and dust ingestion",
            "detail": (
                "Wash your child's hands and face before eating and after playing, keep pacifiers/toys clean, "
                "and prioritize iron-, calcium-, and vitamin C-rich foods (leafy greens, dairy, lentils, citrus) "
                "which help reduce lead absorption."
            ),
        })

    if inputs.get("contact_surma_ord", 1) >= 2:
        recs.append({
            "priority": "Actionable Household Step",
            "title": "Avoid traditional surma/kohl around young children",
            "detail": (
                "Many unregulated surma/kohl products in South Asia contain high concentrations of lead sulfide. "
                "Avoid applying surma to children and wash hands carefully after handling traditional cosmetics."
            ),
        })

    if inputs.get("contact_high_risk_job", 0) == 1:
        recs.append({
            "priority": "Actionable Take-Home Step",
            "title": "Block take-home lead dust from high-risk work",
            "detail": (
                "Household members working with batteries, e-waste, auto repair, or metal/jewelry should "
                "change clothes and shoes before entering living areas, wash work clothes separately, and shower "
                "before holding the child."
            ),
        })

    if any(inputs.get(k, 0) == 1 for k in ("nearby_battery_yes", "nearby_ewaste_yes", "nearby_auto_jewelry_yes")):
        recs.append({
            "priority": "Actionable Environment Step",
            "title": "Minimize outdoor workshop dust tracking indoors",
            "detail": (
                "Keep shoes outside the living space, wet-mop floors instead of dry-sweeping, keep food and "
                "drinking water covered, and keep children away from nearby battery, e-waste, or repair sites."
            ),
        })

    if inputs.get("water_source_group") in ("Piped_Dwelling_Yard", "Piped_Shared_Public"):
        recs.append({
            "priority": "Water Safety Habit",
            "title": "Flush standing piped tap water before drinking or cooking",
            "detail": (
                "If municipal piped water sits in household plumbing overnight, let cold water run briefly "
                "before collecting drinking or cooking water—especially in older buildings."
            ),
        })

    return recs


def predict_and_explain(inputs: dict, bundle: dict, model_id: str = "logistic_regression") -> dict:
    """Return probability, risk tier, factor contributions (all 4 models), what-ifs, and action plan."""
    age = float(inputs["child_age_months"])
    if not (12.0 <= age <= 59.0):
        raise ValueError("LeadSight is validated strictly for children aged 12 to 59 months.")

    models = bundle.get("models", {})
    if model_id not in models:
        raise KeyError(f"Unknown model_id: '{model_id}'")

    model_entry = models[model_id]
    pipe = model_entry["pipeline"]
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    m_metrics = model_entry["metrics"]
    m_tiers = model_entry["risk_tiers"]

    feature_cols = bundle["feature_columns"]
    row_df = pd.DataFrame([{c: inputs[c] for c in feature_cols}])

    prob = float(pipe.predict_proba(row_df)[0, 1])
    z = prep.transform(row_df)[0]
    baseline = np.asarray(bundle["baseline_transformed_mean"], dtype=float)

    if model_entry["interpretable"]:
        coefs = clf.coef_[0]
        intercept = float(clf.intercept_[0])

        raw_contribs = (z - baseline) * coefs
        baseline_logit = float(intercept + np.dot(baseline, coefs))
        model_logit = float(intercept + np.dot(z, coefs))

        grouped = {}
        for fname, cval in zip(bundle["transformed_feature_names"], raw_contribs):
            grp = _group_label(fname)
            grouped[grp] = grouped.get(grp, 0.0) + float(cval)

        decomp_error = abs((baseline_logit + sum(grouped.values())) - model_logit)
        explanation_type = "exact_log_odds"
    else:
        grouped_idx = {}
        for idx, fname in enumerate(bundle["transformed_feature_names"]):
            grp = _group_label(fname)
            grouped_idx.setdefault(grp, []).append(idx)

        grp_names = list(grouped_idx.keys())
        Z_pert = np.tile(z, (len(grp_names), 1))
        for row_i, grp in enumerate(grp_names):
            cols = grouped_idx[grp]
            Z_pert[row_i, cols] = baseline[cols]

        p_pert = clf.predict_proba(Z_pert)[:, 1]
        cur_logit = float(_safe_logit(np.array([prob]))[0])
        pert_logits = _safe_logit(p_pert)
        grouped = {grp: float(cur_logit - pert_logits[i]) for i, grp in enumerate(grp_names)}
        decomp_error = None
        explanation_type = "marginal_perturbation"

    contrib_df = (
        pd.DataFrame([
            {
                "Factor": k,
                "LogOdds_Shift": round(v, 4),
                "Odds_Multiplier": round(float(np.exp(np.clip(v, -6.0, 6.0))), 3),
                "Direction": "Increases Risk" if v > 0.02 else ("Protective" if v < -0.02 else "Minimal Effect"),
            }
            for k, v in grouped.items()
        ])
        .sort_values("LogOdds_Shift", key=abs, ascending=False)
        .reset_index(drop=True)
    )

    tier_info = classify_tier(prob, m_tiers)
    recommendations = build_recommendations(inputs, tier_info["tier"])
    scenarios = simulate_modifiable_scenarios(inputs, pipe, feature_cols, prob, m_tiers)

    return {
        "model_id": model_id,
        "model_name": model_entry["name"],
        "explanation_type": explanation_type,
        "model_roc_auc_weighted": m_metrics["roc_auc_weighted"],
        "model_ece_weighted": m_metrics["ece_weighted"],
        "probability": prob,
        "probability_pct": round(prob * 100.0, 1),
        "national_weighted_avg_pct": round(m_metrics["weighted_prevalence"] * 100.0, 1),
        "tier": tier_info["tier"],
        "oof_observed_weighted_pct": tier_info["oof_observed_weighted_pct"],
        "oof_n_children": tier_info["oof_n_children"],
        "decomposition_error": decomp_error,
        "contributions": contrib_df,
        "modifiable_scenarios": scenarios,
        "recommendations": recommendations,
    }


def _norm_code(val) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def _parse_binary(val, default: int = 0) -> int:
    if val is None or str(val).strip() == "":
        return default
    s = str(val).strip().lower()
    if s in ("1", "1.0", "true", "yes", "y"):
        return 1
    if s in ("0", "0.0", "false", "no", "n"):
        return 0
    return int(float(s))


def _resolve_geo_codes(raw_div, raw_dist, bundle: dict) -> tuple[str, str]:
    div_labels = bundle["division_labels"]
    dist_labels = bundle["district_labels"]
    div_to_dists = bundle["division_to_districts"]

    dist_to_div = {}
    for dcode, items in div_to_dists.items():
        for item in items:
            dist_to_div[item["code"]] = dcode

    div_name_to_code = {v.lower(): k for k, v in div_labels.items()}
    dist_name_to_code = {v.lower(): k for k, v in dist_labels.items()}

    dist_raw = _norm_code(raw_dist)
    dist_code = None
    if dist_raw in dist_labels:
        dist_code = dist_raw
    elif dist_raw.zfill(2) in dist_labels:
        dist_code = dist_raw.zfill(2)
    elif dist_raw.lstrip("0") in dist_labels:
        dist_code = dist_raw.lstrip("0")
    elif dist_raw.lower() in dist_name_to_code:
        dist_code = dist_name_to_code[dist_raw.lower()]
    else:
        for nm, cd in dist_name_to_code.items():
            if dist_raw and dist_raw.lower() in nm:
                dist_code = cd
                break

    div_raw = _norm_code(raw_div)
    div_code = None
    if div_raw in div_labels:
        div_code = div_raw
    elif div_raw.zfill(2) in div_labels:
        div_code = div_raw.zfill(2)
    elif div_raw.lower() in div_name_to_code:
        div_code = div_name_to_code[div_raw.lower()]

    if dist_code and not div_code:
        div_code = dist_to_div.get(dist_code)

    if not dist_code:
        raise ValueError(f"Unknown district_code/name: '{raw_dist}'")
    if not div_code or div_code not in div_to_dists:
        raise ValueError(f"Unknown division_code/name: '{raw_div}'")

    expected_div = dist_to_div.get(dist_code)
    if expected_div and expected_div != div_code:
        raise ValueError(
            f"district '{dist_labels.get(dist_code, dist_code)}' ({dist_code}) "
            f"belongs to division '{div_labels.get(expected_div, expected_div)}' ({expected_div}), not '{div_code}'."
        )
    return div_code, dist_code


def _batch_action(tier: str) -> str:
    if tier == "Very High":
        return "Urgent pediatric referral & venous BLL test"
    if tier == "High":
        return "Priority venous BLL screening & home dust remediation"
    if tier == "Moderate":
        return "Routine clinic screening & preventive hygiene check"
    return "Standard preventive lead-safe guidance"


def predict_batch(
    raw_rows: list[dict],
    bundle: dict,
    model_id: str = "logistic_regression",
    threshold: float = 0.40,
) -> dict:
    """Validate and run fast vectorized inference on a batch of survey rows."""
    from api.schemas import PredictionRequest

    models = bundle.get("models", {})
    if model_id not in models:
        raise KeyError(f"Unknown model_id: '{model_id}'")

    model_entry = models[model_id]
    pipe = model_entry["pipeline"]
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    m_metrics = model_entry["metrics"]
    m_tiers = model_entry["risk_tiers"]
    feature_cols = bundle["feature_columns"]
    div_labels = bundle["division_labels"]
    dist_labels = bundle["district_labels"]

    valid_meta = []
    valid_inputs = []
    errors = []

    for idx, raw in enumerate(raw_rows, start=1):
        norm = {str(k).strip(): v for k, v in (raw or {}).items() if k is not None}
        child_id = str(norm.get("child_id") or norm.get("id") or f"ROW-{idx:03d}").strip()
        try:
            div_code, dist_code = _resolve_geo_codes(
                norm.get("division_code", norm.get("division", "")),
                norm.get("district_code", norm.get("district", "")),
                bundle,
            )
            candidate = {
                "model_id": model_id,
                "child_age_months": float(norm["child_age_months"]),
                "mother_education_ord": float(norm["mother_education_ord"]),
                "sleeping_rooms_capped": float(norm["sleeping_rooms_capped"]),
                "pica_freq_ord": float(norm["pica_freq_ord"]),
                "contact_surma_ord": float(norm["contact_surma_ord"]),
                "nearby_battery_yes": _parse_binary(norm.get("nearby_battery_yes", 0)),
                "nearby_ewaste_yes": _parse_binary(norm.get("nearby_ewaste_yes", 0)),
                "nearby_auto_jewelry_yes": _parse_binary(norm.get("nearby_auto_jewelry_yes", 0)),
                "nearby_unsure_any": _parse_binary(norm.get("nearby_unsure_any", 0)),
                "contact_high_risk_job": _parse_binary(norm.get("contact_high_risk_job", 0)),
                "contact_unsure_any": _parse_binary(norm.get("contact_unsure_any", 0)),
                "child_sex": str(norm["child_sex"]).strip(),
                "area_type": str(norm["area_type"]).strip(),
                "division_code": div_code,
                "district_code": dist_code,
                "floor_group": str(norm["floor_group"]).strip(),
                "wall_group": str(norm["wall_group"]).strip(),
                "interior_paint": str(norm["interior_paint"]).strip(),
                "water_source_group": str(norm["water_source_group"]).strip(),
            }
            validated = PredictionRequest(**candidate).model_dump()
            valid_inputs.append(validated)
            valid_meta.append((idx, child_id))
        except Exception as exc:
            msg = str(exc).splitlines()[0]
            if "validation error" in msg.lower():
                parts = [ln.strip() for ln in str(exc).splitlines() if ln.strip()]
                msg = " | ".join(parts[1:3]) if len(parts) >= 3 else msg
            errors.append({"row_number": idx, "child_id": child_id, "error": msg[:220]})

    tier_order = ["Low", "Moderate", "High", "Very High"]
    nat_avg = round(m_metrics["weighted_prevalence"] * 100.0, 1)

    if not valid_inputs:
        return {
            "model_id": model_id,
            "model_name": model_entry["name"],
            "threshold": round(float(threshold), 2),
            "total_rows": len(raw_rows),
            "valid_rows": 0,
            "invalid_rows": len(errors),
            "mean_probability_pct": 0.0,
            "median_probability_pct": 0.0,
            "national_weighted_avg_pct": nat_avg,
            "flagged_count": 0,
            "flagged_pct": 0.0,
            "high_very_high_count": 0,
            "high_very_high_pct": 0.0,
            "tier_counts": [{"tier": t, "count": 0, "pct": 0.0} for t in tier_order],
            "district_summary": [],
            "factor_prevalence": [],
            "results": [],
            "errors": errors,
        }

    valid_df = pd.DataFrame([{c: row[c] for c in feature_cols} for row in valid_inputs])
    probs = pipe.predict_proba(valid_df)[:, 1]

    # Fast top-driver extraction
    top_drivers = []
    if model_entry["interpretable"]:
        Z = prep.transform(valid_df)
        if hasattr(Z, "toarray"):
            Z = Z.toarray()
        Z = np.asarray(Z, dtype=float)
        baseline = np.asarray(bundle["baseline_transformed_mean"], dtype=float)
        coefs = clf.coef_[0]
        raw_mat = (Z - baseline) * coefs

        grouped_idx = {}
        for j, fname in enumerate(bundle["transformed_feature_names"]):
            grouped_idx.setdefault(_group_label(fname), []).append(j)
        grp_names = list(grouped_idx.keys())
        grp_mat = np.column_stack([raw_mat[:, idxs].sum(axis=1) for idxs in grouped_idx.values()])

        for i in range(len(valid_inputs)):
            row_vals = grp_mat[i]
            best_pos = int(np.argmax(row_vals))
            if row_vals[best_pos] > 0.03:
                top_drivers.append(f"{grp_names[best_pos]} (+{row_vals[best_pos]:.2f})")
            else:
                best_abs = int(np.argmax(np.abs(row_vals)))
                sign = "+" if row_vals[best_abs] >= 0 else ""
                top_drivers.append(f"{grp_names[best_abs]} ({sign}{row_vals[best_abs]:.2f})")
    else:
        for row in valid_inputs:
            flags = []
            if row["interior_paint"] == "Peeling_Paint":
                flags.append("Peeling Paint")
            if row["pica_freq_ord"] >= 2:
                flags.append("Pica Habit")
            if row["contact_surma_ord"] >= 2:
                flags.append("Surma Use")
            if any(row[k] == 1 for k in ("nearby_battery_yes", "nearby_ewaste_yes", "nearby_auto_jewelry_yes")):
                flags.append("Nearby Workshop")
            if row["contact_high_risk_job"] == 1:
                flags.append("High-Risk Job")
            top_drivers.append(flags[0] if flags else f"Location ({dist_labels.get(row['district_code'], row['district_code'])})")

    results = []
    tier_map = {t: 0 for t in tier_order}
    dist_agg = {}

    for i, ((row_num, child_id), inp, p_val) in enumerate(zip(valid_meta, valid_inputs, probs)):
        p_float = float(p_val)
        p_pct = round(p_float * 100.0, 1)
        tier = classify_tier(p_float, m_tiers)["tier"]
        flagged = p_float >= float(threshold)
        tier_map[tier] += 1

        div_name = div_labels.get(inp["division_code"], inp["division_code"])
        dist_name = dist_labels.get(inp["district_code"], inp["district_code"])

        da = dist_agg.setdefault(
            (dist_name, div_name),
            {"n": 0, "sum_pct": 0.0, "hv": 0, "flagged": 0},
        )
        da["n"] += 1
        da["sum_pct"] += p_pct
        if tier in ("High", "Very High"):
            da["hv"] += 1
        if flagged:
            da["flagged"] += 1

        results.append({
            "row_number": row_num,
            "child_id": child_id,
            "division_name": div_name,
            "district_name": dist_name,
            "area_type": inp["area_type"],
            "child_age_months": inp["child_age_months"],
            "child_sex": inp["child_sex"],
            "probability": round(p_float, 4),
            "probability_pct": p_pct,
            "tier": tier,
            "flagged": flagged,
            "top_driver": top_drivers[i],
            "recommended_action": _batch_action(tier),
        })

    n_valid = len(results)
    flagged_cnt = sum(1 for r in results if r["flagged"])
    hv_cnt = tier_map["High"] + tier_map["Very High"]

    tier_counts = [
        {"tier": t, "count": tier_map[t], "pct": round(tier_map[t] / n_valid * 100.0, 1)}
        for t in tier_order
    ]

    district_summary = sorted(
        [
            {
                "district_name": dname,
                "division_name": vname,
                "n": v["n"],
                "mean_risk_pct": round(v["sum_pct"] / v["n"], 1),
                "high_very_high_count": v["hv"],
                "flagged_count": v["flagged"],
            }
            for (dname, vname), v in dist_agg.items()
        ],
        key=lambda x: x["mean_risk_pct"],
        reverse=True,
    )

    exposure_checks = [
        ("Peeling Interior Paint", lambda r: r["interior_paint"] == "Peeling_Paint"),
        ("Child Pica (Soil/Clay/Paint)", lambda r: r["pica_freq_ord"] >= 2),
        ("Household Surma / Kohl Use", lambda r: r["contact_surma_ord"] >= 2),
        (
            "Nearby Lead-Risk Workshop",
            lambda r: any(r[k] == 1 for k in ("nearby_battery_yes", "nearby_ewaste_yes", "nearby_auto_jewelry_yes")),
        ),
        ("Household Contact High-Risk Job", lambda r: r["contact_high_risk_job"] == 1),
        (
            "Piped Drinking Water",
            lambda r: r["water_source_group"] in ("Piped_Dwelling_Yard", "Piped_Shared_Public"),
        ),
    ]
    factor_prevalence = [
        {
            "factor": label,
            "exposed_count": cnt,
            "exposed_pct": round(cnt / n_valid * 100.0, 1),
        }
        for label, fn in exposure_checks
        for cnt in [sum(1 for r in valid_inputs if fn(r))]
    ]
    factor_prevalence.sort(key=lambda x: x["exposed_pct"], reverse=True)

    return {
        "model_id": model_id,
        "model_name": model_entry["name"],
        "threshold": round(float(threshold), 2),
        "total_rows": len(raw_rows),
        "valid_rows": n_valid,
        "invalid_rows": len(errors),
        "mean_probability_pct": round(float(np.mean(probs)) * 100.0, 1),
        "median_probability_pct": round(float(np.median(probs)) * 100.0, 1),
        "national_weighted_avg_pct": nat_avg,
        "flagged_count": flagged_cnt,
        "flagged_pct": round(flagged_cnt / n_valid * 100.0, 1),
        "high_very_high_count": hv_cnt,
        "high_very_high_pct": round(hv_cnt / n_valid * 100.0, 1),
        "tier_counts": tier_counts,
        "district_summary": district_summary,
        "factor_prevalence": factor_prevalence,
        "results": results,
        "errors": errors,
    }


def build_sample_survey_rows(bundle: dict) -> list[dict]:
    """Generate a realistic 25-child multi-district Bangladesh field survey matching the 15-feature schema."""
    dist_to_div = {}
    for dcode, items in bundle["division_to_districts"].items():
        for item in items:
            dist_to_div[item["code"]] = dcode
    dist_labels = bundle["district_labels"]

    def _find_geo(fragment: str) -> tuple[str, str]:
        frag = fragment.lower()
        for code, name in dist_labels.items():
            if frag in name.lower():
                return dist_to_div[code], code
        first_div = next(iter(bundle["division_to_districts"]))
        return first_div, bundle["division_to_districts"][first_div][0]["code"]

    profiles = [
        ("Narayanganj", "Urban", 26, "Male", 1, 1, 3, 2, 1, 0, 1, 0, 1, 0, "Natural_Earth_Dung", "Tin", "Peeling_Paint", "Piped_Shared_Public"),
        ("Narayanganj", "Urban", 34, "Female", 2, 2, 2, 1, 1, 1, 0, 0, 0, 0, "Finished_Cement", "Bricks", "Peeling_Paint", "Piped_Dwelling_Yard"),
        ("Narayanganj", "Rural", 19, "Male", 0, 1, 4, 3, 0, 0, 1, 0, 1, 0, "Natural_Earth_Dung", "Tin", "No_Paint", "Tubewell_Shallow"),
        ("Dhaka North", "Urban", 31, "Male", 3, 2, 2, 1, 0, 1, 1, 0, 0, 0, "Finished_Cement", "Cement_Concrete", "Peeling_Paint", "Piped_Dwelling_Yard"),
        ("Dhaka North", "Urban", 45, "Female", 4, 3, 1, 1, 0, 0, 0, 0, 0, 0, "Finished_Tiles_Other", "Cement_Concrete", "Good_Paint", "Piped_Dwelling_Yard"),
        ("Dhaka North", "Urban", 22, "Male", 1, 1, 3, 2, 1, 0, 0, 0, 1, 0, "Rudimentary_Other", "Tin", "Peeling_Paint", "Piped_Shared_Public"),
        ("Dhaka South", "Urban", 28, "Female", 2, 2, 2, 2, 1, 0, 1, 0, 1, 0, "Finished_Cement", "Bricks", "Peeling_Paint", "Piped_Shared_Public"),
        ("Dhaka South", "Urban", 50, "Male", 3, 2, 1, 1, 0, 0, 1, 0, 0, 0, "Finished_Cement", "Cement_Concrete", "Good_Paint", "Piped_Dwelling_Yard"),
        ("Gazipur", "Urban", 37, "Male", 2, 2, 2, 1, 1, 0, 0, 0, 0, 0, "Finished_Cement", "Bricks", "Good_Paint", "Piped_Dwelling_Yard"),
        ("Gazipur", "Rural", 16, "Female", 1, 2, 3, 1, 0, 0, 0, 0, 0, 0, "Natural_Earth_Dung", "Tin", "No_Paint", "Tubewell_Shallow"),
        ("Chattogram City", "Urban", 24, "Male", 2, 2, 2, 2, 0, 1, 1, 0, 0, 0, "Finished_Cement", "Cement_Concrete", "Peeling_Paint", "Piped_Dwelling_Yard"),
        ("Chattogram City", "Urban", 41, "Female", 4, 3, 1, 1, 0, 0, 0, 0, 0, 0, "Finished_Tiles_Other", "Cement_Concrete", "Good_Paint", "Tubewell_Deep"),
        ("Khulna", "Urban", 30, "Male", 3, 2, 2, 1, 0, 0, 1, 0, 0, 0, "Finished_Cement", "Bricks", "Good_Paint", "Tubewell_Deep"),
        ("Khulna", "Rural", 48, "Female", 2, 3, 1, 1, 0, 0, 0, 0, 0, 0, "Natural_Earth_Dung", "Tin", "No_Paint", "Tubewell_Shallow"),
        ("Khulna", "Rural", 21, "Male", 1, 1, 3, 2, 0, 0, 0, 0, 1, 0, "Natural_Earth_Dung", "Natural_Mud_Bamboo", "No_Paint", "Tubewell_Shallow"),
        ("Sylhet", "Urban", 36, "Female", 3, 3, 1, 2, 0, 0, 0, 0, 0, 0, "Finished_Cement", "Bricks", "Good_Paint", "Piped_Dwelling_Yard"),
        ("Sylhet", "Rural", 29, "Male", 1, 2, 2, 3, 0, 0, 0, 0, 0, 0, "Natural_Earth_Dung", "Tin", "No_Paint", "Tubewell_Deep"),
        ("Barishal", "Rural", 44, "Female", 2, 3, 1, 1, 0, 0, 0, 0, 0, 0, "Natural_Earth_Dung", "Tin", "No_Paint", "Tubewell_Deep"),
        ("Mymensingh", "Rural", 25, "Male", 1, 2, 2, 1, 0, 0, 0, 0, 0, 0, "Natural_Earth_Dung", "Tin", "No_Paint", "Tubewell_Shallow"),
        ("Cumilla", "Rural", 39, "Female", 3, 3, 1, 1, 0, 0, 0, 0, 0, 0, "Finished_Cement", "Bricks", "Good_Paint", "Tubewell_Deep"),
        ("Rajshahi", "Urban", 33, "Male", 4, 3, 1, 1, 0, 0, 0, 0, 0, 0, "Finished_Tiles_Other", "Bricks", "Good_Paint", "Tubewell_Deep"),
        ("Rajshahi", "Rural", 52, "Female", 2, 3, 1, 1, 0, 0, 0, 0, 0, 0, "Natural_Earth_Dung", "Natural_Mud_Bamboo", "No_Paint", "Tubewell_Shallow"),
        ("Rangpur", "Rural", 47, "Male", 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, "Natural_Earth_Dung", "Tin", "No_Paint", "Tubewell_Shallow"),
        ("Natore", "Rural", 38, "Female", 3, 3, 1, 1, 0, 0, 0, 0, 0, 0, "Finished_Cement", "Bricks", "Good_Paint", "Tubewell_Deep"),
        ("Natore", "Rural", 54, "Female", 4, 4, 1, 1, 0, 0, 0, 0, 0, 0, "Finished_Cement", "Bricks", "No_Paint", "Tubewell_Deep"),
    ]

    rows = []
    for idx, p in enumerate(profiles, start=1):
        div_code, dist_code = _find_geo(p[0])
        rows.append({
            "child_id": f"BD-SURV-{idx:03d}",
            "division_code": div_code,
            "district_code": dist_code,
            "area_type": p[1],
            "child_age_months": p[2],
            "child_sex": p[3],
            "mother_education_ord": p[4],
            "sleeping_rooms_capped": p[5],
            "pica_freq_ord": p[6],
            "contact_surma_ord": p[7],
            "nearby_battery_yes": p[8],
            "nearby_ewaste_yes": p[9],
            "nearby_auto_jewelry_yes": p[10],
            "nearby_unsure_any": p[11],
            "contact_high_risk_job": p[12],
            "contact_unsure_any": p[13],
            "floor_group": p[14],
            "wall_group": p[15],
            "interior_paint": p[16],
            "water_source_group": p[17],
        })
    return rows
