"""Precompute national, division, 67-district, global feature impact, and ablation insights."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.inference import _group_label

REPO_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_DIR / "data" / "processed" / "LeadSight_Modeling_Dataset.csv"
MODEL_PATH = REPO_DIR / "models" / "leadsight_parent_model.joblib"
SUMMARY_PATH = REPO_DIR / "docs" / "production_model_summary.json"
CURVES_PATH = REPO_DIR / "docs" / "model_curves.json"
OUT_PATH = REPO_DIR / "docs" / "epidemiology_insights.json"

FEATURE_LABEL_MAP = {
    "cat__water_source_group_Piped_Dwelling_Yard": ("Drinking Water: Piped (Home/Yard)", "Water & Home"),
    "cat__water_source_group_Piped_Shared_Public": ("Drinking Water: Shared/Public Piped", "Water & Home"),
    "cat__water_source_group_Tubewell_Deep": ("Drinking Water: Deep Tubewell", "Water & Home"),
    "cat__water_source_group_Tubewell_Shallow": ("Drinking Water: Shallow Tubewell", "Water & Home"),
    "cat__water_source_group_Other_Water_Source": ("Drinking Water: Dug Well / Surface / Other", "Water & Home"),
    "cat__floor_group_Rudimentary_Other": ("Floor: Wood Planks / Rudimentary", "Water & Home"),
    "cat__floor_group_Natural_Earth_Dung": ("Floor: Bare Earth / Mud / Sand", "Water & Home"),
    "cat__floor_group_Finished_Cement": ("Floor: Finished Cement", "Water & Home"),
    "cat__floor_group_Finished_Tiles_Other": ("Floor: Tiles / Finished Wood", "Water & Home"),
    "cat__wall_group_Tin": ("Exterior Wall: Tin / Corrugated Sheet", "Water & Home"),
    "cat__wall_group_Natural_Mud_Bamboo": ("Exterior Wall: Mud / Bamboo", "Water & Home"),
    "cat__wall_group_Bricks": ("Exterior Wall: Bricks", "Water & Home"),
    "cat__wall_group_Cement_Concrete": ("Exterior Wall: Cement / Concrete", "Water & Home"),
    "cat__wall_group_Other_Wood": ("Exterior Wall: Wood / Other", "Water & Home"),
    "cat__interior_paint_Peeling_Paint": ("Interior Paint: Peeling / Chipping", "Lead Sources"),
    "cat__interior_paint_Good_Paint": ("Interior Paint: Painted (Good Condition)", "Lead Sources"),
    "cat__interior_paint_No_Paint": ("Interior Paint: Unpainted Walls", "Lead Sources"),
    "cat__child_sex_Male": ("Child Sex: Male", "Demographics"),
    "cat__child_sex_Female": ("Child Sex: Female", "Demographics"),
    "num__child_age_months": ("Child Age (+1 SD older, 12–59 mo)", "Demographics"),
    "num__mother_education_ord": ("Mother's Education (+1 SD higher)", "Demographics"),
    "num__sleeping_rooms_capped": ("Sleeping Rooms (+1 SD less crowded)", "Water & Home"),
    "num__pica_freq_ord": ("Eating Dirt / Paint Chips — Pica (+1 SD)", "Behavior"),
    "num__contact_surma_ord": ("Household Surma / Kohl Use (+1 SD)", "Behavior"),
    "num__nearby_battery_yes": ("Nearby Battery Workshop (Yes)", "Lead Sources"),
    "num__nearby_ewaste_yes": ("Nearby E-Waste Recycling (Yes)", "Lead Sources"),
    "num__nearby_auto_jewelry_yes": ("Nearby Auto Repair / Jewelry Shop (Yes)", "Lead Sources"),
    "num__nearby_unsure_any": ("Nearby Workshops: Unsure", "Lead Sources"),
    "num__contact_high_risk_job": ("Household Contact in High-Risk Job (Yes)", "Lead Sources"),
    "num__contact_unsure_any": ("Contact Occupation: Unsure", "Lead Sources"),
}

GEO_GROUPS = {"Division", "District / City Corp", "Area Type (Urban / Rural)"}


def _clean_code(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def _weighted_rate(values: pd.Series, weights: pd.Series) -> float:
    mask = values.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return 0.0
    return float((values[mask] * weights[mask]).sum() / weights[mask].sum() * 100.0)


def _weighted_median(values: pd.Series, weights: pd.Series) -> float:
    mask = values.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return 0.0
    v = values[mask].to_numpy(dtype=float)
    w = weights[mask].to_numpy(dtype=float)
    order = np.argsort(v)
    v, w = v[order], w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(v[np.searchsorted(cdf, 0.5)])


def _pretty_feature(raw_name: str) -> tuple[str, str]:
    if raw_name in FEATURE_LABEL_MAP:
        return FEATURE_LABEL_MAP[raw_name]
    cleaned = raw_name.replace("cat__", "").replace("num__", "").replace("bin__", "").replace("_", " ").title()
    return (cleaned, "Other")


def _compute_global_importance(bundle: dict) -> list[dict]:
    lr_pipe = bundle["models"]["logistic_regression"]["pipeline"]
    prep = lr_pipe.named_steps["prep"]
    clf = lr_pipe.named_steps["clf"]
    coefs = clf.coef_[0]
    fnames = bundle["transformed_feature_names"]
    baseline = np.asarray(bundle["baseline_transformed_mean"], dtype=float)

    scaled_prefixes = set()
    for tname, transformer, _cols in prep.transformers_:
        if hasattr(transformer, "scale_"):
            scaled_prefixes.add(tname)
        elif hasattr(transformer, "steps"):
            if any(hasattr(st, "scale_") for _, st in transformer.steps):
                scaled_prefixes.add(tname)

    grouped_idx = {}
    for i, fname in enumerate(fnames):
        grp = _group_label(fname)
        grouped_idx.setdefault(grp, []).append(i)

    rows = []
    for grp, idxs in grouped_idx.items():
        first_prefix = fnames[idxs[0]].split("__", 1)[0] if "__" in fnames[idxs[0]] else ""
        if first_prefix == "cat":
            p = np.clip(baseline[idxs], 0.0, 1.0)
            p_rem = max(0.0, 1.0 - float(p.sum()))
            probs = np.append(p, p_rem) if p_rem > 1e-6 else p
            betas = np.append(coefs[idxs], 0.0) if p_rem > 1e-6 else coefs[idxs]
            probs = probs / probs.sum()
            mean_b = float(np.sum(probs * betas))
            sd = float(np.sqrt(np.sum(probs * (betas - mean_b) ** 2)))
            span = float(np.max(betas) - np.min(betas))
        else:
            var_sum = 0.0
            for i in idxs:
                pref = fnames[i].split("__", 1)[0] if "__" in fnames[i] else ""
                if pref in scaled_prefixes:
                    var_sum += float(coefs[i] ** 2)
                else:
                    p_i = float(np.clip(baseline[i], 0.0, 1.0))
                    var_sum += p_i * (1.0 - p_i) * float(coefs[i] ** 2)
            sd = float(np.sqrt(var_sum))
            span = float(np.sum(np.abs(coefs[idxs])))

        rows.append({
            "factor": grp,
            "is_geographic": grp in GEO_GROUPS,
            "log_odds_sd": round(sd, 4),
            "odds_per_sd": round(float(np.exp(sd)), 3),
            "max_span_log_odds": round(span, 4),
        })

    rows.sort(key=lambda r: r["log_odds_sd"], reverse=True)
    total_sd = sum(r["log_odds_sd"] for r in rows) or 1.0
    non_geo_sd = sum(r["log_odds_sd"] for r in rows if not r["is_geographic"]) or 1.0
    for r in rows:
        r["share_all_pct"] = round(r["log_odds_sd"] / total_sd * 100.0, 1)
        r["share_household_pct"] = (
            0.0 if r["is_geographic"] else round(r["log_odds_sd"] / non_geo_sd * 100.0, 1)
        )
    return rows


def main():
    df = pd.read_csv(DATA_PATH, dtype={"division_code": str, "district_code": str})
    df["division_code"] = _clean_code(df["division_code"])
    df["district_code"] = _clean_code(df["district_code"])

    bundle = joblib.load(MODEL_PATH)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    curves = json.loads(CURVES_PATH.read_text(encoding="utf-8"))

    div_labels = bundle["division_labels"]
    dist_labels = bundle["district_labels"]

    nat_prev = round(_weighted_rate(df["Elevated_Lead"], df["chblweight"]), 2)
    nat_prev_3_5 = round(_weighted_rate(df["Elevated_Lead_3_5"], df["chblweight"]), 2)
    nat_median_bll = round(_weighted_median(df["C_Lead"], df["chblweight"]), 2)

    divisions = []
    for dcode, dname in sorted(div_labels.items(), key=lambda kv: kv[1]):
        sub = df[df["division_code"] == dcode]
        divisions.append({
            "code": dcode,
            "name": dname,
            "n": int(len(sub)),
            "elevated_n": int(sub["Elevated_Lead"].sum()),
            "weighted_pct": round(_weighted_rate(sub["Elevated_Lead"], sub["chblweight"]), 1),
            "weighted_pct_3_5": round(_weighted_rate(sub["Elevated_Lead_3_5"], sub["chblweight"]), 1),
            "median_bll": round(_weighted_median(sub["C_Lead"], sub["chblweight"]), 2),
        })
    divisions.sort(key=lambda x: x["weighted_pct"], reverse=True)

    districts = []
    for dist_code, sub in df.groupby("district_code"):
        div_code = str(sub["division_code"].mode().iloc[0])
        name = dist_labels.get(dist_code, dist_code)
        districts.append({
            "code": dist_code,
            "name": name,
            "division_code": div_code,
            "division_name": div_labels.get(div_code, div_code),
            "is_city_corp": "City Corporation" in name,
            "n": int(len(sub)),
            "elevated_n": int(sub["Elevated_Lead"].sum()),
            "weighted_pct": round(_weighted_rate(sub["Elevated_Lead"], sub["chblweight"]), 1),
            "weighted_pct_3_5": round(_weighted_rate(sub["Elevated_Lead_3_5"], sub["chblweight"]), 1),
            "median_bll": round(_weighted_median(sub["C_Lead"], sub["chblweight"]), 2),
        })
    districts.sort(key=lambda x: x["weighted_pct"], reverse=True)

    odds_ratios = []
    for item in summary.get("non_geographic_odds_ratios", []):
        raw_f = item["Feature"]
        label, category = _pretty_feature(raw_f)
        lo = float(item["LogOdds"])
        odds_ratios.append({
            "feature": raw_f,
            "label": label,
            "category": category,
            "log_odds": round(lo, 4),
            "odds_ratio": round(float(item["OddsRatio"]), 3),
            "direction": "Increases Risk" if lo > 0.01 else ("Protective" if lo < -0.01 else "Neutral"),
        })
    odds_ratios.sort(key=lambda x: abs(x["log_odds"]), reverse=True)

    risk_tiers = []
    for row in summary.get("oof_risk_tiers", []):
        obs = float(row["observed_weighted_pct"])
        risk_tiers.append({
            **row,
            "lift_vs_national": round(obs / nat_prev, 2) if nat_prev else 1.0,
        })

    tier_order = [
        ("T1_Geo_Only", "T1: Geography Only", "Division + District + Urban/Rural"),
        ("T3_Parent_Full", "T3: 15-Question Production", "Geography + 12 parent-accessible home/behavior factors"),
        ("T3b_Parent_SoilCohort", "T3b: 15-Q (Soil Sub-Cohort)", "Same 15 features evaluated on soil-tested subset"),
        ("T4_Parent_Plus_Soil", "T4: 15-Q + Lab Soil Metals", "Adds lab S_Lead, S_As, S_Cd, S_Hg (inaccessible to parents)"),
        ("T5_Parent_Sens_3_5", "T5: Sensitivity (≥3.5 µg/dL)", "CDC 3.5 µg/dL threshold check on 15 parent features"),
    ]
    base_auc = curves["tiers"]["T1_Geo_Only"]["models"]["LogisticRegression"]["weighted"]["roc_auc"]
    ablation_ladder = []
    for key, short_label, note in tier_order:
        if key not in curves["tiers"]:
            continue
        td = curves["tiers"][key]
        lr_w = td["models"]["LogisticRegression"]["weighted"]
        ablation_ladder.append({
            "id": key,
            "label": short_label,
            "note": note,
            "n": td["n"],
            "target": td["target"],
            "roc_auc": round(float(lr_w["roc_auc"]), 4),
            "pr_auc": round(float(lr_w["pr_auc"]), 4),
            "brier": round(float(lr_w["brier"]), 4),
            "delta_vs_geo": round(float(lr_w["roc_auc"] - base_auc), 4),
        })

    payload = {
        "national": {
            "n_children": int(len(df)),
            "elevated_n": int(df["Elevated_Lead"].sum()),
            "weighted_pct_5": nat_prev,
            "weighted_pct_3_5": nat_prev_3_5,
            "median_bll": nat_median_bll,
            "max_district": districts[0],
            "min_district": districts[-1],
            "geographic_ratio": round(districts[0]["weighted_pct"] / max(0.1, districts[-1]["weighted_pct"]), 1),
        },
        "divisions": divisions,
        "districts": districts,
        "global_feature_importance": _compute_global_importance(bundle),
        "odds_ratios": odds_ratios,
        "risk_tiers": risk_tiers,
        "ablation_ladder": ablation_ladder,
    }

    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Saved {OUT_PATH} | divisions={len(divisions)} districts={len(districts)} "
        f"global_imp={len(payload['global_feature_importance'])} odds_ratios={len(odds_ratios)}"
    )


if __name__ == "__main__":
    main()
